"""
Data ingestion pipeline for the Helpdesk Triage project.

Reads a local CSV, cleans text, embeds tickets via the embedding-service,
and stores them in ChromaDB. This is what populates the vector store that
the Triage tab queries at runtime.

Flags:
  --split    Stratified 80/20 train/test split; saves test.csv for evaluation.
             Without this flag, all rows are ingested.
  --append   Add to the existing ChromaDB collection instead of wiping it first.
             Without this flag, the collection is deleted and recreated.

Usage:
    python scripts/ingest.py                    # replace, no split
    python scripts/ingest.py --split            # replace, hold out test set
    python scripts/ingest.py --append           # append, no split
    python scripts/ingest.py --append --split   # append, hold out test set
"""

import argparse
import os
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration (override with env vars as needed)
# When running via the Streamlit Ingest tab, these are set to the internal
# Docker service names (embedding-service, chromadb). When running locally
# outside Docker, the defaults point to localhost with the mapped ports.
# ---------------------------------------------------------------------------
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8001")
CHROMADB_HOST = os.getenv("CHROMADB_HOST", "localhost")
CHROMADB_PORT = int(os.getenv("CHROMADB_PORT", "8000"))

# DATA_DIR resolves to the data/ folder at the repo root regardless of where
# the script is invoked from. CSV_PATH is where the Ingest tab writes the upload.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "raw.csv"

# Must match the collection name used in rag_retriever.py
COLLECTION_NAME = "tickets"

# 64 texts per embedding request is a good balance between throughput and
# request size. The embedding service handles batching internally too.
BATCH_SIZE = 64

# ChromaDB upsert has a practical size limit per call, so we chunk large datasets.
CHROMA_UPSERT_CHUNK = 5000


def clean_text(text: str) -> str:
    """Light text cleaning: normalize unicode, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    # NFKC normalization handles things like fancy quotes and ligatures
    text = unicodedata.normalize("NFKC", text)
    text = " ".join(text.split())
    return text.strip()


def prepare_data(df: pd.DataFrame, split: bool) -> pd.DataFrame:
    """Clean text, validate columns, optionally hold out a test set."""
    required = {"Document", "Topic_group"}
    if not required.issubset(df.columns):
        sys.exit(f"Dataset must contain columns {required}, found {set(df.columns)}")

    # Drop nulls and empty strings so the embedding service never gets blank inputs
    df = df.dropna(subset=["Document", "Topic_group"]).copy()
    df["Document"] = df["Document"].apply(clean_text)
    df = df[df["Document"].str.len() > 0].reset_index(drop=True)

    print(f"Dataset: {len(df)} tickets across {df['Topic_group'].nunique()} categories")
    print(df["Topic_group"].value_counts().to_string())

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if split:
        # Stratified split so each category keeps its proportional representation
        # in both train and test sets. random_state=42 keeps results reproducible.
        # ( Classes aren't perfectly balanced in dataset )
        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df["Topic_group"]
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        # test.csv stays on disk only -- it never goes into ChromaDB
        test_df.to_csv(DATA_DIR / "test.csv", index=False)
        print(f"Split: {len(train_df)} train / {len(test_df)} test -- test.csv saved")
    else:
        # No split: ingest everything for maximum retrieval coverage
        train_df = df
        print(f"No split -- using all {len(train_df)} tickets for ingestion")

    train_df.to_csv(DATA_DIR / "train.csv", index=False)
    return train_df


def embed_batch(texts: list[str], prompt_name: str | None = None,
                batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """Embed texts via the embedding-service in batches."""
    all_embeddings: list[list[float]] = []
    url = f"{EMBEDDING_URL}/embed"

    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i : i + batch_size]
        payload = {"texts": batch}
        # Documents are ingested with prompt_name=None (no asymmetric prefix).
        # Queries at retrieval time use prompt_name="query". This asymmetry is
        # intentional and is how mdbr-leaf-ir is designed to be used.
        if prompt_name is not None:
            payload["prompt_name"] = prompt_name
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        all_embeddings.extend(resp.json()["embeddings"])

    return all_embeddings


def store_in_chromadb(train_df: pd.DataFrame, embeddings: list[list[float]],
                      append: bool) -> None:
    """Upsert training documents and embeddings into ChromaDB."""
    import chromadb

    client = chromadb.HttpClient(host=CHROMADB_HOST, port=CHROMADB_PORT)

    if not append:
        # Wipe the collection so we start fresh. If it doesn't exist yet
        # the exception is swallowed and we just move on.
        try:
            client.delete_collection(name=COLLECTION_NAME)
            print(f"Deleted existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass

    # get_or_create handles both the first run and subsequent runs cleanly.
    # hnsw:space=cosine matches how the embedding model normalizes its output.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # When appending, offset the IDs so new records don't collide with existing ones.
    # When replacing, we start from 0 since the collection was just wiped.
    id_offset = collection.count() if append else 0
    ids = [f"train_{id_offset + i}" for i in range(len(train_df))]
    documents = train_df["Document"].tolist()
    metadatas = [{"category": row["Topic_group"]} for _, row in train_df.iterrows()]

    # Upsert in chunks to avoid hitting ChromaDB's per-request size limits
    for start in tqdm(range(0, len(ids), CHROMA_UPSERT_CHUNK), desc="Upserting"):
        end = start + CHROMA_UPSERT_CHUNK
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    print(f"ChromaDB collection '{COLLECTION_NAME}' now has {collection.count()} documents")


def main():
    parser = argparse.ArgumentParser(description="Ingest IT ticket dataset into ChromaDB")
    parser.add_argument("--split", action="store_true",
                        help="Hold out 20%% as test.csv for evaluation")
    parser.add_argument("--append", action="store_true",
                        help="Add to existing collection instead of replacing it")
    args = parser.parse_args()

    if not CSV_PATH.exists():
        sys.exit(f"CSV not found: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    # Clean, optionally split, and save train.csv (and test.csv if splitting)
    train_df = prepare_data(df, split=args.split)

    # Embed the training set -- this is the slow part, roughly 2 tickets/sec on CPU
    print(f"\nEmbedding {len(train_df)} tickets...")
    t0 = time.time()
    embeddings = embed_batch(train_df["Document"].tolist(), prompt_name=None)
    elapsed = time.time() - t0
    print(f"Embedding complete in {elapsed:.1f}s ({len(train_df)/elapsed:.1f} tickets/sec)")

    # Push embeddings and metadata into ChromaDB
    store_in_chromadb(train_df, embeddings, append=args.append)
    print("\nIngestion complete!")


if __name__ == "__main__":
    main()
