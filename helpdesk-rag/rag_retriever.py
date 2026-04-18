"""
RAG retrieval module.

This is step 1 of the triage pipeline. When a worker submits a ticket,
we embed it using the same model that was used at ingest time, then query
ChromaDB for the most similar historical tickets. Those get passed to the
LLM in llm_classifier.py as context for its decision.
"""

import os
from typing import Optional

import chromadb
import requests

# These are set by supervisord.conf for the HF deployment.
# Defaults point to localhost since all services run in the same container.
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8001")
CHROMADB_HOST = os.getenv("CHROMADB_HOST", "localhost")
CHROMADB_PORT = int(os.getenv("CHROMADB_PORT", "8000"))

# Must match the collection name used at ingest time
COLLECTION_NAME = "tickets"


def _get_collection() -> chromadb.Collection:
    # Fresh client per call is fine here since Streamlit reruns the whole script on each interaction
    client = chromadb.HttpClient(host=CHROMADB_HOST, port=CHROMADB_PORT)
    return client.get_collection(name=COLLECTION_NAME)


def embed_text(text: str, prompt_name: Optional[str] = "query") -> list[float]:
    """Embed a single text via the embedding-service API."""
    payload: dict = {"texts": [text]}
    # prompt_name="query" activates the asymmetric retrieval prefix in mdbr-leaf-ir.
    # Documents were ingested with prompt_name=None, queries use "query".
    # This asymmetry is what gives the model its strong retrieval performance.
    if prompt_name is not None:
        payload["prompt_name"] = prompt_name
    resp = requests.post(f"{EMBEDDING_URL}/embed", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def retrieve_similar(ticket_text: str, top_k: int = 5) -> list[dict]:
    """
    Embed the query ticket and retrieve the top-k most similar historical
    tickets from ChromaDB.

    Returns a list of dicts: {document, category, distance}
    Distance is cosine distance (0 = identical, 1 = completely different).
    Similarity = 1 - distance, which is what the UI displays.
    """
    # Embed the incoming ticket with the query prompt
    query_embedding = embed_text(ticket_text, prompt_name="query")
    collection = _get_collection()

    # ChromaDB returns results sorted by distance ascending (closest first)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # Zip the three result lists together into a flat list of dicts.
    # results["documents"][0] is the list for query index 0 (we only ever send one query).
    similar = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similar.append({
            "document": doc,
            "category": meta.get("category", "Unknown"),
            "distance": dist,
        })
    return similar
