"""
Evaluation script for the Helpdesk Triage system.

Runs the RAG-augmented and (optionally) zero-shot classification pipelines
on the test set and computes accuracy, macro F1, per-class F1, confusion
matrix, retrieval precision, and confusion-matrix spot examples.

The results are written to data/evaluation_results.json, which the Streamlit
Evaluate tab reads to render the metrics and spot-example UI.

Usage:
    python scripts/evaluate.py                  # full test set (slow)
    python scripts/evaluate.py --sample 500     # stratified sample
    python scripts/evaluate.py --sample 50      # quick smoke test
    python scripts/evaluate.py --skip-zero-shot # RAG only, skips baseline pass
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

# Adds the streamlit-app directory to the path so we can import rag_retriever
# and llm_classifier directly. Those modules aren't installed as packages,
# they're just files in the adjacent folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "streamlit-app"))
from rag_retriever import retrieve_similar  # noqa: E402
from llm_classifier import classify, classify_zero_shot, VALID_CATEGORIES  # noqa: E402

# Resolves to the data/ folder at the repo root
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# These defaults cover running the script directly on the host.
# When launched from the Streamlit Evaluate tab, the env vars are set to the
# internal Docker service names instead.
os.environ.setdefault("EMBEDDING_URL", "http://localhost:8001")
os.environ.setdefault("CHROMADB_HOST", "localhost")
os.environ.setdefault("CHROMADB_PORT", "8000")
os.environ.setdefault("OLLAMA_URL", "http://localhost:11434")


def load_test_set(sample: int | None = None) -> pd.DataFrame:
    # test.csv is created by ingest.py --split and never goes into ChromaDB.
    # If it doesn't exist, the user needs to re-ingest with the holdout option.
    test_path = DATA_DIR / "test.csv"
    if not test_path.exists():
        sys.exit(f"Test set not found at {test_path}. Run ingest.py --split first.")
    df = pd.read_csv(test_path)
    if sample and sample < len(df):
        # Stratified sample so each category is proportionally represented,
        # even when we're only running a quick 50-ticket smoke test
        from sklearn.model_selection import train_test_split
        df, _ = train_test_split(df, train_size=sample, random_state=42,
                                  stratify=df["Topic_group"])
        df = df.reset_index(drop=True)
    return df


def run_classification(
    test_df: pd.DataFrame,
    use_rag: bool = True,
    top_k: int = 5,
) -> tuple[list[str], list[float], list[dict]]:
    """
    Run classification on every test ticket.

    Returns (predictions, times, inference_details).
    inference_details contains one dict per ticket with full inference info
    for downstream spot-example collection and retrieval precision computation.
    """
    predictions: list[str] = []
    times: list[float] = []
    inference_details: list[dict] = []
    mode = "RAG" if use_rag else "Zero-shot"

    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc=mode):
        # Pre-populate with safe defaults so failures still produce a record
        detail: dict = {
            "ticket_text": row["Document"],
            "true_category": row["Topic_group"],
            "predicted_category": "Miscellaneous",
            "confidence": 0.0,
            "reasoning": "",
            "similar_tickets": [],
        }
        t0 = time.time()
        try:
            if use_rag:
                # Step 1: embed the ticket and pull top-k neighbors from ChromaDB
                similar = retrieve_similar(row["Document"], top_k=top_k)
                # Step 2: send ticket + context to the LLM for classification
                result = classify(row["Document"], similar)
                detail["similar_tickets"] = similar
            else:
                # Zero-shot: LLM gets no retrieved context, just the ticket text
                result = classify_zero_shot(row["Document"])
            detail["predicted_category"] = result.get("recommended_category", "Miscellaneous")
            detail["confidence"] = result.get("confidence", 0.0)
            detail["reasoning"] = result.get("reasoning", "")
        except Exception as e:
            # Log the failure but don't crash the whole run.
            # The detail dict keeps its safe defaults and shows up in spot examples.
            print(f"\nError on ticket: {e}")
        predictions.append(detail["predicted_category"])
        times.append(time.time() - t0)
        inference_details.append(detail)

    return predictions, times, inference_details


def compute_retrieval_precision(inference_details: list[dict]) -> float:
    """
    Mean precision@k computed from already-captured similar_tickets.
    Skips rows with no retrieved tickets (zero-shot or error rows).

    This avoids a costly second pass through the embedding service and ChromaDB
    since we already have the retrieved tickets from run_classification.
    """
    precisions = []
    for detail in inference_details:
        similar = detail["similar_tickets"]
        if not similar:
            continue
        # Count how many of the top-k retrieved tickets share the true category
        correct = sum(1 for t in similar if t["category"] == detail["true_category"])
        precisions.append(correct / len(similar))
    return sum(precisions) / len(precisions) if precisions else 0.0


def collect_spot_examples(
    inference_details: list[dict],
    max_per_cell: int = 2,
) -> dict[str, list[dict]]:
    """
    Collect up to max_per_cell examples per confusion matrix cell.

    Keys are "TrueCategory|||PredictedCategory". The ||| delimiter can't
    appear in any category name, so it's safe to split on later.
    Diagonal keys are correct predictions; off-diagonal are errors.
    """
    buckets: dict[str, list[dict]] = defaultdict(list)
    for detail in inference_details:
        key = f"{detail['true_category']}|||{detail['predicted_category']}"
        if len(buckets[key]) < max_per_cell:
            buckets[key].append({
                "ticket_text": detail["ticket_text"],
                "true_category": detail["true_category"],
                "predicted_category": detail["predicted_category"],
                "confidence": round(float(detail["confidence"]), 4),
                "reasoning": detail["reasoning"],
                # Truncate the document preview here so the JSON doesn't balloon.
                # The full text is in inference_details if we ever need it.
                "retrieved_tickets": [
                    {
                        "category": t["category"],
                        "document_preview": t["document"][:200],
                        "similarity_score": round(1.0 - t["distance"], 4),
                    }
                    for t in detail["similar_tickets"]
                ],
            })
    return dict(buckets)


def print_metrics(
    y_true: list[str],
    y_pred: list[str],
    times: list[float],
    label: str,
) -> dict:
    """Print and return classification metrics including macro F1 and per-class F1."""
    acc = accuracy_score(y_true, y_pred)
    avg_time = sum(times) / len(times) if times else 0

    # Get the human-readable report for printing and the dict version for saving.
    # We call it twice because output_dict=True changes the return type.
    report_str = classification_report(y_true, y_pred, zero_division=0)
    report_dict = classification_report(
        y_true, y_pred,
        labels=VALID_CATEGORIES,
        output_dict=True,
        zero_division=0,
    )

    # Macro F1 averages across all categories equally, regardless of class size.
    # It's more informative than accuracy when the dataset is imbalanced.
    macro_f1 = report_dict["macro avg"]["f1-score"]
    per_class_f1 = {
        cat: round(report_dict.get(cat, {}).get("f1-score", 0.0), 4)
        for cat in VALID_CATEGORIES
    }

    # Confusion matrix rows are true labels, columns are predicted labels.
    # .tolist() converts the numpy array to plain Python so it serializes to JSON.
    cm = confusion_matrix(y_true, y_pred, labels=VALID_CATEGORIES)
    cm_df = pd.DataFrame(cm, index=VALID_CATEGORIES, columns=VALID_CATEGORIES)

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"Accuracy:            {acc:.4f}")
    print(f"Macro F1:            {macro_f1:.4f}")
    print(f"Avg inference time:  {avg_time:.2f}s per ticket")
    print(f"\n{report_str}")
    print("Confusion Matrix:")
    print(cm_df.to_string())

    return {
        "accuracy": acc,
        "avg_time": avg_time,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Helpdesk Triage system")
    parser.add_argument("--sample", type=int, default=None,
                        help="Stratified sample size (default: full test set)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of similar tickets to retrieve")
    parser.add_argument("--skip-zero-shot", action="store_true",
                        help="Skip zero-shot evaluation to save time")
    args = parser.parse_args()

    test_df = load_test_set(args.sample)
    y_true = test_df["Topic_group"].tolist()
    print(f"Evaluating on {len(test_df)} tickets ({test_df['Topic_group'].nunique()} categories)\n")

    # Main pass: RAG-augmented classification. This is the system we actually care about.
    rag_preds, rag_times, rag_details = run_classification(
        test_df, use_rag=True, top_k=args.top_k
    )
    rag_metrics = print_metrics(y_true, rag_preds, rag_times, "RAG-Augmented Classification")

    # Retrieval precision comes free from the details we already captured above.
    # No second pass through the embedding service needed.
    ret_precision = compute_retrieval_precision(rag_details)
    print(f"\nMean Retrieval Precision@{args.top_k}: {ret_precision:.4f}")

    # Collect 2 example tickets per confusion matrix cell for the spot-examples UI
    spot_examples = collect_spot_examples(rag_details, max_per_cell=2)

    # Save RAG results immediately so they're never lost if zero-shot is interrupted.
    out_path = DATA_DIR / "evaluation_results.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "sample_size": len(test_df),
        "top_k": args.top_k,
        "labels": VALID_CATEGORIES,
        "rag_accuracy": rag_metrics["accuracy"],
        "rag_macro_f1": rag_metrics["macro_f1"],
        "rag_avg_time": rag_metrics["avg_time"],
        "rag_per_class_f1": rag_metrics["per_class_f1"],
        "rag_confusion_matrix": rag_metrics["confusion_matrix"],
        "retrieval_precision_at_k": ret_precision,
        "spot_examples": spot_examples,
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRAG results saved to {out_path}")

    # Optional baseline pass: zero-shot (no retrieval) to measure how much RAG helps.
    # Results are appended to the same file when complete.
    if not args.skip_zero_shot:
        zs_preds, zs_times, _zs_details = run_classification(test_df, use_rag=False)
        zs_metrics = print_metrics(y_true, zs_preds, zs_times, "Zero-Shot Classification")
        lift = rag_metrics["accuracy"] - zs_metrics["accuracy"]
        print(f"\nRAG Lift (accuracy): {lift:+.4f}")

        results["zero_shot_accuracy"] = zs_metrics["accuracy"]
        results["zero_shot_macro_f1"] = zs_metrics["macro_f1"]
        results["rag_lift"] = lift
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Zero-shot results saved to {out_path}")


if __name__ == "__main__":
    main()
