"""
IT Helpdesk Ticket Triage : Streamlit Web Application (HF Spaces demo)

APP_MODE=demo is set by supervisord, so only the Triage tab is shown.
ChromaDB, the embedding service, and Ollama all run as sibling processes
in the same container managed by supervisord.
"""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import streamlit as st
from rag_retriever import retrieve_similar       # embed + vector search
from llm_classifier import classify, VALID_CATEGORIES, get_model_info  # LLM reasoning over retrieved context

st.set_page_config(page_title="IT Helpdesk Ticket Triage", layout="wide")
st.title("IT Helpdesk Ticket Triage")

# In the HF container /data and /scripts don't exist -- the demo has no ingest/eval.
# These paths are only used by the Ingest and Evaluate tabs, which are hidden in demo mode.
DATA_DIR = Path("/data")
SCRIPTS_DIR = Path("/scripts")

# APP_MODE is set to "demo" by supervisord.conf for this deployment.
# APP_MODE controls which features are active:
# "full" (default) - all features including live ingest and evaluation
# "demo" - all tabs shown but Ingest and Evaluate are read-only with static data
APP_MODE = os.getenv("APP_MODE", "full")

# All three tabs are always shown. In demo mode, Ingest and Evaluate
# are rendered as read-only views with pre-baked data and disabled controls.
tab_triage, tab_ingest, tab_evaluate = st.tabs(["Triage", "Ingest", "Evaluate"])


# ---------------------------------------------------------------------------
# Tab: Triage
# This is the main worker-facing tool. Worker pastes a ticket, the system
# finds similar historical tickets via vector search, then asks the LLM to
# recommend the right support team based on those examples.
# ---------------------------------------------------------------------------
with tab_triage:
    # In demo mode, explain the setup to visitors so they know what they're looking at
    if APP_MODE == "demo":
        st.info(
            "**Public demo**: This Space is pre-loaded with IT helpdesk ticket embeddings "
            "from the Kaggle IT Service Ticket Classification dataset. "
            "LLM classification is powered by the Groq API (llama-3.1-8b-instant) for the demo."
            "This solves a constraint with the demo setup, eg hosting free on HF."
            "If the container in this demo pulls fresh models on every startup, it takes 10+ minutes to be ready."
            "If the models are built into the container image, it exceeds the free tier on HuggingFace."
            "The system is intended for deployment as a worker's assistant on a local system or local intranet."
            "In a real local deployment, Ingest and Evaluate tabs let you load your own "
            "ticket data and measure classification performance. Models would remain loaded."
        )

    st.markdown(
        "Paste the text of an IT support ticket below. The system will retrieve "
        "similar historical tickets and use an LLM to recommend the appropriate "
        "support team."
    )

    with st.sidebar:
        st.header("Settings")
        st.caption(f"**LLM Model:** {get_model_info()}")
        st.divider()
        # top_k controls how many historical tickets get passed to the LLM as context.
        # More context generally helps, but it also makes the prompt longer and inference slower.
        top_k = st.slider("Number of similar tickets to retrieve", 1, 20, 5)

    ticket_text = st.text_area(
        "Ticket text",
        height=200,
        placeholder="e.g. My internet is slow and I cannot connect to the VPN...",
    )

    if st.button("Classify Ticket", type="primary", disabled=not ticket_text.strip()):

        # Step 1: embed the ticket and pull top-k nearest neighbors from ChromaDB
        with st.spinner("Retrieving similar tickets..."):
            try:
                similar = retrieve_similar(ticket_text.strip(), top_k=top_k)
            except Exception as e:
                st.error(f"Retrieval failed : are ChromaDB and the embedding service running?\n\n{e}")
                st.stop()

        # Step 2: stream the ticket + context to Ollama. The spinner is the baseline
        # progress indicator; the token counter overlays live updates as chunks arrive.
        token_display = st.empty()
        with st.spinner("Analyzing ticket with LLM..."):
            try:
                result = classify(
                    ticket_text.strip(),
                    similar,
                    on_token=lambda n: token_display.caption(f"Generating... ({n} tokens)"),
                )
            except Exception as e:
                st.error(f"LLM classification failed : check GROQ_API_KEY is set.\n\n{e}")
                st.stop()
        token_display.empty()

        st.divider()
        col1, col2 = st.columns([1, 1])

        # Left column: the actual recommendation the worker needs
        with col1:
            category = result.get("recommended_category", "Unknown")
            confidence = result.get("confidence", 0.0)
            st.subheader("Recommended Category")
            st.markdown(f"### :blue[{category}]")
            st.metric("Confidence", f"{confidence:.0%}")

        # Right column: the LLM's reasoning so the worker can sanity-check it
        with col2:
            st.subheader("Reasoning")
            st.write(result.get("reasoning", "No reasoning provided."))

        # Expandable section showing which historical tickets influenced the decision.
        # Distance is cosine distance, so similarity = 1 - distance.
        with st.expander(f"Similar Historical Tickets ({len(similar)})"):
            for i, t in enumerate(similar, 1):
                similarity = 1.0 - t["distance"]
                st.markdown(f"**{i}. [{t['category']}]** (similarity: {similarity:.2f})")
                st.caption(t["document"][:500])
                st.divider()


# ---------------------------------------------------------------------------
# Tab: Ingest
# In demo mode, shows the UI with controls disabled and a static message.
# In full mode, allows uploading a CSV to rebuild the vector store.
# ---------------------------------------------------------------------------
with tab_ingest:
    if APP_MODE == "demo":
        st.info(
            "**Demo mode** -- Ingest is disabled on this public Space. "
            "In a full local deployment, this tab lets you upload a ticket CSV, "
            "choose whether to replace or append to the existing vector store, "
            "and optionally hold out a 20% test set for evaluation. "
            "The embeddings shown in this demo were ingested from the "
            "Kaggle IT Service Ticket Classification dataset."
        )

    st.markdown("Upload a CSV with columns `Document` and `Topic_group`.")

    uploaded = st.file_uploader(
        "Ticket CSV",
        type="csv",
        disabled=APP_MODE == "demo"
    )

    col_i1, col_i2 = st.columns(2)
    with col_i1:
        ingest_mode = st.radio(
            "Collection mode",
            ["Replace existing data", "Append to existing data"],
            help="Replace wipes the ChromaDB collection before ingesting. "
                 "Append adds to what's already there.",
            disabled=APP_MODE == "demo"
        )
    with col_i2:
        do_split = st.checkbox(
            "Hold out 20% as test set for evaluation",
            help="Saves test.csv so you can run the Evaluate tab afterwards. "
                 "Leave unchecked to ingest all rows as reference data.",
            disabled=APP_MODE == "demo"
        )

    if "ingest_running" not in st.session_state:
        st.session_state.ingest_running = False

    run_ingest = st.button(
        "Run Ingest",
        type="primary",
        disabled=True if APP_MODE == "demo" else (uploaded is None or st.session_state.ingest_running),
    )

    if run_ingest and uploaded:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        raw_path = DATA_DIR / "raw.csv"
        raw_path.write_bytes(uploaded.getvalue())
        st.info(f"Saved {len(uploaded.getvalue()):,} bytes to {raw_path}")

        st.session_state.ingest_running = True
        output_box = st.empty()
        lines: list[str] = []

        cmd = [sys.executable, str(SCRIPTS_DIR / "ingest.py")]
        if do_split:
            cmd.append("--split")
        if ingest_mode == "Append to existing data":
            cmd.append("--append")

        proc = subprocess.Popen(
            cmd,
            env={
                **os.environ,
                "EMBEDDING_URL": os.getenv("EMBEDDING_URL", "http://embedding-service:8001"),
                "CHROMADB_HOST": os.getenv("CHROMADB_HOST", "chromadb"),
                "CHROMADB_PORT": os.getenv("CHROMADB_PORT", "8000"),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in proc.stdout:
            lines.append(line.rstrip())
            output_box.code("\n".join(lines[-60:]))

        proc.wait()
        st.session_state.ingest_running = False

        if proc.returncode == 0:
            st.success("Ingestion complete!")
        else:
            st.error(f"Ingest failed (exit code {proc.returncode})")


# ---------------------------------------------------------------------------
# Results Display Helper
# Reusable function to render evaluation results (used by both live and demo modes)
# ---------------------------------------------------------------------------
def display_eval_results(results: dict):
    """Render the full evaluation results display given a results dict."""
    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RAG Accuracy", f"{results['rag_accuracy']:.1%}")
    m2.metric(
        f"Retrieval Precision@{results['top_k']}",
        f"{results['retrieval_precision_at_k']:.1%}",
    )
    m3.metric("Avg Inference Time", f"{results['rag_avg_time']:.1f}s")
    m4.metric("Macro F1", f"{results.get('rag_macro_f1', 0):.3f}")

    if "rag_lift" in results:
        st.metric(
            "RAG Lift over Zero-Shot",
            f"{results['rag_lift']:+.1%}",
            delta=f"{results['rag_lift']:+.1%}",
        )

    per_class = results.get("rag_per_class_f1", {})
    if per_class:
        st.subheader("Per-Class F1 Scores")
        f1_df = pd.DataFrame(
            {"Category": list(per_class.keys()), "F1 Score": list(per_class.values())}
        ).sort_values("F1 Score", ascending=False).reset_index(drop=True)
        st.dataframe(
            f1_df.style.format({"F1 Score": "{:.3f}"})
                   .background_gradient(subset=["F1 Score"], cmap="RdYlGn", vmin=0, vmax=1),
            use_container_width=True,
            hide_index=True,
        )

    labels = results.get("labels", [])
    cm_data = results.get("rag_confusion_matrix", [])
    if labels and cm_data:
        st.subheader("Confusion Matrix")
        st.caption("Rows = true category · Columns = predicted category")
        cm_df = pd.DataFrame(cm_data, index=labels, columns=labels)
        st.dataframe(
            cm_df.style.background_gradient(cmap="Blues"),
            use_container_width=True,
        )

    spot = results.get("spot_examples", {})
    if spot and labels:
        st.subheader("Spot Examples by Confusion Matrix Cell")
        by_true: dict = defaultdict(dict)
        for key, examples in spot.items():
            true_cat, pred_cat = key.split("|||")
            by_true[true_cat][pred_cat] = examples

        for true_cat in labels:
            if true_cat not in by_true:
                continue
            st.markdown(f"**True category: {true_cat}**")
            preds = by_true[true_cat]
            ordered = (
                ([true_cat] if true_cat in preds else []) +
                [p for p in preds if p != true_cat]
            )
            for pred_cat in ordered:
                examples = preds[pred_cat]
                is_correct = pred_cat == true_cat
                cell_label = (
                    f"✔️ Correct: predicted {pred_cat} ({len(examples)} example(s))"
                    if is_correct
                    else f"🚫 Error: predicted {pred_cat} ({len(examples)} example(s))"
                )
                with st.expander(cell_label, expanded=False):
                    for idx, ex in enumerate(examples, 1):
                        st.caption(
                            f"Example {idx} · "
                            f"Confidence: {ex['confidence']:.0%} · "
                            f"True: {ex['true_category']} · "
                            f"Predicted: {ex['predicted_category']}"
                        )
                        st.markdown(f"**Ticket:** {ex['ticket_text'][:400]}")
                        st.markdown(f"**Reasoning:** {ex['reasoning']}")
                        retrieved = ex.get("retrieved_tickets", [])
                        if retrieved:
                            with st.expander("Retrieved similar tickets", expanded=False):
                                for rt in retrieved:
                                    st.markdown(
                                        f"- **[{rt['category']}]** "
                                        f"(similarity: {rt['similarity_score']:.2f}) "
                                        f"{rt['document_preview']}"
                                    )
                        if idx < len(examples):
                            st.divider()


# ---------------------------------------------------------------------------
# Tab: Evaluate
# In demo mode, shows pre-baked results from a sample run.
# In full mode, lets users run evaluation against a held-out test set.
# ---------------------------------------------------------------------------
with tab_evaluate:
    if APP_MODE == "demo":
        st.info(
            "**Demo mode** -- Evaluation is disabled on this public Space. "
            "Running a full evaluation takes several hours (one LLM call per ticket). "
            "The results below are from a sample run of 50 tickets against the "
            "Kaggle IT Service Ticket Classification dataset. "
            "In a full local deployment, this tab lets you run evaluation against "
            "a held-out test set and tune retrieval parameters."
        )
        # Load pre-baked results from file next to app.py
        baked = Path(__file__).parent / "evaluation_results.json"
        if baked.exists():
            results = json.loads(baked.read_text())
            display_eval_results(results)
        else:
            st.warning("Pre-baked evaluation results not found.")
        st.stop()

    st.markdown(
        "Run classification metrics against the held-out test set. "
        "Use a sample for a quick check; run the full set for final results."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        sample_size = st.slider(
            "Sample size (0 = full test set)", 0, 2000, 200, step=50
        )
        top_k_eval = st.slider("Top-k retrieval", 1, 20, 5, key="eval_topk")
    with col_b:
        skip_zs = st.checkbox("Skip zero-shot (faster)", value=True)

    if "eval_running" not in st.session_state:
        st.session_state.eval_running = False

    test_csv = DATA_DIR / "test.csv"
    no_test = not test_csv.exists()
    if no_test:
        st.warning("No test set found : run Ingest with the holdout option first.")

    run_eval = st.button(
        "Run Evaluation",
        type="primary",
        disabled=no_test or st.session_state.eval_running,
    )

    if run_eval:
        st.session_state.eval_running = True
        output_box = st.empty()
        lines: list[str] = []

        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "evaluate.py"),
            "--top-k", str(top_k_eval),
        ]
        if sample_size > 0:
            cmd += ["--sample", str(sample_size)]
        if skip_zs:
            cmd.append("--skip-zero-shot")

        proc = subprocess.Popen(
            cmd,
            env={
                **os.environ,
                "EMBEDDING_URL": os.getenv("EMBEDDING_URL", "http://embedding-service:8001"),
                "CHROMADB_HOST": os.getenv("CHROMADB_HOST", "chromadb"),
                "CHROMADB_PORT": os.getenv("CHROMADB_PORT", "8000"),
                "OLLAMA_URL": os.getenv("OLLAMA_URL", "http://host.docker.internal:11434"),
                "PYTHONPATH": "/app",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in proc.stdout:
            lines.append(line.rstrip())
            output_box.code("\n".join(lines[-60:]))

        proc.wait()
        st.session_state.eval_running = False

        if proc.returncode == 0:
            results_path = DATA_DIR / "evaluation_results.json"
            if results_path.exists():
                results = json.loads(results_path.read_text())
                st.success("Evaluation complete!")
                display_eval_results(results)
        else:
            st.error(f"Evaluation failed (exit code {proc.returncode})")
