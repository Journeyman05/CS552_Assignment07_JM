# Helpdesk Triage: RAG-Based IT Ticket Routing Tool

A Streamlit web application that classifies IT support tickets into team categories using Retrieval-Augmented Generation (RAG) with Qwen3-8B and ChromaDB.

(Note, see Canvas LMS for report, fully-deployed tool link, etc)

## Architecture

```
User ──▶ Streamlit (8501)
            │
            ├──▶ Embedding Service (8001)  ← MongoDB/mdbr-leaf-ir
            │         │
            │         ▼
            ├──▶ ChromaDB (8000)           ← historical ticket vectors
            │
            └──▶ Ollama (11434)            ← Qwen3-8B classification
```

All services run on the `agentic_net` Docker network.

## Prerequisites

- Docker and Docker Compose
- ~15-20 GB disk space (models + data + Python environment)
- 8 GB RAM minimum, 16 GB recommended
- Kaggle account (for dataset download) or manual CSV download

## Quick Start

### 1. Start the base infrastructure (Ollama)

```bash
docker compose -f agentic-docker.yml up -d
```

This creates the `agentic_net` network and pulls `qwen3:8b` automatically.

### 2. Start RAG services (ChromaDB + Embedding + Streamlit)

```bash
docker compose -f rag-docker.yml up -d --build
```

Wait for the embedding service to finish loading the model (~1-2 min on first run).

### 3. Ingest the dataset

Install script dependencies and run ingestion:

```bash
pip install -r scripts/requirements.txt
python scripts/ingest.py
```

Or with a local CSV: `python scripts/ingest.py --csv-path data/your_file.csv`

This embeds ~38K training tickets and stores them in ChromaDB. First run takes 25-60 min on CPU.

### 4. Use the app

Open http://localhost:8501 in your browser.

## Evaluation

Now also available as a tab in the app!
```bash
python scripts/evaluate.py --sample 500       # quick evaluation
python scripts/evaluate.py                      # full test set (slow)
python scripts/evaluate.py --skip-zero-shot    # skip baseline comparison
```


Results are saved to `data/evaluation_results.json`.

## Services

| Service           | Port  | Image / Build                |
|-------------------|-------|------------------------------|
| Ollama            | 11434 | ollama/ollama:latest         |
| ChromaDB          | 8000  | chromadb/chroma:latest       |
| Embedding Service | 8001  | ./embedding-service          |
| Streamlit App     | 8501  | ./streamlit-app              |

## Directory Notes

- `data/` -- CSV files (raw, train, test) and `evaluation_results.json` populated via ingest
- `helpdesk-chroma-data/` -- persisted ChromaDB vector store (created on ingest)
- `hf-cache/` -- cached Hugging Face model weights for the embedding service (`MongoDB/mdbr-leaf-ir`). Mounted as a Docker volume so the model survives container restarts. Safe to delete; the model (~90 MB) will re-download on the next `docker compose up`.
- `helpdesk-rag/` -- standalone HF Spaces deployment (separate git repo synced to Hugging Face)

## Huggingface Demo Deployment Notes
Before pushing to HF Spaces, copy the ingested vector store from a local run (helpdesk-chroma-data)
into a chroma-data folder in the HF repo. The HF demo has the ingest tab disabled!

## Dataset

IT Service Ticket Classification Dataset: 47,837 tickets, 8 categories.
Source: https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset (CC0)

Categories: Hardware, HR Support, Access, Miscellaneous, Storage, Purchase, Internal Project, Administrative Rights
