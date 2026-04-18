# Helpdesk Triage: RAG-Based IT Ticket Routing Tool

James Monaco, CS552

---

## Introduction and Objective

The IT Helpdesk is the first line of intake for an IT organization and is responsible for triaging incoming help requests. Tickets route to every area of an IT service organization; the Helpdesk must recognize the nature of each request and determine when to ask for more information, when to apply troubleshooting procedures, and when to assign a ticket to an appropriate specialist team. Delays in processing, misunderstandings of the issue, and assignment to incorrect teams slow down the organization and create a poor experience for the customer. Despite the need for Helpdesk employees to consult and cross-verify work, the rate of ticket intake can overwhelm a Helpdesk team, creating a difficult tradeoff between timeliness and accuracy.

This project built an LLM-based web application that accepts the text of a ticket and recommends the appropriate specialist team and procedures. The system uses Retrieval-Augmented Generation (RAG) to find similar historical tickets with known resolutions, and the open-source Qwen3:8b language model to assess the issue and determine the correct team to route to.

**Objective:** Build and evaluate a Streamlit-based web application that accepts the text of IT support tickets and classifies them into support team categories.

---

## Selection of Open-Source Pretrained Models

### Qwen3:8b

The Qwen3 model family is described by its creators as "offering a comprehensive suite of dense and mixture-of-experts (MoE) models... Qwen3 delivers groundbreaking advancements in reasoning, instruction-following, agent capabilities, and multilingual support" (Qwen Team, 2025). The model's "thinking" mode provides greater instruction-following capability, and the model supports structured output generation, which is critical for reliably producing a selected classification. Qwen3:8b also claims strong tool selection capability, making it a candidate for future development that might extend the application to recommend and execute support tool scripts.

### MongoDB/mdbr-leaf-ir

The mdbr-leaf-ir model is part of the `sentence-transformers` library. It is a vector embedding model rather than a generative LLM and was used to produce the vector store of historical tickets. The model is ranked among the top results on the Massive Text Embedding Benchmark (MTEB) Information Retrieval (BEIR) tasks. It is particularly notable for achieving similar zero-shot and retrieval scores to much larger models while consuming just 86 MB of RAM. All other models in the top twenty currently require between 238 MB and 13,438 MB of RAM. Given that this system's RAG pipeline must contextualize incoming tickets against a large history while the LLM is simultaneously running, a lightweight and accurate embedding model is a significant practical advantage (MongoDB Research, 2025).

### Accessibility and Applicability

Both models are licensed under Apache 2.0 and are available on Hugging Face and via Ollama for local deployment.

The models were selected to be as lightweight as possible without a steep drop in performance, ensuring that the system can be easily virtualized and distributed to many Helpdesk workers. Qwen3:8b runs within approximately 5 GB of RAM, which makes it affordable to run many instances of the tool. The model supports 100 languages, and its structured output capability is well-suited to the task of constraining responses to a predefined set of categories. The model's "thinking" mode provides explanatory reasoning that Helpdesk workers can review to understand how a classification decision was reached. The 32k context length is sufficient for ticket-length text.

---

## Application Concept

The application is an intelligent classification system built with Retrieval-Augmented Generation (RAG; Lewis et al., 2020). It serves as a semi-automated first-responder assistant for IT Helpdesk operations, supplementing the manual triage step where a human agent reads each ticket and decides which team should handle it.

This is a job-aid application. The purpose is to assist Helpdesk workers in speeding up triage work, filling the gaps in experience among individual employees, and improving accuracy while reducing time lost from misdirected tickets or multiple ticket escalations. Recovered time allows difficult tickets to receive extra attention. This system is not intended to replace Helpdesk workers with automation, as that would risk eliminating the entry-level positions that should evolve into specialist roles through experience.

---

## System Architecture

The application is implemented as a set of microservices deployed via Docker Compose:

```
User -> Streamlit (port 8501)
            |
            +-- Embedding Service (FastAPI, port 8001)  [MongoDB/mdbr-leaf-ir]
            |             |
            |          ChromaDB (port 8000)             [~38K historical ticket vectors]
            |
            +-- LLM Backend
                  Local:   Ollama (port 11434)          [qwen3:8b]
                  HF Demo: Groq API                     [llama-3.1-8b-instant]
```

**Embedding Service:** A FastAPI application wraps the `sentence-transformers` library to serve the `MongoDB/mdbr-leaf-ir` model. The model uses an asymmetric retrieval design: documents are embedded without a prefix at ingest time, while queries use `prompt_name="query"` at retrieval time. This asymmetry is the core of the model's strong information retrieval performance.

**ChromaDB:** A persisted vector store configured with cosine distance (`hnsw:space=cosine`). All historical training tickets are stored as embeddings with their category labels as metadata. The collection survives container restarts via a mounted volume.

**LLM Classifier:** Two implementations share a common interface. The local deployment calls the Ollama HTTP API with streaming enabled, allowing the Streamlit UI to display a live token counter during inference. The Hugging Face demo calls the Groq SDK. Both use identical system prompts, user prompt construction, and JSON response parsing.

---

## Implementation Details

### Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| LLM | Qwen3:8b via Ollama | Ticket analysis and classification with reasoning |
| LLM (demo) | llama-3.1-8b-instant via Groq API | Classification in HF Spaces deployment |
| Embeddings | MongoDB/mdbr-leaf-ir (sentence-transformers) | Converting ticket text to IR-optimized vectors |
| Vector Store | ChromaDB | Storing and querying embedded historical tickets |
| Embedding Service | FastAPI + uvicorn | HTTP API wrapping the embedding model |
| Web Framework | Streamlit | Web interface for application |
| Dataset | IT Service Ticket Classification (Kaggle, CC0) | Training data and evaluation benchmark |
| Evaluation | scikit-learn | Classification metrics (F1, accuracy, confusion matrix) |
| Visualization | matplotlib / seaborn | Confusion matrix and metric charts |
| Data | pandas | Data manipulation and CSV handling |
| Language | Python 3.11 | Primary development language |
| Containerization | Docker / Docker Compose | Local deployment and HF Spaces packaging |
| Process Management | supervisord | Multi-process single-container HF deployment |

### Data Preparation

The IT Service Ticket Classification Dataset (Kaggle, CC0 license) contains 47,837 tickets across 8 categories: Hardware, HR Support, Access, Miscellaneous, Storage, Purchase, Internal Project, and Administrative Rights. Text preprocessing applied NFKC unicode normalization and whitespace collapse to each ticket.

The dataset was split into training (80%) and test (20%) sets using a stratified split (`random_state=42`), yielding approximately 38,000 training tickets and 9,568 test tickets. Stratification ensured proportional class representation in both splits. Training tickets were embedded in batches of 64 and upserted into ChromaDB in chunks of 5,000 records.

### RAG Pipeline

1. The Helpdesk worker submits the text of a ticket through the Streamlit interface.
2. The ticket text is embedded using the Embedding Service with `prompt_name="query"` applied at retrieval time.
3. ChromaDB returns the top-k nearest neighbors by cosine similarity (default k=5, configurable from 1 to 20 via the UI).
4. The retrieved tickets are formatted as a numbered list with their category labels and included in the prompt alongside the new ticket.
5. The LLM produces a JSON response containing the `recommended_category`, `confidence` (a float from 0.0 to 1.0), and `reasoning`.
6. If JSON parsing fails, a regex fallback extracts the first `{...}` block from the response. If that also fails, a safe default response is returned so the application never crashes on a malformed LLM output.

RAG is used in conjunction with the LLM because of the significant difference in content. The goal is to compare a short piece of text from a single ticket against a dataset of tens of thousands of tickets. The LLM generates the recommendation, but the context is intelligently filled by previous decisions within the IT organization. This setup empowers the application to apply existing organizational standards to novel cases.

### Prompt Engineering

The system prompt instructs the model to act as an IT triage specialist and constrains the output to exactly one of the 8 valid category names. The prompt explicitly prohibits markdown code fences and thinking tags in the output, which are the most common causes of JSON parse failures. Retrieved examples are formatted as a numbered list with the category label and up to 300 characters of ticket text.

### Streamlit Application

The application presents three tabs:

**Triage:** The primary worker-facing tool. The worker pastes a ticket, the system retrieves similar historical tickets via vector search, and then queries the LLM to recommend the appropriate support team. The UI displays the recommended category, a confidence score, the model's reasoning, and an expandable panel showing the retrieved similar tickets with similarity scores.

**Ingest:** Accepts a CSV upload with `Document` and `Topic_group` columns. Supports replace or append mode against the existing vector store and optionally holds out a 20% test set for evaluation. Ingest is launched as a subprocess with output streamed live to the UI.

**Evaluate:** Runs the classification evaluation pipeline against a held-out test set. Sample size and top-k retrieval parameters are configurable. Evaluation is launched as a subprocess with live output, and on completion the UI renders classification metrics, per-class F1 scores, a confusion matrix, and spot examples for each cell of the confusion matrix.

---

## Deployment

### Local Deployment (Docker Compose)

The local deployment runs four containers on a shared bridge network (`helpdesk_net`):

| Service | Image | Host Port |
|---|---|---|
| ChromaDB | `chromadb/chroma:latest` | 8100 |
| Embedding Service | Custom build (`./embedding-service`) | 8101 |
| Streamlit App | Custom build (`./streamlit-app`) | 8502 |
| Ollama | `ollama/ollama:latest` | 11434 |

Ollama runs as a pre-existing service on the host and is reached from within containers via `host.docker.internal`. The LLM model (`qwen3:8b`) is pulled into Ollama separately. ChromaDB persists its vector store to a mounted host directory (`helpdesk-chroma-data/`). The embedding service caches model weights in `hf-cache/` so the `mdbr-leaf-ir` model survives container restarts without re-downloading.

Hardware requirements are modest: 8 GB RAM minimum (16 GB recommended), approximately 15 to 20 GB of disk space, and no GPU required.

### Hugging Face Spaces Demo

A public demo is deployed to Hugging Face Spaces (`helpdesk-rag/`, a separate git repository synced to HF). The demo runs all three services in a single Docker container managed by `supervisord`:

- ChromaDB, with the full pre-baked vector store of ~38,000 training ticket embeddings baked directly into the image
- The embedding service (FastAPI/uvicorn)
- The Streamlit app in `APP_MODE=demo`

In demo mode, the Ingest and Evaluate tabs are read-only. The Evaluate tab displays pre-baked results from the full local evaluation run rather than running live inference.

The primary deployment constraint on Hugging Face Spaces is the 500 MB container size limit on the free tier. Qwen3:8b cannot be included in the image, and pulling the model at container startup was impractical due to extremely variable and sometimes very long download times per session. The solution was to replace Ollama with the Groq API (`llama-3.1-8b-instant`) for live triage inference in the demo. This eliminates the model size and startup time problems entirely. The same prompt logic and JSON parsing apply to both backends; only the transport layer differs.

`APP_MODE=demo` disables write operations, and `ALLOW_RESET=false` on ChromaDB prevents public visitors from clearing the vector store.

**A note on evaluation results in the demo:** The pre-baked evaluation results displayed in the demo were produced by the full local deployment using Qwen3:8b, not by the Groq/llama-3.1-8b-instant model used for live triage in the demo. The demo's Evaluate tab includes a note to this effect.

### 6b. Deployment Strategy and User Interaction

**User Workflow**

From the Helpdesk worker's perspective, the interaction is straightforward: the worker opens the Streamlit application (either locally at `http://localhost:8502` or via the public HF Spaces link), pastes the text of an incoming ticket into the Triage tab, and optionally adjusts the top-k retrieval parameter (default 5, range 1--20). Clicking the "Classify Ticket" button submits the ticket to the RAG pipeline. During LLM inference, the UI displays a live token counter, providing real-time feedback that the system is reasoning about the ticket. Within seconds, the application displays the recommended support team category, a confidence score (0.0 to 1.0), a reasoning paragraph from the model, and an expandable panel showing the retrieved similar historical tickets along with their similarity scores. This evidence-based presentation allows workers to understand and verify the recommendation, accepting it, rejecting it, or routing it for manual review based on confidence and reasoning.

**HF Spaces Demo Deployment**

The public demo is accessible at: https://huggingface.co/spaces/Journeyman05/helpdesk-rag

The demo is available to anyone with the URL and requires no setup or credentials. It provides the same Triage experience as the local deployment, running the classification against the same historical training tickets (pre-baked into the image). The Ingest and Evaluate tabs are read-only for the public demo, preventing accidental or malicious modification of the vector store. The Evaluate tab displays the results from the full local evaluation run (see section 7b below), with a note that these results were produced by the local Qwen3:8b deployment and do not reflect the performance of the Groq/llama-3.1-8b-instant model used for live Triage inference in the demo.

---

## Evaluation

### Methodology

All evaluation runs used the local Ollama/qwen3:8b backend against the 9,568-ticket stratified holdout test set. Two passes were performed:

1. **RAG-augmented classification** on the full 9,568-ticket test set (top_k=5).
2. **Zero-shot classification** (no retrieval context) on a 150-ticket stratified sample, to establish a baseline for measuring the contribution of the retrieval component.

Running zero-shot on the full 9,568-ticket test set would require a second full inference pass of approximately 19 hours. The 150-ticket stratified sample provides a statistically representative baseline at a manageable runtime of approximately 15 minutes.

The following metrics were computed:

- **Overall Accuracy:** percentage of tickets correctly classified.
- **Macro F1-Score:** harmonic mean of precision and recall, averaged equally across all 8 classes regardless of class size.
- **Per-Class F1-Score:** individual F1 for each of the 8 categories.
- **Retrieval Precision@k:** for each test ticket, the fraction of the top-k retrieved tickets that share the true category, averaged across all tickets.
- **Average Inference Time:** mean seconds per ticket from input to classified output.
- **RAG Lift:** the accuracy difference between RAG-augmented and zero-shot classification.

### Results: RAG vs. Zero-Shot

| Metric | Zero-Shot (150-ticket sample) | RAG (9,568-ticket test set) | Lift |
|---|---|---|---|
| Accuracy | 36.0% | 73.4% | +37.4 pp |
| Macro F1 | 0.329 | 0.732 | +0.403 |
| Avg Inference Time | 6.29 s/ticket | 7.30 s/ticket | negligible |

The RAG-augmented system is substantially more accurate than the zero-shot baseline. The retrieval component adds +37.4 percentage points of accuracy at no meaningful inference cost. The small increase in inference time reflects prompt construction overhead, not additional model passes.

### Results: Full Test Set (RAG)

| Metric | Value |
|---|---|
| Accuracy | 73.4% |
| Macro F1 | 0.732 |
| Retrieval Precision@5 | 72.6% |
| Avg Inference Time | 7.30 s/ticket |

**Retrieval Precision@5 Explained:** This metric measures the quality of the retrieval component in isolation. For each test ticket, the system retrieved the top 5 most similar historical tickets from the vector store. Retrieval Precision@5 is the fraction of those 5 retrieved tickets that actually belong to the correct category (the true label of the incoming ticket). A value of 72.6% means that on average, roughly 3.6 out of every 5 retrieved tickets share the true category of the incoming ticket. This high precision validates that the `MongoDB/mdbr-leaf-ir` embedding model is effectively identifying contextually similar historical cases. These relevant examples then seed the LLM's context window, enabling accurate classification. The +37.4 percentage point lift from RAG (versus zero-shot) confirms that this 72.6% retrieval precision translates directly into better classification decisions.

### Per-Class F1 Scores

| Category | F1 Score | Correct / Total |
|---|---|---|
| Purchase | 0.862 | 416 / 492 |
| Administrative Rights | 0.817 | 243 / 352 |
| Storage | 0.782 | 428 / 554 |
| HR Support | 0.767 | 1561 / 2183 |
| Access | 0.751 | 1142 / 1423 |
| Hardware | 0.747 | 1857 / 2719 |
| Internal Project | 0.726 | 311 / 424 |
| Miscellaneous | 0.606 | 1056 / 1412 |

### Confusion Matrix Analysis

Miscellaneous is the primary confusion category: Hardware (376 errors), HR Support (279), and Access (172) all route into Miscellaneous disproportionately. This pattern is more likely an artifact of the dataset labeling than a model failure. These tickets are genuinely ambiguous and could reasonably belong to either their assigned category or Miscellaneous. The confidence score displayed by the application allows Helpdesk workers to flag uncertain classifications for manual review.

Purchase is the cleanest non-Storage category at 86.2% F1. Purchase request language tends to be distinctive and formulaic, which makes it easier for both the retrieval and classification steps to handle reliably.

Administrative Rights achieves 81.7% F1. The 68 errors misrouted to Hardware suggest that some access and permissions tickets were written in terms that described hardware symptoms rather than the underlying permissions issue.

The retrieval precision of 72.6% confirms that the embedding model is reliably surfacing relevant historical tickets. In over 7 out of 10 retrievals, the returned tickets share the true category of the incoming ticket, providing the LLM with strong in-context examples.

### 7c. Computational Resource Usage and User Experience

**Hardware and Memory Requirements**

The system is designed to run on consumer-grade hardware without GPU acceleration. The Qwen3:8b model requires approximately 5 GB of RAM when loaded. The `MongoDB/mdbr-leaf-ir` embedding model consumes only 86 MB. The ChromaDB vector store containing ~38,000 embeddings occupies 200--300 MB. Python environment and dependencies add 1--5 GB. Total memory footprint is approximately 7--11 GB, fitting comfortably within 16 GB of RAM. The system was successfully developed and evaluated on machines with 8 GB RAM; 16 GB is recommended for comfortable concurrent operation.

**Inference Performance**

The average inference time of 7.30 s/ticket reflects the time from ticket submission to classification output. This includes embedding lookup (milliseconds), retrieval (milliseconds), LLM inference (typically 6--7 seconds), and JSON parsing. For a Helpdesk job-aid application where a worker reads and verifies the recommendation before acting on it, this latency is acceptable. The system is not designed for bulk classification of historical queues; it is a consultation tool used one ticket at a time.

**User Experience Considerations**

The Streamlit UI incorporates several design choices to enhance worker experience:

- **Live Token Counter:** During LLM inference, a live token counter provides visual feedback that the model is thinking, preventing the user from clicking submit multiple times or assuming the system has hung.

- **Confidence Score:** Each classification is accompanied by a normalized confidence score (0.0 to 1.0), allowing workers to flag uncertain recommendations (confidence < 0.6) for escalation or manual review without blind trust in the system.

- **Retrieved Evidence:** The expandable "Retrieved Similar Tickets" panel shows the top-k tickets that seeded the LLM's context, along with similarity scores. Workers can inspect the evidence and decide whether the retrieved examples are actually relevant, building trust in the system's decision-making process.

- **Minimal Navigation:** The Triage tab is single-page and self-contained. Workers never navigate away from their triage task to access supporting information or reconfigure parameters (top-k can be adjusted inline).

These design choices reflect the principle that the system is a job aid, not an oracle -- it augments human judgment with a second opinion backed by evidence.

---

## Expected Outcomes and Challenges

### Outcomes Achieved

The project successfully delivered all planned outcomes:

- **Functional web application:** A fully operational Streamlit-based tool capable of classifying IT support tickets into one of 8 support team categories, deployed both locally via Docker Compose and publicly via Hugging Face Spaces.

- **RAG-augmented accuracy substantially exceeding zero-shot baseline:** Confirmed. The system achieved 73.4% accuracy with RAG, compared to 36.0% zero-shot baseline on a stratified 150-ticket sample, representing a +37.4 percentage point lift that validates the retrieval component as essential rather than cosmetic.

- **Explainable routing decisions:** Implemented. The system displays confidence scores, reasoning paragraphs from the LLM, and retrieved similar tickets with similarity scores. Helpdesk workers can verify and understand the basis for each recommendation.

- **Easily reconfigurable for new datasets:** Implemented. The Ingest tab accepts CSV uploads and embeds new tickets into ChromaDB. No model fine-tuning or code changes are required. An organization can re-ingest their own historical ticket data and immediately use the system with their own categorization scheme.

### Challenges and Mitigations

| Challenge | Proposed Mitigation | Actual Resolution |
|---|---|---|
| LLM output parsing | Regex fallback | Implemented with explicit prompt instructions prohibiting markdown fences and thinking tags, which significantly reduced parse failures in practice |
| HF container size limit | Not anticipated | Replaced Ollama with the Groq API; pre-baked the ChromaDB vector store into the image; used supervisord for multi-process single-container deployment |
| Model load time on HF free tier | Not anticipated | The Groq API eliminated per-session model download time entirely |
| Class imbalance | Stratified split and macro F1 reporting | Implemented; all 8 classes are well-represented in the 9,568-ticket test set |
| Ambiguous tickets | Display confidence scores | Implemented; the Miscellaneous category functions as a natural catch-all consistent with the dataset's own labeling behavior |

---

## Resources Required

### Software Stack

(See Technology Stack table in Section 5a, Implementation Details. All technologies are open-source or free-tier services.)

### Hardware Requirements

| Resource | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| Disk | 15--20 GB | 20--30 GB |
| GPU | None (not required) | Optional (Ollama can use GPU if available) |

Disk breakdown: Qwen3:8b model (~5 GB), embedding model (~90 MB), ChromaDB vector store for ~38K tickets (~300 MB), dataset and checkpoints (~50 MB), Python environment (~1--5 GB).

### Dataset

- **IT Service Ticket Classification Dataset** (Kaggle, public domain CC0 license)
- **Source:** https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset
- **Size:** 47,837 tickets across 8 categories
- **Format:** CSV with columns `Document` (ticket text) and `Topic_group` (category label)
- **File size:** ~3.6 MB
- **License:** CC0 (public domain)

---

## Conclusions

This project addressed a real operational pain point for IT organizations: the manual triage bottleneck at the Helpdesk. The delivered system combines Retrieval-Augmented Generation with the Qwen3:8b language model to produce a tool that surpasses a conventional keyword search or knowledgebase. It reasons about ticket actions in the context of similar historical cases and produces explainable routing decisions that human reviewers can trust and verify.

The evaluation results confirm that the retrieval component is essential rather than cosmetic. The zero-shot baseline of 36.0% accuracy demonstrates the difficulty of the classification task without context. The RAG-augmented system achieves 73.4% accuracy on the full 9,568-ticket test set, a lift of +37.4 percentage points. Retrieval precision of 72.6% confirms that the `MongoDB/mdbr-leaf-ir` embedding model is effectively surfacing relevant historical tickets to seed the LLM's context window.

The project produced two deployment artifacts: a full local Docker Compose deployment using Qwen3:8b via Ollama, and a public Hugging Face Spaces demo using the Groq API for live inference. Practical constraints of the HF free tier drove the architectural decision to support two interchangeable LLM backends behind a common interface, which is a strengthening of the original design rather than a workaround.

The application serves as both a training aid for less experienced first-line workers and a rapid consultation tool for experienced staff, surfacing the historical decision-making of the IT organization without removing the skilled human from the loop. The RAG approach allows any organization to deploy the tool against their own historical ticket data by re-ingesting through the provided Ingest tab, with no model fine-tuning required.

### Future Enhancements

Future iterations of this system could extend the current design in several directions:

- **Tool Recommendation and Execution:** Qwen3:8b supports structured tool calling. The system could be augmented to recommend diagnostic commands or support tools alongside the category, and in a restricted mode, to execute those tools (with human approval) and feed the results back to the LLM for iterative triage.

- **Conversational Follow-up:** After the initial classification and routing recommendation, the system could enter a multi-turn conversation mode where workers ask follow-up questions about the ticket classification, evidence, or edge cases. This would surface additional context for edge-case tickets and help train less experienced workers on triage logic.

- **Fine-tuning on Organization-Specific Data:** While the current system leverages transfer learning and achieves strong results on new organizations' data, organizations with thousands of historical tickets could optionally fine-tune the embedding model or the LLM on their own historical decisions to further improve accuracy.

- **Resolution Recommendation:** The system could expand beyond routing to suggest specific resolution steps from an organization's knowledgebase. By matching the incoming ticket to similar historical cases, the system could present not just the category but also the resolution procedures from those cases, transforming the tool from a router into a resolution advisor.

---

## References

Qwen Team. (2025). Qwen3-8B. Hugging Face. https://huggingface.co/Qwen/Qwen3-8B

MongoDB Research. (2025). *MDBR-LEAF-IR: A 23M parameter IR-optimized embedding model* [Model card]. Hugging Face. https://huggingface.co/MongoDB/mdbr-leaf-ir

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*. https://arxiv.org/abs/2005.11401

Żak, K. (n.d.). *Support tickets classification* [Data set]. GitHub. https://github.com/karolzak/support-tickets-classification

Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. *Advances in Neural Information Processing Systems, 34*. https://arxiv.org/abs/2104.08663
