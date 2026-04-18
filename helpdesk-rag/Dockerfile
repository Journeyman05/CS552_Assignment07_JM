# HF Spaces single-container deployment.
# All three services (ChromaDB, embedding, Streamlit) run under supervisord
# since HF Spaces only supports a single container
#
# LLM inference is handled by the Groq API, so no Ollama or GPU runtime needed.
# python:3.11-slim keeps the image small and the build fast.

FROM python:3.11-slim

WORKDIR /app

# Prevent interactive prompts during apt installs.
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

RUN apt-get update && apt-get install -y \
    supervisor \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-only torch first; sentence-transformers will use it for embeddings.
RUN pip install --no-cache-dir \
    torch==2.3.0 \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --ignore-installed -r requirements.txt

# Copy all app files including the pre-baked chroma-data/ directory.
# chroma-data/ must be present in hf-space/ before building (copy from helpdesk-chroma-data/).
COPY . .

# HF Spaces requires port 7860
EXPOSE 7860

CMD ["/usr/bin/supervisord", "-c", "/app/supervisord.conf"]
