# Pull the Ollama binary from its official image -- avoids the install script
# which tries to set up systemd and fails inside Docker.
FROM ollama/ollama:latest AS ollama-base

FROM python:3.11-slim

WORKDIR /app

# Copy just the Ollama binary from the official image
COPY --from=ollama-base /usr/bin/ollama /usr/local/bin/ollama

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# HF Spaces requires port 7860
EXPOSE 7860

# Start Ollama, wait for it to be ready, pull the model, then launch Streamlit.
# Model is pulled at runtime rather than at build time so the image stays under
# HF Spaces' size limits. First classification will be slower while the pull finishes.
CMD ["bash", "-c", \
  "ollama serve & sleep 5 && ollama pull qwen3.5:2b-q4_K_M && \
  streamlit run app.py --server.port=7860 --server.address=0.0.0.0"]
