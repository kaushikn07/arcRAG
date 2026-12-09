FROM python:3.11-slim

# NEXUS demo image. Torch is not installed: the same MiniLM model runs through
# onnxruntime (identical 384-dim vectors), which keeps the image small enough
# for a free 512MB instance. The model is downloaded at build time, not committed.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NEXUS_EMBED_BACKEND=onnx \
    NEXUS_ONNX_DIR=/app/model

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-demo.txt /app/requirements-demo.txt
RUN pip install --no-cache-dir -r /app/requirements-demo.txt

RUN mkdir -p /app/model \
    && curl -fsSL -o /app/model/model.onnx https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx \
    && curl -fsSL -o /app/model/tokenizer.json https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json

COPY . /app

EXPOSE 8080
CMD ["sh", "-c", "python -m uvicorn api.demo_app:app --host 0.0.0.0 --port ${PORT:-8080}"]
