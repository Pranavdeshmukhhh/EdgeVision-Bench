FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EDGEVISION_MODEL_PATH=/app/models/yolov8n_int8_static.onnx \
    EDGEVISION_DISABLE_DOCS=1

RUN apt-get update && (apt-get install -y --no-install-recommends libglib2.0-0t64 libgomp1 \
        || apt-get install -y --no-install-recommends libglib2.0-0 libgomp1) \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

RUN groupadd --gid 10001 edgevision \
    && useradd --uid 10001 --gid edgevision --shell /usr/sbin/nologin --create-home edgevision \
    && mkdir -p /app/models \
    && chown -R edgevision:edgevision /app

COPY --chown=edgevision:edgevision src/ /app/src/
COPY per_class_sensitivity/ /app/per_class_sensitivity/
COPY benchmarks/results.json /app/benchmarks/results.json
RUN chmod -R a-w /app/src /app/per_class_sensitivity /app/benchmarks

USER edgevision

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=3)"

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header", "--timeout-keep-alive", "5"]
