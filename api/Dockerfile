FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UVICORN_HOST=0.0.0.0 UVICORN_PORT=8000 UVICORN_LOG_LEVEL=info
WORKDIR /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu' \
    && pip install --no-cache-dir -r requirements-api.txt \
    && pip check \
    && python -c "import torch; assert torch.version.cuda is None"

RUN groupadd --system --gid 10001 predictai \
    && useradd --system --uid 10001 --gid 10001 --create-home predictai
COPY api/ ./api/
COPY src/models/mlp.py ./src/models/mlp.py

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=35s --retries=4 \
    CMD ["python", "-c", "import json,sys,urllib.request; body=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)); sys.exit(0 if body.get('model_ready') is True else 1)"]
CMD ["python", "-m", "uvicorn", "api.main:app"]
