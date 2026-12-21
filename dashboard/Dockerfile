FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app

COPY requirements-dashboard.txt ./
RUN pip install --no-cache-dir -r requirements-dashboard.txt && pip check
RUN groupadd --system --gid 10001 predictai \
    && useradd --system --uid 10001 --gid 10001 --create-home predictai

COPY .streamlit/config.toml ./.streamlit/config.toml
COPY dashboard/ ./dashboard/
COPY src/data/loader.py ./src/data/loader.py
COPY scripts/download_data.py scripts/validate_data.py ./scripts/
COPY configs/cmapss_reference.json ./configs/

USER 10001:10001
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=4 \
    CMD ["python", "-c", "from pathlib import Path; import os,sys,urllib.request; root=Path(os.environ.get('PREDICTAI_DATA_DIR','data/raw')); ok=all((root/name).is_file() and os.access(root/name,os.R_OK) for name in ('test_FD001.txt','RUL_FD001.txt')); sys.exit(0 if ok and urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).status==200 else 1)"]
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py"]
