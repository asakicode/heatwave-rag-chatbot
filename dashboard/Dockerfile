FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    LLM_PROVIDER=gemini \
    HEATWAVE_DB_PATH=/app/data/chroma \
    HEATWAVE_STATS_COLLECTION=heatwave_statistics \
    HEATWAVE_GUIDE_COLLECTION=heatwave_guide \
    EMBEDDING_BACKEND=sentence-transformers \
    EMBEDDING_MODEL=kekeappa/kor-static-embedding-128 \
    EMBEDDING_MODEL_PATH=/opt/models/kor-static-embedding-128 \
    EMBEDDING_DEVICE=cpu

WORKDIR /app
COPY requirements.txt .
# Cloud Run은 CPU 서비스이므로 CUDA 패키지가 포함되지 않은 공식 CPU wheel을 사용한다.
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      "torch==2.9.1" \
    && pip install --no-cache-dir -r requirements.txt

COPY download_model.py /tmp/download_model.py
RUN python /tmp/download_model.py && rm /tmp/download_model.py

COPY app.py .
COPY src ./src
COPY data/chroma ./data/chroma
COPY data/geo ./data/geo

CMD ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true"]
