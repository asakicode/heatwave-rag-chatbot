"""Cloud Build 중 임베딩 모델을 이미지에 저장한다."""

from pathlib import Path

from sentence_transformers import SentenceTransformer


MODEL_NAME = "kekeappa/kor-static-embedding-128"
MODEL_PATH = Path("/opt/models/kor-static-embedding-128")

model = SentenceTransformer(MODEL_NAME)
model.save(str(MODEL_PATH))
print(f"[완료] 임베딩 모델 저장: {MODEL_PATH}")
