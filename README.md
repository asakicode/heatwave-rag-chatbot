# 온열질환 RAG 챗봇 (Heatwave RAG Chatbot)

공공데이터 API로 수집한 온열질환 통계·대처법 데이터를 임베딩 후 ChromaDB에 적재하고,
Gemini로 자연어 질의응답을 제공하는 RAG 챗봇/대시보드 프로젝트입니다.
데이터 수집부터 배포까지 전체 파이프라인을 직접 구축했습니다.

## 라이브 데모

- 대시보드(챗봇): https://heatwave-dashboard-767085108143.asia-northeast3.run.app
- 이벤트 수집기 API 문서(Swagger): https://week5-event-collector-767085108143.asia-northeast3.run.app/docs

## 아키텍처

```text
공공데이터 API (행정안전부 HeatWaveCasualtiesRegion, 정책브리핑 등)
  → 데이터-투-텍스트 변환 / 청킹 (data-pipeline/scripts)
  → 임베딩 (kor-static-embedding-128)
  → ChromaDB 적재 (Airflow DAG, 일괄적재)
  → Streamlit 대시보드에서 하이브리드 검색 + Gemini 질의응답 (dashboard)
  → 사용자 행동 이벤트를 FastAPI로 수집 → Cloud Logging (event-collector)
```

## 구성

| 디렉토리 | 설명 |
|---|---|
| `dashboard/` | Streamlit RAG 챗봇/대시보드. ChromaDB + Gemini로 온열질환 통계·대처법 질의응답. Cloud Run 배포 |
| `event-collector/` | 사용자 행동 이벤트 수집 FastAPI 서버. `/health`, `/events`, Swagger `/docs` 제공 |
| `data-pipeline/` | 원본 데이터 수집·청킹·임베딩·ChromaDB 적재 스크립트와 Airflow DAG |
| `docs/` | 데이터 설계, 검증 질문/답변, 지엽 케이스 진단, 벡터DB 운영형태 근거 등 프로젝트 문서 |

## 로컬 실행

### 대시보드

```bash
cd dashboard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_model.py
export GEMINI_API_KEY=your-key
streamlit run app.py
```

### 이벤트 수집기

```bash
cd event-collector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn main:app --reload --port 8080
```

### 데이터 파이프라인

```bash
cd data-pipeline
pip install -r scripts/requirements.txt
python scripts/preprocess_chunk_heatwave.py
python scripts/embed_heatwave.py
python scripts/load_heatwave_chroma.py --reset
```

Airflow로 전체 파이프라인을 자동화하려면 `dags/heatwave_rag_pipeline_dag.py`를 Airflow DAGs 폴더에 배치합니다.

## 기술 스택

- **RAG**: ChromaDB, `kekeappa/kor-static-embedding-128` (128차원 로컬 임베딩), Gemini
- **프론트엔드**: Streamlit
- **백엔드**: FastAPI (이벤트 수집기)
- **오케스트레이션**: Airflow
- **배포**: Docker, Google Cloud Run, Cloud Logging

## 문서

- [데이터 설명](docs/00_데이터_설명.md)
- [검증 질문 & 답변 10개](docs/01_검증_질문_답변_10개.md)
- [지엽 케이스 진단 부록](docs/02_지엽케이스_진단_부록.md)
- [벡터DB 운영형태 및 근거](docs/03_벡터DB_운영형태_근거.md)
- [Airflow 실행 캡처](docs/04_airflow_실행_캡처/README.md)
