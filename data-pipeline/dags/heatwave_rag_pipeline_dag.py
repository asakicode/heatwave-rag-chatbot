"""
개인 과제: 온열질환 통계 + 대처법 RAG 파이프라인 Airflow DAG

원본 파이프라인: submission_heatwave_rag/ (2주차 제출물)
  - 통계 트랙: raw_heatwave.json -> preprocess_chunk_heatwave.py -> embed_heatwave.py
  - 대처법 트랙: raw_heatwave_guide.json -> preprocess_chunk_guide.py -> embed_heatwave.py
  - 두 트랙은 각자 청킹/임베딩된 뒤 load_heatwave_chroma.py에서 ChromaDB 컬렉션
    (heatwave_statistics / heatwave_guide)으로 적재되고, 검색 단계에서만 합류한다.

태스크 흐름:
  preprocess_stats -> embed_stats  \\
                                     >-> load_chromadb -> search
  preprocess_guide -> embed_guide  /

실행 설정:
  DE_HEATWAVE_ROOT: submission_heatwave_rag 폴더 경로
    (기본값: 이 DAG 파일 기준 ../../submission_heatwave_rag, 즉 week3와 같은 위치)
  Trigger DAG 입력 폼: query(검색 질문), top_k(컬렉션별 결과 개수)
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator


HEATWAVE_ROOT = Path(
    os.environ.get(
        "DE_HEATWAVE_ROOT",
        Path(__file__).resolve().parents[2] / "submission_heatwave_rag",
    )
)
HEATWAVE_SCRIPTS = HEATWAVE_ROOT / "scripts"
HEATWAVE_DATA = HEATWAVE_ROOT / "data"
ALERT_LOG = HEATWAVE_DATA / "pipeline_alert.log"

PYTHON = os.environ.get("DE_PYTHON", "python3")


def alert_on_failure(context: dict) -> None:
    """태스크 실패 시 로그·파일에 알림 메시지를 남깁니다 (부트캠프용 경량 모니터링)."""
    ti = context.get("task_instance")
    dag = context.get("dag")
    task_id = ti.task_id if ti else "unknown"
    dag_id = dag.dag_id if dag else "unknown"
    run_id = context.get("run_id", "unknown")

    message = (
        f"[ALERT] DAG='{dag_id}' task='{task_id}' run_id='{run_id}' — 파이프라인 실패\n"
        "조치: Airflow UI → 해당 Task → Log에서 원인 확인 후 재실행(Trigger DAG)\n"
    )
    print("\n" + "=" * 60)
    print(message.strip())
    print("=" * 60 + "\n")

    try:
        ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ALERT_LOG.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.utcnow().isoformat()}Z {message}")
    except OSError as exc:
        print(f"[WARN] 알림 로그 파일 기록 실패: {exc}")


default_args = {
    "owner": "bootcamp",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
    "on_failure_callback": alert_on_failure,
}

with DAG(
    dag_id="heatwave_rag_pipeline",
    description="온열질환 통계+대처법 청킹/임베딩 -> ChromaDB 적재 -> 통합 검색",
    default_args=default_args,
    params={
        "query": Param(
            "열사병 걸리면 어떻게 해야 해?", type="string", title="검색 질문"
        ),
        "top_k": Param(2, type="integer", minimum=1, title="컬렉션별 결과 개수"),
    },
    schedule=None,
    start_date=datetime(2026, 6, 1),
    catchup=False,
    tags=["bootcamp", "heatwave", "rag"],
    doc_md=__doc__,
) as dag:
    preprocess_stats = BashOperator(
        task_id="preprocess_stats",
        bash_command=(
            f"{PYTHON} {HEATWAVE_SCRIPTS}/preprocess_chunk_heatwave.py "
            f"--input {HEATWAVE_DATA}/raw_heatwave.json "
            f"--output {HEATWAVE_DATA}/heatwave_chunks.json"
        ),
    )

    preprocess_guide = BashOperator(
        task_id="preprocess_guide",
        bash_command=(
            f"{PYTHON} {HEATWAVE_SCRIPTS}/preprocess_chunk_guide.py "
            f"--input {HEATWAVE_DATA}/raw_heatwave_guide.json "
            f"--output {HEATWAVE_DATA}/heatwave_guide_chunks.json"
        ),
    )

    embed_stats = BashOperator(
        task_id="embed_stats",
        bash_command=(
            f"{PYTHON} {HEATWAVE_SCRIPTS}/embed_heatwave.py "
            f"--input {HEATWAVE_DATA}/heatwave_chunks.json "
            f"--output {HEATWAVE_DATA}/heatwave_embeddings.json"
        ),
    )

    embed_guide = BashOperator(
        task_id="embed_guide",
        bash_command=(
            f"{PYTHON} {HEATWAVE_SCRIPTS}/embed_heatwave.py "
            f"--input {HEATWAVE_DATA}/heatwave_guide_chunks.json "
            f"--output {HEATWAVE_DATA}/heatwave_guide_embeddings.json"
        ),
    )

    load_chromadb = BashOperator(
        task_id="load_chromadb",
        bash_command=(
            f"{PYTHON} {HEATWAVE_SCRIPTS}/load_heatwave_chroma.py "
            f"--stats-embeddings {HEATWAVE_DATA}/heatwave_embeddings.json "
            f"--guide-embeddings {HEATWAVE_DATA}/heatwave_guide_embeddings.json "
            f"--chroma-path {HEATWAVE_DATA}/chroma "
            f"--reset"
        ),
    )

    search = BashOperator(
        task_id="search",
        bash_command=(
            f"{PYTHON} {HEATWAVE_SCRIPTS}/search_heatwave_chroma.py "
            f"--stats-embeddings {HEATWAVE_DATA}/heatwave_embeddings.json "
            f"--guide-embeddings {HEATWAVE_DATA}/heatwave_guide_embeddings.json "
            f"--chroma-path {HEATWAVE_DATA}/chroma "
            f'--query "{{{{ params.query }}}}" '
            f"--top-k {{{{ params.top_k }}}}"
        ),
    )

    preprocess_stats >> embed_stats
    preprocess_guide >> embed_guide
    [embed_stats, embed_guide] >> load_chromadb >> search
