"""Runtime configuration for the week 4 Streamlit app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


WEEK4_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PERSONA_DB_PATH = WEEK4_ROOT / "data" / "chroma"
DEFAULT_MODEL_PATH = WEEK4_ROOT / "models" / "kor-static-embedding-128"
DEFAULT_HEATWAVE_DB_PATH = (
    WEEK4_ROOT.parent / "submission_heatwave_rag" / "data" / "chroma"
)

SUPPORTED_LLM_PROVIDERS = {"gemini", "ollama"}
DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:e4b-it-q4_K_M"
DEFAULT_COLLECTION_NAME = "nemotron_personas"
DEFAULT_HEATWAVE_STATS_COLLECTION = "heatwave_statistics"
DEFAULT_HEATWAVE_GUIDE_COLLECTION = "heatwave_guide"
DEFAULT_EMBEDDING_BACKEND = "sentence-transformers"
DEFAULT_EMBEDDING_MODEL = "kekeappa/kor-static-embedding-128"
DEFAULT_EMBEDDING_DEVICE = "cpu"
# Week 5 변경: 값이 비어 있으면 행동 로그 전송 기능은 자동으로 꺼진다.
DEFAULT_LOG_COLLECTOR_URL = ""


def load_env_file() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def resolve_week4_path(value: str | Path) -> Path:
    """절대경로는 유지하고 상대경로는 week4 디렉터리를 기준으로 해석한다."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (WEEK4_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    persona_db_path: Path
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    ollama_base_url: str
    ollama_model: str
    collection_name: str
    embedding_backend: str
    embedding_model: str
    embedding_model_path: Path
    embedding_device: str
    heatwave_db_path: Path
    heatwave_stats_collection: str
    heatwave_guide_collection: str
    # Week 5 변경: 로컬 FastAPI 또는 Cloud Run 로그 수집기 주소다.
    log_collector_url: str


def get_settings() -> Settings:
    load_env_file()
    llm_provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    if llm_provider not in SUPPORTED_LLM_PROVIDERS:
        allowed = ", ".join(sorted(SUPPORTED_LLM_PROVIDERS))
        raise ValueError(f"지원하지 않는 LLM_PROVIDER입니다: {llm_provider} (허용값: {allowed})")
    return Settings(
        persona_db_path=resolve_week4_path(
            os.getenv("PERSONA_DB_PATH", str(DEFAULT_PERSONA_DB_PATH))
        ),
        llm_provider=llm_provider,
        gemini_api_key=os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or "",
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", DEFAULT_EMBEDDING_BACKEND),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        embedding_model_path=resolve_week4_path(
            os.getenv("EMBEDDING_MODEL_PATH", str(DEFAULT_MODEL_PATH))
        ),
        embedding_device=os.getenv("EMBEDDING_DEVICE", DEFAULT_EMBEDDING_DEVICE),
        heatwave_db_path=resolve_week4_path(
            os.getenv("HEATWAVE_DB_PATH", str(DEFAULT_HEATWAVE_DB_PATH))
        ),
        heatwave_stats_collection=os.getenv(
            "HEATWAVE_STATS_COLLECTION", DEFAULT_HEATWAVE_STATS_COLLECTION
        ),
        heatwave_guide_collection=os.getenv(
            "HEATWAVE_GUIDE_COLLECTION", DEFAULT_HEATWAVE_GUIDE_COLLECTION
        ),
        # Week 5 변경: 끝의 /를 제거해 send_event가 /events를 안전하게 붙이게 한다.
        log_collector_url=os.getenv(
            "LOG_COLLECTOR_URL", DEFAULT_LOG_COLLECTOR_URL
        ).rstrip("/"),
    )
