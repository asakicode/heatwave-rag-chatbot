"""Cloud Run용 익명 행동 로그 수집 API."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, Header, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_BODY_BYTES = 16 * 1024
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
ALLOWED_ORIGIN = os.getenv("ALLOWED_ORIGIN", "http://localhost:8000").rstrip("/")


class EventType(str, Enum):
    PAGE_VIEW = "page_view"
    DATA_LOADED = "data_loaded"
    RECORD_SEARCH = "record_search"
    RECORD_OPEN = "record_open"
    RAG_APP_CLICK = "rag_app_click"
    CLIENT_ERROR = "client_error"


Scalar = str | int | float | bool | None


class EventRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "event_type": "record_search",
                "session_id": "b1f3c2d4-anon-session",
                "page": "week4-heatwave-streamlit",
                "properties": {"query_length": 18, "result_count": 3},
                "occurred_at": "2026-07-31T11:36:21.709778+00:00",
            }
        },
    )

    event_type: EventType
    session_id: Annotated[str, Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")]
    page: Annotated[str, Field(min_length=1, max_length=100)]
    properties: dict[str, Scalar] = Field(default_factory=dict, max_length=10)
    occurred_at: datetime | None = None

    @field_validator("properties")
    @classmethod
    def validate_properties(cls, value: dict[str, Scalar]) -> dict[str, Scalar]:
        blocked = {"name", "email", "phone", "password", "token", "authorization", "body", "query"}
        for key, item in value.items():
            normalized_key = key.strip().lower()
            if not normalized_key or len(key) > 40:
                raise ValueError("properties key는 1~40자여야 합니다.")
            if normalized_key in blocked:
                raise ValueError(f"개인정보 또는 자유 입력 필드는 수집할 수 없습니다: {key}")
            if isinstance(item, str) and len(item) > 120:
                raise ValueError("properties 문자열 값은 120자 이하여야 합니다.")
        return value


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"status": "ok", "service": "week5-event-collector"}}
    )

    status: str
    service: str


class EventAcceptedResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "accepted",
                "event_id": "6ef89e64-2030-4825-9f33-a681afb8d6c8",
            }
        }
    )

    status: str
    event_id: str


app = FastAPI(
    title="DE 2026 Week 5 Event Collector",
    version="1.0.0",
    description="교육용 정적 대시보드의 익명 행동 이벤트를 구조화 로그로 기록합니다.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[ALLOWED_ORIGIN],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=3600,
)


@app.middleware("http")
async def reject_large_requests(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            too_large = int(content_length) > MAX_BODY_BYTES
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "잘못된 Content-Length입니다."})
        if too_large:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": f"요청 본문은 {MAX_BODY_BYTES}바이트 이하여야 합니다."},
            )
    return await call_next(request)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="서버 상태 확인",
    description="수집기 서버가 살아있는지 확인하는 헬스체크 엔드포인트입니다. 인증이 필요 없습니다.",
    tags=["system"],
)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="week5-event-collector")


@app.post(
    "/events",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=EventAcceptedResponse,
    summary="행동 이벤트 수집",
    description=(
        "Streamlit/정적 페이지에서 발생한 익명 행동 이벤트 1건을 구조화 로그(stdout)로 기록합니다. "
        "개인정보나 자유 입력 값은 `properties`에 포함할 수 없습니다."
    ),
    tags=["events"],
)
def collect_event(
    event: EventRequest,
    x_cloud_trace_context: Annotated[str | None, Header()] = None,
) -> EventAcceptedResponse:
    event_id = str(uuid4())
    received_at = datetime.now(timezone.utc)
    entry: dict[str, object] = {
        "severity": "INFO",
        "message": f"frontend_event:{event.event_type.value}",
        "service": "week5-event-collector",
        "event_id": event_id,
        "event_type": event.event_type.value,
        "session_id": event.session_id,
        "page": event.page,
        "properties": event.properties,
        "occurred_at": event.occurred_at.isoformat() if event.occurred_at else None,
        "received_at": received_at.isoformat(),
    }
    if x_cloud_trace_context and PROJECT_ID:
        trace_id = x_cloud_trace_context.split("/", 1)[0]
        entry["logging.googleapis.com/trace"] = f"projects/{PROJECT_ID}/traces/{trace_id}"

    print(json.dumps(entry, ensure_ascii=False, separators=(",", ":")), file=sys.stdout, flush=True)
    return EventAcceptedResponse(status="accepted", event_id=event_id)
