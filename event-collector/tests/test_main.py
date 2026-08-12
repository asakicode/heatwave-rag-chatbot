import os
import sys
from pathlib import Path

os.environ["ALLOWED_ORIGIN"] = "https://example-bucket.storage.googleapis.com"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from main import app


client = TestClient(app)
ORIGIN = "https://example-bucket.storage.googleapis.com"


def event_payload() -> dict:
    return {
        "event_type": "record_open",
        "session_id": "session-1234",
        "page": "week5-static-dashboard",
        "properties": {"post_id": 1},
        "occurred_at": "2026-07-28T10:30:00Z",
    }


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_automatic_api_docs() -> None:
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_accepts_valid_event() -> None:
    response = client.post("/events", json=event_payload(), headers={"Origin": ORIGIN})
    assert response.status_code == 202
    assert response.json()["status"] == "accepted"


def test_rejects_unknown_event() -> None:
    payload = event_payload()
    payload["event_type"] = "unknown"
    assert client.post("/events", json=payload).status_code == 422


def test_rejects_pii_property() -> None:
    payload = event_payload()
    payload["properties"] = {"email": "student@example.com"}
    assert client.post("/events", json=payload).status_code == 422


def test_rejects_oversized_request() -> None:
    response = client.post(
        "/events",
        content=b"x" * (16 * 1024 + 1),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_cors_allows_only_configured_origin() -> None:
    allowed = client.options(
        "/events",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == ORIGIN

    denied = client.options(
        "/events",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in denied.headers
