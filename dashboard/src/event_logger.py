"""실습용 행동 이벤트 전송기.

로그 수집기 장애가 Streamlit 검색 기능에 영향을 주지 않도록 모든 네트워크
오류를 실패 결과로만 반환한다.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def send_event(
    *,
    collector_url: str,
    event_type: str,
    session_id: str,
    page: str = "week4-streamlit-rag",
    properties: dict[str, str | int | float | bool | None] | None = None,
) -> bool:
    # Week 5 추가: 수집기 URL이 없으면 로그 전송 기능을 사용하지 않는다.
    if not collector_url:
        return False

    # Week 5 추가: 자유 입력 검색어 대신 호출자가 전달한 최소 속성만 포함한다.
    payload = {
        "event_type": event_type,
        "session_id": session_id,
        "page": page,
        "properties": properties or {},
        "occurred_at": datetime.now(timezone.utc).isoformat(),
    }
    request = Request(
        f"{collector_url.rstrip('/')}/events",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        # Week 5 추가: 로그 장애가 검색을 지연시키지 않도록 짧은 제한 시간을 둔다.
        with urlopen(request, timeout=1.5) as response:
            return response.status == 202
    except (HTTPError, URLError, TimeoutError, OSError):
        # Week 5 추가: 로그 실패를 화면 오류로 만들지 않고 검색 기능을 계속 실행한다.
        return False
