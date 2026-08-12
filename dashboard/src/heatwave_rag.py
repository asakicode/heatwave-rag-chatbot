"""온열질환 통계 + 대처법 검색/시각화용 헬퍼 (heatwave_app.py 전용)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.rag import embed_query


@dataclass(frozen=True)
class RegionTotal:
    region: str
    total: int
    outdoor_total: int
    indoor_total: int
    is_national_total: bool


@dataclass(frozen=True)
class PlaceBreakdown:
    place: str
    location_type: str
    count: int


@dataclass(frozen=True)
class GuideEntry:
    guide_id: str
    category: str
    title: str
    body: str


@dataclass(frozen=True)
class SearchHit:
    score: float
    text: str
    metadata: dict[str, Any]


def get_region_totals(stats_collection: Any) -> list[RegionTotal]:
    result = stats_collection.get(where={"chunk_type": "total"}, include=["metadatas"])
    rows = [
        RegionTotal(
            region=m["region"],
            total=int(m["total"]),
            outdoor_total=int(m["outdoor_total"]),
            indoor_total=int(m["indoor_total"]),
            is_national_total=bool(m["is_national_total"]),
        )
        for m in result["metadatas"]
    ]
    return sorted(rows, key=lambda r: (not r.is_national_total, -r.total))


def get_place_breakdown(stats_collection: Any, region: str) -> list[PlaceBreakdown]:
    result = stats_collection.get(
        where={
            "$and": [
                {"region": region},
                {"chunk_type": {"$in": ["outdoor_breakdown", "indoor_breakdown"]}},
            ]
        },
        include=["metadatas"],
    )
    rows = [
        PlaceBreakdown(
            place=m["place"], location_type=m["location_type"], count=int(m["count"])
        )
        for m in result["metadatas"]
    ]
    return sorted(rows, key=lambda r: (r.location_type, -r.count))


def find_related_guides(guide_collection: Any, place: str) -> list[GuideEntry]:
    result = guide_collection.get(
        where={f"place_{place}": True}, include=["metadatas", "documents"]
    )
    seen: set[str] = set()
    entries: list[GuideEntry] = []
    for metadata, document in zip(result["metadatas"], result["documents"]):
        guide_id = metadata["guide_id"]
        if guide_id in seen:
            continue
        seen.add(guide_id)
        entries.append(
            GuideEntry(
                guide_id=guide_id,
                category=metadata["category"],
                title=metadata["title"],
                body=document,
            )
        )
    return entries


REGION_SYNONYMS: dict[str, list[str]] = {
    "서울": ["서울특별시"],
    "부산": ["부산광역시"],
    "대구": ["대구광역시"],
    "인천": ["인천광역시"],
    "광주": ["광주광역시"],
    "대전": ["대전광역시"],
    "울산": ["울산광역시"],
    "세종": ["세종특별자치시"],
    "경기": ["경기도"],
    "강원": ["강원도", "강원특별자치도"],
    "충북": ["충청북도"],
    "충남": ["충청남도"],
    "전북": ["전라북도", "전북특별자치도"],
    "전남": ["전라남도"],
    "경북": ["경상북도"],
    "경남": ["경상남도"],
    "제주": ["제주도", "제주특별자치도"],
}

PLACE_SYNONYMS: dict[str, list[str]] = {
    "강가·해변": ["강가", "해변", "바다", "바닷가", "해수욕장"],
    "실외 작업장": ["실외작업장", "공사장", "건설현장", "옥외작업장"],
    "실내 작업장": ["실내작업장", "공장", "사무실"],
    "논밭": ["농지", "농경지", "농사일", "농작업", "밭일", "논일", "논에서", "밭에서"],
    "길가": [],  # "거리"(distance/street 동형이의어), "도로가"(도로+조사 '가' 우연 결합)는
    # 오탐 위험이 커서 안전한 동의어를 찾지 못함. 정식 명칭 "길가" 자체 매칭만 사용한다.
    "주거지 주변": ["동네", "주택가"],
    "비닐하우스": ["하우스"],
    "산": ["산에서", "산에", "산을", "산길", "등산", "산행", "산속"],
    "집": ["집에서", "집에", "집을", "집안", "우리집", "자택", "가정집"],
}

# 한 글자짜리 canonical 장소명은 "생산", "편집"처럼 무관한 단어 안에도 흔히 등장해
# 순수 substring 검사(name in question)를 쓰면 오탐이 심하다. 이 이름들은 PLACE_SYNONYMS에
# 등록된, 조사가 붙은 안전한 패턴으로만 매칭한다.
AMBIGUOUS_EXACT_MATCH_PLACES = {"산", "집"}


def extract_keyword_filters(
    question: str, region_names: list[str], place_names: list[str]
) -> tuple[list[str], list[str]]:
    """질문 문장에 등장하는 지역명·장소명을 문자열 매칭(Ctrl+F 방식)으로 찾아낸다.

    정식 명칭뿐 아니라 REGION_SYNONYMS/PLACE_SYNONYMS에 등록된 축약어·이표기도 함께 확인한다.
    """
    regions = [
        name
        for name in region_names
        if name in question or any(s in question for s in REGION_SYNONYMS.get(name, []))
    ]
    places = [
        name
        for name in place_names
        if any(s in question for s in PLACE_SYNONYMS.get(name, []))
        or (name in question and name not in AMBIGUOUS_EXACT_MATCH_PLACES)
    ]
    return regions, places


def build_stats_where(regions: list[str], places: list[str]) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if regions:
        clauses.append(
            {"region": {"$in": regions}} if len(regions) > 1 else {"region": regions[0]}
        )
    if places:
        clauses.append(
            {"place": {"$in": places}} if len(places) > 1 else {"place": places[0]}
        )
    elif regions:
        # 장소 지정 없이 지역만 언급했다면 총괄 수치(실외/실내 소계 포함)를 우선한다
        clauses.append({"chunk_type": "total"})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def build_guide_where(places: list[str]) -> dict[str, Any] | None:
    if not places:
        return None
    if len(places) == 1:
        return {f"place_{places[0]}": True}
    return {"$or": [{f"place_{p}": True} for p in places]}


def semantic_search(
    *,
    collection: Any,
    embedding_model: Any,
    embedding_backend: str,
    query: str,
    where: dict[str, Any] | None,
    top_k: int,
) -> list[SearchHit]:
    query_vector = embed_query(embedding_model, query, embedding_backend)
    count = collection.count()
    args: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": min(top_k, count) if count else 0,
        "include": ["metadatas", "documents", "distances"],
    }
    if where is not None:
        args["where"] = where
    if args["n_results"] == 0:
        return []
    result = collection.query(**args)
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    return [
        SearchHit(score=1 - distance, text=document, metadata=metadata)
        for document, metadata, distance in zip(documents, metadatas, distances)
    ]


ANSWER_PROMPT = """
너는 온열질환(폭염) 통계와 대처법을 안내하는 도우미다.
아래 "근거"에 있는 내용만 사용해서 사용자 질문에 한국어로 간결하게 답하라.
근거에 없는 수치나 사실을 추측해서 만들어내지 마라.
근거만으로 답할 수 없으면 그렇다고 말하라.

질문:
{question}

근거:
{evidence}
""".strip()


def _format_evidence(stats_hits: list[SearchHit], guide_hits: list[SearchHit]) -> str:
    lines: list[str] = []
    if stats_hits:
        lines.append("[통계]")
        lines.extend(f"- {hit.text}" for hit in stats_hits)
    if guide_hits:
        lines.append("[대처법]")
        lines.extend(f"- {hit.text}" for hit in guide_hits)
    return "\n".join(lines) if lines else "(근거 없음)"


@dataclass(frozen=True)
class GeminiHealth:
    label: str
    ok: bool
    checked_at: str


def check_gemini_health(api_key: str, model_name: str) -> GeminiHealth:
    """짧은 핑 호출로 Gemini API가 실제로 응답하는지 확인한다."""
    import time

    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types

    checked_at = time.strftime("%H:%M")
    if not api_key:
        return GeminiHealth(label="API 키 없음", ok=False, checked_at=checked_at)
    try:
        client = genai.Client(api_key=api_key)
        client.models.generate_content(
            model=model_name,
            contents="ping",
            config=types.GenerateContentConfig(max_output_tokens=1),
        )
        return GeminiHealth(label="정상 작동 중", ok=True, checked_at=checked_at)
    except genai_errors.APIError as exc:
        if exc.code == 429:
            label = "할당량 초과 (재시도 필요)"
        elif exc.code in (401, 403):
            label = "인증 오류"
        else:
            label = f"오류: {(exc.message or str(exc))[:60]}"
        return GeminiHealth(label=label, ok=False, checked_at=checked_at)
    except Exception as exc:
        return GeminiHealth(label=f"오류: {str(exc)[:60]}", ok=False, checked_at=checked_at)


def synthesize_answer_with_gemini(
    *, api_key: str, model_name: str, question: str,
    stats_hits: list[SearchHit], guide_hits: list[SearchHit],
) -> str:
    from google import genai

    client = genai.Client(api_key=api_key)
    prompt = ANSWER_PROMPT.format(
        question=question.strip(), evidence=_format_evidence(stats_hits, guide_hits)
    )
    response = client.models.generate_content(model=model_name, contents=prompt)
    text = (response.text or "").strip()
    if not text:
        raise ValueError("Gemini 응답이 비어 있습니다.")
    return text


def synthesize_answer_with_ollama(
    *, base_url: str, model_name: str, question: str,
    stats_hits: list[SearchHit], guide_hits: list[SearchHit],
) -> str:
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    prompt = ANSWER_PROMPT.format(
        question=question.strip(), evidence=_format_evidence(stats_hits, guide_hits)
    )
    payload = {"model": model_name, "prompt": prompt, "stream": False, "options": {"temperature": 0}}
    request = Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Ollama 연결 실패: {base_url} ({exc.reason})") from exc
    text = str(result.get("response") or "").strip()
    if not text:
        raise ValueError("Ollama 응답이 비어 있습니다.")
    return text


def synthesize_answer(
    *, provider: str, question: str, stats_hits: list[SearchHit], guide_hits: list[SearchHit],
    gemini_api_key: str = "", gemini_model: str = "",
    ollama_base_url: str = "", ollama_model: str = "",
) -> str:
    if provider == "gemini":
        if not gemini_api_key:
            raise ValueError("Gemini API 키가 없습니다. .env 또는 환경변수를 확인하세요.")
        return synthesize_answer_with_gemini(
            api_key=gemini_api_key, model_name=gemini_model,
            question=question, stats_hits=stats_hits, guide_hits=guide_hits,
        )
    if provider == "ollama":
        return synthesize_answer_with_ollama(
            base_url=ollama_base_url, model_name=ollama_model,
            question=question, stats_hits=stats_hits, guide_hits=guide_hits,
        )
    raise ValueError(f"지원하지 않는 LLM provider입니다: {provider}")
