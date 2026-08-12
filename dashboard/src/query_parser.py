"""Gemini/Ollama를 이용한 자연어 타겟 검색 계획 생성."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.rag import FILTER_FIELDS, FILTER_OPERATORS, FilterCondition, SearchFilters


@dataclass(frozen=True)
class ParsedTargetQuery:
    must: tuple[FilterCondition, ...]
    must_not: tuple[FilterCondition, ...]
    semantic_query: str
    keywords: tuple[str, ...]
    summary: str


PARSE_PROMPT = """
너는 자연어 마케팅 타겟을 실행 가능한 검색 계획으로 변환한다.

DB 필드: age, age_bucket, sex, province, district, occupation, family_type,
marital_status, education_level, housing_type, military_status, document

출력 규칙:
- must: 반드시 만족할 사실 조건
- must_not: 제외할 사실 조건
- semantic_query: 관심사·취향·라이프스타일처럼 벡터 검색으로 찾을 내용
- keywords: 핵심 명사구 3~6개
- summary: 해석 결과 한 줄
- 허용 연산자: eq, neq, contains, not_contains, in, not_in
- 나이·성별·지역·직업·가족 형태처럼 DB에서 정확히 판별할 수 있는 명시 사실만 must에 넣는다.
- 관심사·취향·목표·분위기는 semantic_query에 넣는다.
- 사용자가 명시하지 않은 성별·가족·취업 상태를 추론해서 추가하지 않는다.
- 복합 역할 표현이 성별·현재 상태·가족 상태를 명시하면 각각 독립된 조건으로 분리한다.
- "없는", "제외", "아닌", "않는"처럼 부정 표현은 must_not 조건으로 표현한다.
- age_bucket 값은 10s, 20s, 30s, 40s, 50s, 60s, 70s, 80s, 90s 중 하나를 사용한다.
- sex 값은 반드시 `남자` 또는 `여자`를 사용한다.
- province 값은 DB에 저장된 한국어 시도명으로 작성한다.
- 추상적인 역할 표현을 DB에 없는 occupation 값으로 그대로 복사하지 않는다.
- JSON만 출력한다.
""".strip()


CONDITION_SCHEMA = {
    "type": "object",
    "properties": {
        "field": {"type": "string", "enum": sorted(FILTER_FIELDS)},
        "operator": {"type": "string", "enum": sorted(FILTER_OPERATORS)},
        "value": {
            "anyOf": [
                {"type": "string"},
                {"type": "integer"},
                {"type": "array", "items": {"type": "string"}, "minItems": 1},
            ]
        },
    },
    "required": ["field", "operator", "value"],
    "additionalProperties": False,
}

PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "must": {"type": "array", "items": CONDITION_SCHEMA},
        "must_not": {"type": "array", "items": CONDITION_SCHEMA},
        "semantic_query": {
            "anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"type": "string"}},
            ]
        },
        "keywords": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 6,
        },
        "summary": {"type": "string"},
    },
    "required": ["must", "must_not", "semantic_query", "keywords", "summary"],
    "additionalProperties": False,
}


def _extract_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    raw = fenced.group(1) if fenced else text.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("JSON 응답을 찾지 못했습니다.")
    return json.loads(raw[start : end + 1])


def _normalize_condition(value: object) -> FilterCondition | None:
    if not isinstance(value, dict):
        return None
    field = str(value.get("field") or "").strip()
    operator = str(value.get("operator") or "").strip()
    item = value.get("value")
    if field not in FILTER_FIELDS or operator not in FILTER_OPERATORS:
        return None
    if isinstance(item, list):
        item = tuple(str(v).strip() for v in item if str(v).strip())
        if not item:
            return None
    elif isinstance(item, int):
        pass
    else:
        item = str(item or "").strip()
        if not item:
            return None
    if operator in {"in", "not_in"} and not isinstance(item, tuple):
        item = (str(item),)
    if operator not in {"in", "not_in"} and isinstance(item, tuple):
        return None
    return FilterCondition(field, operator, item)


def _conditions(value: object) -> tuple[FilterCondition, ...]:
    if not isinstance(value, list):
        return ()
    result = []
    for item in value:
        condition = _normalize_condition(item)
        if condition and condition not in result:
            result.append(condition)
    return tuple(result)


def _normalize_semantic_query(value: object, fallback: str) -> str:
    if isinstance(value, list):
        values = [str(item).strip() for item in value if str(item).strip()]
        return " · ".join(values) or fallback
    text = str(value or "").strip()
    return text or fallback


def _to_parsed(data: dict, query: str) -> ParsedTargetQuery:
    semantic_query = _normalize_semantic_query(data.get("semantic_query"), query)
    return ParsedTargetQuery(
        must=_conditions(data.get("must")),
        must_not=_conditions(data.get("must_not")),
        semantic_query=semantic_query,
        keywords=tuple(str(v).strip() for v in data.get("keywords", []) if str(v).strip()),
        summary=str(data.get("summary") or query).strip(),
    )


def parse_target_query_with_gemini(*, api_key: str, model_name: str, query: str) -> ParsedTargetQuery:
    from google import genai

    # Client를 임시 객체로 만들면 Models 객체가 요청을 보내기 전에 HTTP client가
    # 정리될 수 있으므로, 응답을 받을 때까지 명시적으로 참조를 유지한다.
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name, contents=f"{PARSE_PROMPT}\n\n입력:\n{query.strip()}"
    )
    text = (response.text or "").strip()
    if not text:
        raise ValueError("Gemini 응답이 비어 있습니다.")
    return _to_parsed(_extract_json(text), query)


def parse_target_query_with_ollama(*, base_url: str, model_name: str, query: str) -> ParsedTargetQuery:
    payload = {
        "model": model_name,
        "prompt": f"{PARSE_PROMPT}\n\n입력:\n{query.strip()}",
        "format": PARSE_SCHEMA,
        "stream": False,
        "options": {"temperature": 0},
    }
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
    return _to_parsed(_extract_json(text), query)


def parse_target_query(*, provider: str, query: str, gemini_api_key: str = "",
                       gemini_model: str = "", ollama_base_url: str = "",
                       ollama_model: str = "") -> ParsedTargetQuery:
    if provider == "gemini":
        if not gemini_api_key:
            raise ValueError("Gemini API 키가 없습니다. .env 또는 환경변수를 확인하세요.")
        return parse_target_query_with_gemini(
            api_key=gemini_api_key, model_name=gemini_model, query=query
        )
    if provider == "ollama":
        return parse_target_query_with_ollama(
            base_url=ollama_base_url, model_name=ollama_model, query=query
        )
    raise ValueError(f"지원하지 않는 LLM provider입니다: {provider}")


def merge_filters(parsed: ParsedTargetQuery, manual: SearchFilters) -> SearchFilters:
    overrides = {condition.field: condition for condition in manual.must}
    must = [condition for condition in parsed.must if condition.field not in overrides]
    must.extend(overrides.values())
    must_not = tuple(condition for condition in parsed.must_not if condition.field not in overrides)
    return SearchFilters(must=tuple(must), must_not=must_not)
