"""Chroma retrieval and embedding helpers for the week 4 app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any


FILTER_FIELDS = {
    "age", "age_bucket", "sex", "province", "district", "occupation",
    "marital_status", "education_level", "family_type", "housing_type",
    "military_status", "document",
}
FILTER_OPERATORS = {"eq", "neq", "contains", "not_contains", "in", "not_in"}
AGE_BUCKET_OPTIONS = [
    "전체", "10s", "20s", "30s", "40s", "50s", "60s", "70s", "80s", "90s"
]
SEX_OPTIONS = ["전체", "남자", "여자"]


@dataclass(frozen=True)
class DbStatus:
    ok: bool
    message: str
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilterCondition:
    field: str
    operator: str
    value: str | int | tuple[str, ...]


@dataclass(frozen=True)
class SearchFilters:
    must: tuple[FilterCondition, ...] = ()
    must_not: tuple[FilterCondition, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    rank: int
    distance: float | None
    metadata: dict[str, Any]
    document: str


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            return file.read(80).startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def validate_persona_db(path: Path) -> DbStatus:
    if not path.exists():
        return DbStatus(False, f"벡터 DB 경로가 없습니다: {path}", (str(path),))

    missing = [name for name in ("chroma.sqlite3",) if not (path / name).is_file()]
    index_dirs = [
        child for child in path.iterdir()
        if child.is_dir() and (
            (child / "index_metadata.pickle").is_file()
            or (child / "data_level0.bin").is_file()
        )
    ]
    if not index_dirs:
        missing.append("Chroma HNSW index directory")
    if missing:
        return DbStatus(False, "벡터 DB 파일이 부족합니다.", tuple(missing))
    return DbStatus(True, f"벡터 DB 연결 준비 완료: {path}")


def load_chroma_collection(db_path: Path, collection_name: str):
    import chromadb

    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_collection(collection_name)


def load_embedding_model(
    model_name: str,
    backend: str = "model2vec",
    device: str = "cpu",
    model_path: Path | None = None,
):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if backend == "model2vec":
        from model2vec import StaticModel

        if model_path is not None and model_path.exists():
            return StaticModel.from_pretrained(str(model_path), force_download=False)
        return StaticModel.from_sentence_transformers(
            model_name, force_download=False, normalize=True
        )
    if backend == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        # Cloud Run 이미지에 모델이 미리 저장돼 있으면 Hugging Face 재다운로드 없이 사용한다.
        source = str(model_path) if model_path is not None and model_path.exists() else model_name
        return SentenceTransformer(source, device=device)
    raise ValueError(f"지원하지 않는 임베딩 백엔드입니다: {backend}")


def normalize_embeddings(embeddings: Any) -> list[list[float]]:
    rows = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
    if not rows:
        return []
    if isinstance(rows[0], (int, float)):
        rows = [rows]
    normalized = []
    for row in rows:
        values = [float(value) for value in row]
        norm = sqrt(sum(value * value for value in values)) or 1.0
        normalized.append([value / norm for value in values])
    return normalized


def embed_query(model: Any, query: str, backend: str) -> list[float]:
    if backend == "model2vec":
        embeddings = model.encode(
            [query], show_progress_bar=False, max_length=512, use_multiprocessing=False
        )
    else:
        embeddings = model.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        )
    return normalize_embeddings(embeddings)[0]


def _chroma_condition(condition: FilterCondition, *, negate: bool = False) -> dict | None:
    if condition.field == "document":
        return None
    if condition.field == "age_bucket":
        return _age_bucket_where(condition, negate=negate)
    operator = condition.operator
    if negate:
        operator = {"eq": "neq", "neq": "eq", "in": "not_in", "not_in": "in"}.get(operator, "")
    chroma_operator = {
        "eq": "$eq", "neq": "$ne", "in": "$in", "not_in": "$nin"
    }.get(operator)
    if not chroma_operator:
        return None
    value: Any = condition.value
    if operator in {"in", "not_in"}:
        value = list(value) if isinstance(value, tuple) else [value]
    return {condition.field: {chroma_operator: value}}


def _age_bucket_bounds(value: object) -> tuple[int, int] | None:
    text = str(value).strip().lower()
    if not text.endswith("s") or not text[:-1].isdigit():
        return None
    start = int(text[:-1])
    if start < 10 or start > 90:
        return None
    return start, start + 9


def _age_range(bounds: tuple[int, int]) -> dict[str, list[dict[str, dict[str, int]]]]:
    start, end = bounds
    return {"$and": [{"age": {"$gte": start}}, {"age": {"$lte": end}}]}


def _age_bucket_where(condition: FilterCondition, *, negate: bool = False) -> dict | None:
    values = condition.value if isinstance(condition.value, tuple) else (condition.value,)
    ranges = [_age_range(bounds) for value in values if (bounds := _age_bucket_bounds(value))]
    if not ranges:
        return None
    operator = condition.operator
    if negate:
        operator = {"eq": "neq", "in": "not_in"}.get(operator, operator)
    if operator == "eq":
        return ranges[0]
    if operator == "in":
        return {"$or": ranges}
    if operator == "neq":
        start, end = _age_bucket_bounds(values[0]) or (0, 0)
        return {"$or": [{"age": {"$lt": start}}, {"age": {"$gt": end}}]}
    if operator == "not_in":
        clauses = []
        for value in values:
            start, end = _age_bucket_bounds(value) or (0, 0)
            clauses.extend([{"age": {"$lt": start}}, {"age": {"$gt": end}}])
        return {"$and": clauses} if clauses else None
    return None


def _metadata_value(field: str, metadata: dict[str, Any]) -> Any:
    value = metadata.get(field)
    if field == "age_bucket" and value is None:
        age = metadata.get("age")
        if isinstance(age, (int, float)):
            return f"{int(age) // 10 * 10}s"
    return value


def build_where(filters: SearchFilters) -> dict[str, Any] | None:
    conditions = []
    for condition in filters.must:
        if item := _chroma_condition(condition):
            conditions.append(item)
    for condition in filters.must_not:
        if item := _chroma_condition(condition, negate=True):
            conditions.append(item)
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def _condition_matches(condition: FilterCondition, metadata: dict[str, Any], document: str) -> bool:
    raw = (
        document
        if condition.field == "document"
        else _metadata_value(condition.field, metadata)
    )
    actual = str(raw or "").strip().lower()
    if condition.operator in {"in", "not_in"}:
        values = condition.value if isinstance(condition.value, tuple) else (condition.value,)
        matches = actual in {str(value).strip().lower() for value in values}
        return matches if condition.operator == "in" else not matches
    expected = str(condition.value).strip().lower()
    if condition.operator == "eq":
        return actual == expected
    if condition.operator == "neq":
        return actual != expected
    if condition.operator == "contains":
        return expected in actual
    if condition.operator == "not_contains":
        return expected not in actual
    return False


def search_personas(
    *, collection: Any, embedding_model: Any, embedding_backend: str,
    query: str, filters: SearchFilters, n_results: int, candidate_multiplier: int = 10,
) -> list[SearchResult]:
    query_embedding = embed_query(embedding_model, query, embedding_backend)
    where = build_where(filters)

    def query_candidates(candidate_count: int, use_where: bool = False) -> dict[str, list]:
        args: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": candidate_count,
            "include": ["metadatas", "documents", "distances"],
        }
        if use_where and where is not None:
            args["where"] = where
        return collection.query(**args)

    def filter_results(raw: dict[str, list]) -> list[SearchResult]:
        documents = raw.get("documents", [[]])[0] or []
        metadatas = raw.get("metadatas", [[]])[0] or []
        distances = raw.get("distances", [[]])[0] or []
        results: list[SearchResult] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = dict(metadata or {})
            document = document or ""
            if not all(_condition_matches(c, metadata, document) for c in filters.must):
                continue
            if any(_condition_matches(c, metadata, document) for c in filters.must_not):
                continue
            results.append(SearchResult(len(results) + 1, float(distance), metadata, document))
            if len(results) >= n_results:
                break
        return results

    # Large Chroma collections can spend seconds evaluating metadata where clauses.
    # Retrieve a wider ANN candidate set first, then apply exact filters locally.
    candidate_count = max(n_results * max(candidate_multiplier, 20), 500)
    results = filter_results(query_candidates(candidate_count))
    if len(results) < n_results and where is not None:
        # Rare filters may not appear in the ANN candidate window; fall back to
        # Chroma's metadata index to preserve recall.
        results = filter_results(query_candidates(max(n_results * 10, 200), use_where=True))
    return results


def format_filter_summary(filters: SearchFilters) -> str:
    def label(condition: FilterCondition) -> str:
        value = ", ".join(condition.value) if isinstance(condition.value, tuple) else condition.value
        return f"{condition.field} {condition.operator} {value}"

    values = [label(c) for c in filters.must]
    values.extend(f"제외: {label(c)}" for c in filters.must_not)
    return ", ".join(values) if values else "필터 없음"
