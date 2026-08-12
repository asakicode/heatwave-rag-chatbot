#!/usr/bin/env python3
"""
온열질환 청크 하이브리드 검색

배경:
- 실측 결과, "서울 온열질환자는 몇 명이야?" 같은 질문도 순수 벡터 검색으로는
  서울 청크가 1위로 안 나올 수 있음(다른 지역의 같은 문단 템플릿이 더 높은
  유사도를 가짐). 반면 "밖에서 일하다 더위 먹는 사람 통계 있어?" 같은
  주제형 질문은 벡터 검색이 관련 문단 유형을 잘 찾아냄.
- 그래서 지역명은 metadata(정확 일치) 필터로 후보를 좁히고, 그 안에서
  어떤 통계(총괄/실외 세부/실내 세부)가 질문과 가장 가까운지는 벡터
  검색으로 고르는 2단계 구조를 사용한다.

사용 예시:
python search_heatwave.py --query "서울 온열질환자는 몇 명이야?"
python search_heatwave.py --query "밖에서 일하다가 더위 먹는 사람들 통계 있어?" --top-k 3
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "kekeappa/kor-static-embedding-128"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="온열질환 청크 하이브리드(지역 필터 + 벡터) 검색")
    parser.add_argument("--query", required=True, help="검색할 자연어 질문")
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("../data/heatwave_embeddings.json"),
        help="embed_heatwave.py 결과 JSON 경로",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"기본값: {DEFAULT_MODEL}")
    parser.add_argument("--top-k", type=int, default=3, help="반환할 청크 개수 (기본값: 3)")
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError("records 필드가 비어 있거나 리스트가 아닙니다.")
    return records


def known_regions(records: list[dict[str, Any]]) -> list[str]:
    """
    질문에서 지역명을 찾아낼 때 쓸 후보 목록. 데이터에 실제로 존재하는
    지역만 대상으로 하여(하드코딩 금지) 목록이 stale해지는 것을 방지한다.
    길이 내림차순으로 정렬해 부분 문자열 오매칭 가능성을 줄인다.
    """
    regions = {r["metadata"]["region"] for r in records}
    return sorted(regions, key=len, reverse=True)


def extract_region(query: str, regions: list[str]) -> str | None:
    for region in regions:
        if region in query:
            return region
    return None


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b)


def hybrid_search(
    query: str,
    records: list[dict[str, Any]],
    model: SentenceTransformer,
    regions: list[str],
    top_k: int,
) -> dict[str, Any]:
    """
    1단계: 질문에 지역명이 들어 있으면 metadata.region 정확 일치로 후보를 좁힌다.
           (좁혀진 후보가 없으면 필터 없이 전체를 대상으로 한다.)
    2단계: 좁혀진(또는 전체) 후보 안에서 질문 임베딩과의 코사인 유사도로 정렬한다.
    """
    matched_region = extract_region(query, regions)
    candidates = records
    mode = "vector_only"
    if matched_region:
        filtered = [r for r in records if r["metadata"]["region"] == matched_region]
        if filtered:
            candidates = filtered
            mode = "region_filtered"

    query_vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()
    scored = sorted(
        (
            {
                "score": cosine_sim(query_vector, record["embedding"]),
                "chunk_id": record["chunk_id"],
                "text": record["text"],
                "metadata": record["metadata"],
            }
            for record in candidates
        ),
        key=lambda item: -item["score"],
    )

    return {
        "query": query,
        "mode": mode,
        "matched_region": matched_region,
        "candidate_count": len(candidates),
        "results": scored[:top_k],
    }


def main() -> None:
    args = parse_args()
    if not args.embeddings.exists():
        raise FileNotFoundError(
            f"입력 파일을 찾을 수 없습니다: {args.embeddings}\n"
            "먼저 embed_heatwave.py 를 실행해 임베딩 결과를 만드세요."
        )

    records = load_records(args.embeddings)
    regions = known_regions(records)

    print(f"[정보] 모델 로드: {args.model}")
    model = SentenceTransformer(args.model)

    result = hybrid_search(
        query=args.query,
        records=records,
        model=model,
        regions=regions,
        top_k=args.top_k,
    )

    print(f"\n[검색 모드] {result['mode']}"
          f" (matched_region={result['matched_region']}, 후보 {result['candidate_count']}개)")
    for rank, item in enumerate(result["results"], start=1):
        print(f"  {rank}. ({item['score']:.4f}) {item['chunk_id']}")
        print(f"     {item['text']}")


if __name__ == "__main__":
    main()
