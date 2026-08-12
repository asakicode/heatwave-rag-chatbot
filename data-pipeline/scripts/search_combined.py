#!/usr/bin/env python3
"""
온열질환 통계 + 대처법 통합(교차) 검색

배경:
- 통계 컬렉션(heatwave_embeddings.json)과 대처법 컬렉션(heatwave_guide_embeddings.json)은
  서로 다른 원본에서 나왔고 스키마도 다르지만, 완전히 무관하지는 않다.
  통계 쪽 발생 장소 라벨(실외 작업장/논밭/산/... , search_heatwave.py가 쓰는
  OUTDOOR_FIELDS/INDOOR_FIELDS)을 대처법 쪽 related_place_types에도 그대로
  실어뒀기 때문에, 같은 장소 키워드로 두 컬렉션을 동시에 좁힐 수 있다.
- 두 컬렉션을 하나로 합치지 않고 각자 검색한 뒤 결과를 나란히 보여주는 구조다.
  실제 LLM 응답 생성 단계에서는 이 두 결과 블록을 모두 프롬프트에 넣어
  "몇 명 발생했다 + 이렇게 대처하라"를 하나의 답변으로 합성하게 된다.

사용 예시:
python search_combined.py --query "서울에서 논밭이나 산에서 발생한 사람은 몇 명이고 어떻게 대처해야 해?"
python search_combined.py --query "열사병 걸리면 어떻게 해야 해?"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from preprocess_chunk_heatwave import INDOOR_FIELDS, OUTDOOR_FIELDS
from search_heatwave import cosine_sim, extract_region, hybrid_search, known_regions, load_records

DEFAULT_MODEL = "kekeappa/kor-static-embedding-128"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="온열질환 통계+대처법 통합 검색")
    parser.add_argument("--query", required=True, help="검색할 자연어 질문")
    parser.add_argument(
        "--stats-embeddings",
        type=Path,
        default=Path("../data/heatwave_embeddings.json"),
        help="embed_heatwave.py 결과(통계) JSON 경로",
    )
    parser.add_argument(
        "--guide-embeddings",
        type=Path,
        default=Path("../data/heatwave_guide_embeddings.json"),
        help="embed_heatwave.py로 만든 대처법 임베딩 JSON 경로",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"기본값: {DEFAULT_MODEL}")
    parser.add_argument("--top-k", type=int, default=2, help="컬렉션별 반환할 청크 개수 (기본값: 2)")
    return parser.parse_args()


def known_place_types() -> list[str]:
    """
    통계 청크가 쓰는 발생 장소 라벨 목록. 대처법 쪽 related_place_types와
    이어지는 연결 키(bridge)이므로 두 스크립트가 같은 라벨 소스(OUTDOOR_FIELDS/
    INDOOR_FIELDS)를 참조하도록 한다.
    """
    labels = [label for _, label in OUTDOOR_FIELDS] + [label for _, label in INDOOR_FIELDS]
    return sorted(labels, key=len, reverse=True)


def known_disease_titles(guide_records: list[dict[str, Any]]) -> list[str]:
    titles = {
        r["metadata"]["title"]
        for r in guide_records
        if r["metadata"].get("category") == "disease_type"
    }
    return sorted(titles, key=len, reverse=True)


def extract_first_match(query: str, terms: list[str]) -> str | None:
    for term in terms:
        if term in query:
            return term
    return None


def guide_search(
    query: str,
    guide_records: list[dict[str, Any]],
    query_vector: list[float],
    place_types: list[str],
    disease_titles: list[str],
    top_k: int,
    matched_region: str | None = None,
) -> dict[str, Any]:
    """
    1단계: 질문에 질환명(열사병 등)이 있으면 그 질환 레코드로 정확히 좁힌다.
           없고 장소 라벨(논밭 등)이 있으면 related_place_types에 그 라벨이
           포함된 예방수칙 레코드로 좁힌다. 둘 다 없으면 전체를 대상으로 한다.
    2단계: 좁혀진(또는 전체) 후보 안에서 코사인 유사도로 정렬한다.

    matched_region(통계 검색에서 이미 찾은 지역명, 예: "부산")이 주어지면
    장소/질환 라벨 매칭 전에 질의에서 그 부분을 지운다. 장소 라벨 "산"이
    "부산"/"울산" 같은 지역명의 부분 문자열이라, 그대로 두면 지역명만
    있는 질문("부산은 몇 명이야?")도 "산" 장소 필터로 잘못 좁혀진다.
    """
    match_text = query.replace(matched_region, "") if matched_region else query
    matched_disease = extract_first_match(match_text, disease_titles)
    matched_place = extract_first_match(match_text, place_types)

    candidates = guide_records
    mode = "vector_only"
    if matched_disease:
        filtered = [r for r in guide_records if r["metadata"]["title"] == matched_disease]
        if filtered:
            candidates = filtered
            mode = "disease_filtered"
    elif matched_place:
        filtered = [r for r in guide_records if matched_place in r["metadata"]["related_place_types"]]
        if filtered:
            candidates = filtered
            mode = "place_filtered"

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
        "mode": mode,
        "matched_disease": matched_disease,
        "matched_place": matched_place,
        "candidate_count": len(candidates),
        "results": scored[:top_k],
    }


def main() -> None:
    args = parse_args()
    for path in (args.stats_embeddings, args.guide_embeddings):
        if not path.exists():
            raise FileNotFoundError(
                f"입력 파일을 찾을 수 없습니다: {path}\n"
                "먼저 embed_heatwave.py 를 각 청크 파일에 대해 실행해 임베딩 결과를 만드세요."
            )

    stats_records = load_records(args.stats_embeddings)
    guide_records = load_records(args.guide_embeddings)
    regions = known_regions(stats_records)
    place_types = known_place_types()
    disease_titles = known_disease_titles(guide_records)

    print(f"[정보] 모델 로드: {args.model}")
    model = SentenceTransformer(args.model)
    query_vector = model.encode([args.query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()

    stats_result = hybrid_search(
        query=args.query,
        records=stats_records,
        model=model,
        regions=regions,
        top_k=args.top_k,
    )
    guide_result = guide_search(
        query=args.query,
        guide_records=guide_records,
        query_vector=query_vector,
        place_types=place_types,
        disease_titles=disease_titles,
        top_k=args.top_k,
        matched_region=stats_result["matched_region"],
    )

    print(f"\n=== [통계 컬렉션] mode={stats_result['mode']} "
          f"(matched_region={stats_result['matched_region']}, 후보 {stats_result['candidate_count']}개) ===")
    for rank, item in enumerate(stats_result["results"], start=1):
        record_id = item["metadata"].get("record_id")
        print(f"  {rank}. ({item['score']:.4f}) record_id={record_id} chunk_id={item['chunk_id']}")
        print(f"     {item['text']}")

    print(f"\n=== [대처법 컬렉션] mode={guide_result['mode']} "
          f"(matched_disease={guide_result['matched_disease']}, matched_place={guide_result['matched_place']}, "
          f"후보 {guide_result['candidate_count']}개) ===")
    for rank, item in enumerate(guide_result["results"], start=1):
        guide_id = item["metadata"].get("guide_id")
        print(f"  {rank}. ({item['score']:.4f}) guide_id={guide_id} chunk_id={item['chunk_id']}")
        print(f"     {item['text']}")


if __name__ == "__main__":
    main()
