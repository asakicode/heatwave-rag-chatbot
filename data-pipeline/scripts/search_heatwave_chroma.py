#!/usr/bin/env python3
"""
온열질환 통계 + 대처법 통합 검색 (ChromaDB 버전)

배경:
- search_combined.py는 지역명/질환명/장소명을 파이썬 리스트 컴프리헨션으로
  직접 필터링하고, 코사인 유사도도 직접 계산해 정렬했다.
- 이 스크립트는 그 "필터링 + 정렬" 부분만 ChromaDB where 절 + collection.query()로
  대체한다. 질의문에서 지역/질환/장소 키워드를 뽑아내는 로직은 이미 검증된
  search_heatwave.py/search_combined.py의 함수를 그대로 재사용한다.
- load_heatwave_chroma.py가 만든 두 컬렉션(heatwave_statistics/heatwave_guide)을
  그대로 사용하며, 합치지 않는다.

전제:
- load_heatwave_chroma.py를 먼저 실행해 --chroma-path 위치에 컬렉션을
  적재해 두어야 한다.

사용 예시:
python search_heatwave_chroma.py --query "서울에서 논밭이나 산에서 발생한 사람은 몇 명이고 어떻게 대처해야 해?"
python search_heatwave_chroma.py --query "열사병 걸리면 어떻게 해야 해?"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from preprocess_chunk_heatwave import INDOOR_FIELDS, OUTDOOR_FIELDS
from search_heatwave import extract_region, known_regions

DEFAULT_MODEL = "kekeappa/kor-static-embedding-128"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="온열질환 통계+대처법 통합 검색 (ChromaDB)")
    parser.add_argument("--query", required=True, help="검색할 자연어 질문")
    parser.add_argument(
        "--stats-embeddings",
        type=Path,
        default=Path("../data/heatwave_embeddings.json"),
        help="지역/장소/질환 후보 어휘를 뽑기 위한 통계 임베딩 JSON 경로 (검색 자체는 ChromaDB로 수행)",
    )
    parser.add_argument(
        "--guide-embeddings",
        type=Path,
        default=Path("../data/heatwave_guide_embeddings.json"),
        help="지역/장소/질환 후보 어휘를 뽑기 위한 대처법 임베딩 JSON 경로",
    )
    parser.add_argument("--chroma-path", type=Path, default=Path("../data/chroma"))
    parser.add_argument("--stats-collection", default="heatwave_statistics")
    parser.add_argument("--guide-collection", default="heatwave_guide")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"기본값: {DEFAULT_MODEL}")
    parser.add_argument("--top-k", type=int, default=2, help="컬렉션별 반환할 청크 개수 (기본값: 2)")
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: records 필드가 비어 있거나 리스트가 아닙니다.")
    return records


def known_place_types() -> list[str]:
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


def filtered_count(collection, where: dict[str, Any] | None) -> int:
    if where is None:
        return collection.count()
    got = collection.get(where=where, include=[])
    return len(got["ids"])


def to_result_list(query_result: dict[str, Any]) -> list[dict[str, Any]]:
    """
    collection.query() 결과를 search_combined.py와 같은 형태(score/chunk_id/text/metadata)로 변환한다.
    컬렉션이 hnsw:space="cosine"으로 생성되어 있어, distance = 1 - cosine_similarity이다.
    따라서 score = 1 - distance로 되돌리면 기존 스크립트의 cosine_sim 값과 동일해진다.
    """
    ids = query_result["ids"][0]
    docs = query_result["documents"][0]
    metadatas = query_result["metadatas"][0]
    distances = query_result["distances"][0]
    return [
        {"score": 1 - dist, "chunk_id": chunk_id, "text": doc, "metadata": meta}
        for chunk_id, doc, meta, dist in zip(ids, docs, metadatas, distances)
    ]


def chroma_stats_search(
    collection,
    query_vector: list[float],
    query: str,
    regions: list[str],
    top_k: int,
) -> dict[str, Any]:
    matched_region = extract_region(query, regions)
    where = {"region": matched_region} if matched_region else None
    mode = "vector_only"
    count = filtered_count(collection, where)
    if where and count > 0:
        mode = "region_filtered"
    elif where and count == 0:
        where = None
        count = collection.count()

    query_result = collection.query(query_embeddings=[query_vector], n_results=min(top_k, count), where=where)
    return {
        "mode": mode,
        "matched_region": matched_region,
        "candidate_count": count,
        "results": to_result_list(query_result),
    }


def chroma_guide_search(
    collection,
    query_vector: list[float],
    query: str,
    place_types: list[str],
    disease_titles: list[str],
    top_k: int,
    matched_region: str | None = None,
) -> dict[str, Any]:
    """
    search_combined.py의 guide_search()와 동일한 우선순위(질환명 > 장소명 > 전체)로
    where 절을 구성한다. related_place_types 리스트는 load_heatwave_chroma.py에서
    이미 place_<장소명>=True 형태의 boolean 스칼라로 펼쳐 저장했기 때문에,
    where={f"place_{matched_place}": True}로 정확히 일치시킬 수 있다.
    """
    match_text = query.replace(matched_region, "") if matched_region else query
    matched_disease = extract_first_match(match_text, disease_titles)
    matched_place = extract_first_match(match_text, place_types)

    where: dict[str, Any] | None = None
    mode = "vector_only"
    if matched_disease:
        where = {"title": matched_disease}
        mode = "disease_filtered"
    elif matched_place:
        where = {f"place_{matched_place}": True}
        mode = "place_filtered"

    count = filtered_count(collection, where)
    if where and count == 0:
        where = None
        mode = "vector_only"
        count = collection.count()

    query_result = collection.query(query_embeddings=[query_vector], n_results=min(top_k, count), where=where)
    return {
        "mode": mode,
        "matched_disease": matched_disease,
        "matched_place": matched_place,
        "candidate_count": count,
        "results": to_result_list(query_result),
    }


def main() -> None:
    args = parse_args()
    for path in (args.stats_embeddings, args.guide_embeddings):
        if not path.exists():
            raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {path}")
    if not args.chroma_path.exists():
        raise FileNotFoundError(
            f"ChromaDB 경로를 찾을 수 없습니다: {args.chroma_path}\n"
            "먼저 load_heatwave_chroma.py를 실행해 컬렉션을 적재하세요."
        )

    stats_records = load_records(args.stats_embeddings)
    guide_records = load_records(args.guide_embeddings)
    regions = known_regions(stats_records)
    place_types = known_place_types()
    disease_titles = known_disease_titles(guide_records)

    client = chromadb.PersistentClient(path=str(args.chroma_path))
    col_stats = client.get_collection(args.stats_collection)
    col_guide = client.get_collection(args.guide_collection)

    print(f"[정보] 모델 로드: {args.model}")
    model = SentenceTransformer(args.model)
    query_vector = model.encode([args.query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()

    stats_result = chroma_stats_search(col_stats, query_vector, args.query, regions, args.top_k)
    guide_result = chroma_guide_search(
        col_guide,
        query_vector,
        args.query,
        place_types,
        disease_titles,
        args.top_k,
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
