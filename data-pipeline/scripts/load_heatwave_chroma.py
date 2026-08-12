#!/usr/bin/env python3
"""
온열질환 통계/대처법 임베딩을 ChromaDB에 적재

배경:
- search_heatwave.py/search_combined.py는 지역명·질환명·장소명을 파이썬으로
  exact-match 필터링한 뒤 코사인 유사도로 정렬하는 2단계 로직을 직접 구현했다.
  이 스크립트는 그 필터링+정렬을 ChromaDB where 절 + 벡터 검색으로 대체한다.
- 두 컬렉션(heatwave_statistics/heatwave_guide)은 합치지 않고 그대로 유지한다.

주의(스키마 변환):
- 대처법 레코드의 metadata.related_place_types는 리스트(예: ["논밭"])다.
  ChromaDB의 where 필터는 스칼라(str/int/float/bool) 값만 지원하므로,
  리스트를 그대로 넣으면(예: str(list) 형태) exact-match where가 항상
  실패한다. 그래서 place 값마다 `place_<장소명>: True` 형태의 boolean
  스칼라 필드로 펼쳐서 저장한다.
- 통계 컬렉션의 metadata는 원래부터 전부 스칼라라 변환이 필요 없다.

사용 예시:
python load_heatwave_chroma.py --chroma-path ../data/chroma --reset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="온열질환 임베딩 -> ChromaDB 적재")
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
        help="embed_heatwave.py 결과(대처법) JSON 경로",
    )
    parser.add_argument("--chroma-path", type=Path, default=Path("../data/chroma"))
    parser.add_argument("--stats-collection", default="heatwave_statistics")
    parser.add_argument("--guide-collection", default="heatwave_guide")
    parser.add_argument("--reset", action="store_true", help="기존 컬렉션을 삭제하고 다시 적재")
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: records 필드가 비어 있거나 리스트가 아닙니다.")
    return records


def flatten_scalar_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """리스트가 아닌 단순 metadata(통계 컬렉션)를 그대로 스칼라로 통과시킨다."""
    flat: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        else:
            flat[key] = str(value)
    return flat


def flatten_guide_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """
    대처법 metadata를 평탄화한다. related_place_types(list)는 place_<장소명>=True로 펼친다.
    """
    flat: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if key == "related_place_types":
            for place in value or []:
                flat[f"place_{place}"] = True
            continue
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        else:
            flat[key] = str(value)
    return flat


def get_or_create_collection(client: chromadb.PersistentClient, name: str, reset: bool):
    if reset:
        try:
            client.delete_collection(name)
            print(f"[정보] 기존 컬렉션 삭제: {name}")
        except (ValueError, chromadb.errors.NotFoundError):
            pass
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def ingest(collection, records: list[dict[str, Any]], flatten_fn) -> int:
    ids = [str(r["chunk_id"]) for r in records]
    embeddings = [r["embedding"] for r in records]
    documents = [str(r["text"]) for r in records]
    metadatas = [flatten_fn(r.get("metadata", {})) for r in records]
    collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    return len(records)


def main() -> None:
    args = parse_args()
    for path in (args.stats_embeddings, args.guide_embeddings):
        if not path.exists():
            raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {path}")

    client = chromadb.PersistentClient(path=str(args.chroma_path))

    stats_records = load_records(args.stats_embeddings)
    col_stats = get_or_create_collection(client, args.stats_collection, args.reset)
    n_stats = ingest(col_stats, stats_records, flatten_scalar_metadata)
    print(f"[완료] {args.stats_collection}: {n_stats}건 적재 (count={col_stats.count()})")

    guide_records = load_records(args.guide_embeddings)
    col_guide = get_or_create_collection(client, args.guide_collection, args.reset)
    n_guide = ingest(col_guide, guide_records, flatten_guide_metadata)
    print(f"[완료] {args.guide_collection}: {n_guide}건 적재 (count={col_guide.count()})")


if __name__ == "__main__":
    main()
