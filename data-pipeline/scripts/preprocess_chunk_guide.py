#!/usr/bin/env python3
"""
온열질환 대처법/예방수칙 원문 전처리 및 청킹

기능:
- raw_heatwave_guide.json(질환유형별 응급처치 + 장소/상황별 예방수칙 원문) 로드
- 이미 서술형 문장인 원문을 문단(정의/증상/응급처치 또는 정의/수칙) 단위로 청킹
  (문단이 길면 슬라이딩 윈도우로 추가 분할) — chunking_utils는 preprocess_chunk_heatwave.py와 공유
- 통계 데이터(heatwave_chunks.json)의 metadata.region 발생 장소 라벨과 이어지도록
  related_place_types를 metadata에 그대로 실어 보낸다.

주의:
- 이 데이터는 raw_heatwave.json(숫자 통계)과 달리 원문 자체가 이미 서술형 문장이라
  build_heatwave_text 같은 데이터-투-텍스트 변환 단계가 필요 없다.

사용 예시:
python preprocess_chunk_guide.py \
  --input ../data/raw_heatwave_guide.json \
  --output ../data/heatwave_guide_chunks.json \
  --max-chars 400 \
  --overlap-chars 50
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chunking_utils import chunk_text
from data_quality import validate_guide_payload


DEFAULT_MAX_CHARS = 400
DEFAULT_OVERLAP_CHARS = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="온열질환 대처법/예방수칙 전처리 및 청킹 스크립트")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("../data/raw_heatwave_guide.json"),
        help="원본 대처법/예방수칙 JSON 경로",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../data/heatwave_guide_chunks.json"),
        help="청킹 결과 저장 경로",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"청크 최대 문자 수 (기본값: {DEFAULT_MAX_CHARS})",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=DEFAULT_OVERLAP_CHARS,
        help=f"청크 간 겹침 문자 수 (기본값: {DEFAULT_OVERLAP_CHARS})",
    )
    return parser.parse_args()


def load_guide(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    validate_guide_payload(payload, min_records=1)
    return payload


def extract_metadata(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "guide_id": record["guide_id"],
        "category": record["category"],
        "title": record["title"],
        "related_place_types": list(record["related_place_types"]),
    }


def preprocess_and_chunk(
    payload: dict[str, Any],
    max_chars: int,
    overlap_chars: int,
) -> dict[str, Any]:
    records = payload.get("records", [])
    if not isinstance(records, list):
        raise ValueError("records 필드는 리스트여야 합니다.")

    chunks: list[dict[str, Any]] = []

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("records 항목은 객체(dict)여야 합니다.")

        guide_id = record["guide_id"]
        metadata = extract_metadata(record)
        text_chunks = chunk_text(record["body"], max_chars=max_chars, overlap_chars=overlap_chars)

        for index, chunk_text_value in enumerate(text_chunks):
            chunks.append(
                {
                    "chunk_id": f"{guide_id}_chunk_{index}",
                    "record_id": guide_id,
                    "chunk_index": index,
                    "text": chunk_text_value,
                    "metadata": metadata,
                }
            )

    return {
        "source": payload.get("source"),
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunking_config": {
            "strategy": "paragraph_first_then_sliding_window",
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
            "rules": [
                "원문이 이미 서술형 문장이라 데이터-투-텍스트 변환 없이 바로 청킹",
                "문단(정의/증상/응급처치 또는 정의/수칙) 단위 분할 후 max_chars 초과 시 overlap 적용",
            ],
        },
        "record_count": len(records),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }


def save_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {args.input}")

    source_payload = load_guide(args.input)
    chunked_payload = preprocess_and_chunk(
        payload=source_payload,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )
    save_json(chunked_payload, args.output)

    chunks = chunked_payload.get("chunks", [])
    if chunked_payload.get("chunk_count") != len(chunks):
        raise ValueError(
            f"chunk_count 불일치: 메타데이터={chunked_payload.get('chunk_count')}, "
            f"실제={len(chunks)}"
        )
    empty_text = [c.get("chunk_id") for c in chunks if not str(c.get("text", "")).strip()]
    if empty_text:
        raise ValueError(f"빈 text 청크 발견: {empty_text[:3]}")

    print(f"[품질 검증 통과] chunks — {len(chunks)}건, 빈 text 없음")
    print(
        f"[완료] {chunked_payload['record_count']}개 가이드 레코드 -> "
        f"{chunked_payload['chunk_count']}개 청크 저장: {args.output}"
    )


if __name__ == "__main__":
    main()
