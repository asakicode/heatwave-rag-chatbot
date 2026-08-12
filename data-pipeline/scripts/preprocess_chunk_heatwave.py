#!/usr/bin/env python3
"""
온열질환(폭염 인명피해) 통계 전처리 및 청킹

기능:
- day1_requests_crawler.py로 받은 raw_heatwave.json(지역별 숫자 통계) 로드
- 지역별 숫자 통계를 자연어 문장으로 변환 (데이터-투-텍스트, 장소 단위로 세분화)
- 문장(총괄 1개 + 실외 장소별 8개 + 실내 장소별 5개) 단위 청킹
  (문장이 길면 슬라이딩 윈도우로 추가 분할)
- 청킹 결과를 재현 가능한 JSON으로 저장

주의:
- 이 데이터는 week2 페르소나 데이터와 달리 원본에 서술형 텍스트가 없는
  숫자 통계표입니다. 그래서 문장 생성(build_heatwave_units) 단계를 먼저 거친 뒤
  week2와 동일한 문단 우선 + 슬라이딩 윈도우 청킹을 적용합니다.
- 장소 하나당 문장 하나(예: "논밭에서 17명 발생")로 분리한 이유: 실외 8개/실내 5개
  장소 숫자를 한 문장에 모두 이어붙이면, "논밭"만 묻는 질문에서도 나머지 7개
  장소 정보가 함께 임베딩되어 유사도가 희석된다(관측된 문제: 특정 장소 질문에서
  관련 없는 청크가 상위/음수 유사도로 뒤섞임). 장소별로 쪼개면 해당 장소만 담은
  청크가 정확히 매칭되어 벡터 검색의 변별력이 올라간다.
- 문장 하나가 --max-chars보다 짧은 경우가 대부분이라 슬라이딩 윈도우 분할은 거의
  발동하지 않고, 레코드당 14개 문장 청크(총괄 1 + 실외 8 + 실내 5)가 생성되는
  것이 정상입니다.

사용 예시:
python day1_requests_crawler.py --service-key YOUR_KEY --year 2023
python preprocess_chunk_heatwave.py \
  --input ../data/raw_heatwave.json \
  --output ../data/heatwave_chunks.json \
  --max-chars 400 \
  --overlap-chars 50
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chunking_utils import chunk_text, normalize_text
from data_quality import validate_heatwave_payload


DEFAULT_MAX_CHARS = 400
DEFAULT_OVERLAP_CHARS = 50

# data.go.kr "HeatWaveCasualtiesRegion"(서비스ID 1741000) 응답 필드 명세 기준 한글 라벨
# 출처: https://www.data.go.kr/data/15077974/openapi.do (Response Element)
OUTDOOR_FIELDS: list[tuple[str, str]] = [
    ("otdoor_otdoor_wrkpl", "실외 작업장"),
    ("otdoor_field", "운동장"),
    ("otdoor_farmland", "논밭"),
    ("otdoor_mountain", "산"),
    ("otdoor_river", "강가·해변"),
    ("otdoor_road", "길가"),
    ("otdoor_resarea_arund", "주거지 주변"),
    ("otdoor_etc", "기타 실외"),
]

INDOOR_FIELDS: list[tuple[str, str]] = [
    ("indoor_house", "집"),
    ("indoor_bildg", "건물"),
    ("indoor_wrkpl", "실내 작업장"),
    ("indoor_greenhouse", "비닐하우스"),
    ("indoor_etc", "기타 실내"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="온열질환 통계 전처리 및 청킹 스크립트")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("../data/raw_heatwave.json"),
        help="원본 온열질환 JSON 경로",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../data/heatwave_chunks.json"),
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


def load_heatwave(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    validate_heatwave_payload(payload, min_records=1)
    return payload


def to_int(record: dict[str, Any], field: str) -> int:
    raw = record.get(field, "0")
    try:
        return int(str(raw).replace(",", "").strip() or "0")
    except ValueError:
        raise ValueError(f"'{field}' 값을 정수로 변환할 수 없습니다: {raw!r}")


def get_record_id(record: dict[str, Any]) -> str:
    year = str(record.get("bas_yy", "")).strip()
    region = str(record.get("regi", "")).strip()
    if not year or not region:
        raise ValueError("bas_yy(기준년도) 또는 regi(지역)가 비어 있는 레코드가 있습니다.")
    return f"{year}_{region}"


def build_heatwave_units(record: dict[str, Any]) -> list[dict[str, Any]]:
    """
    지역별 온열질환 숫자 통계를 장소 단위로 쪼갠 짧은 문장들로 변환합니다.
    (데이터-투-텍스트, 장소별 세분화)

    각 unit은 {"text": 문장, "metadata_extra": 그 문장에만 해당하는 추가 메타데이터}
    형태이며, 총괄 1개 + 실외 장소별 8개 + 실내 장소별 5개, 총 14개를 반환합니다.
    metadata_extra는 전부 스칼라(str/int)만 사용해 ChromaDB where 필터와도
    바로 호환되도록 합니다.
    """
    year = str(record.get("bas_yy", "")).strip()
    region = str(record.get("regi", "")).strip()
    tot = to_int(record, "tot")
    otdoor_subtot = to_int(record, "otdoor_subtot")
    indoor_subtot = to_int(record, "indoor_subtot")
    region_phrase = region if region == "전국" else f"{region} 지역"

    units: list[dict[str, Any]] = [
        {
            "text": normalize_text(
                f"{year}년 {region_phrase} 온열질환자는 총 {tot}명 발생했다. "
                f"이 중 실외에서 {otdoor_subtot}명, 실내에서 {indoor_subtot}명이 발생했다."
            ),
            "metadata_extra": {"chunk_type": "total"},
        }
    ]

    for key, label in OUTDOOR_FIELDS:
        count = to_int(record, key)
        units.append(
            {
                "text": normalize_text(
                    f"{year}년 {region_phrase} 실외 {label}에서 온열질환자 {count}명이 발생했다."
                ),
                "metadata_extra": {
                    "chunk_type": "outdoor_breakdown",
                    "location_type": "outdoor",
                    "place": label,
                    "count": count,
                },
            }
        )

    for key, label in INDOOR_FIELDS:
        count = to_int(record, key)
        units.append(
            {
                "text": normalize_text(
                    f"{year}년 {region_phrase} 실내 {label}에서 온열질환자 {count}명이 발생했다."
                ),
                "metadata_extra": {
                    "chunk_type": "indoor_breakdown",
                    "location_type": "indoor",
                    "place": label,
                    "count": count,
                },
            }
        )

    return units


def extract_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """
    연도/지역 기준 필터링에 사용할 메타데이터를 추출합니다.
    """
    region = str(record.get("regi", "")).strip()
    return {
        "record_id": get_record_id(record),
        "year": str(record.get("bas_yy", "")).strip(),
        "region": region,
        "is_national_total": region == "전국",
        "total": to_int(record, "tot"),
        "outdoor_total": to_int(record, "otdoor_subtot"),
        "indoor_total": to_int(record, "indoor_subtot"),
    }


def dedupe_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    (연도, 지역) 기준 중복 레코드를 제거합니다. (먼저 등장한 레코드 유지)
    """
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for record in records:
        record_id = get_record_id(record)
        if record_id in seen:
            continue
        seen.add(record_id)
        unique.append(record)
    return unique


def preprocess_and_chunk(
    payload: dict[str, Any],
    max_chars: int,
    overlap_chars: int,
) -> dict[str, Any]:
    records = payload.get("records", [])
    if not isinstance(records, list):
        raise ValueError("records 필드는 리스트여야 합니다.")

    unique_records = dedupe_records(records)
    chunks: list[dict[str, Any]] = []

    for record in unique_records:
        if not isinstance(record, dict):
            raise ValueError("records 항목은 객체(dict)여야 합니다.")

        record_id = get_record_id(record)
        base_metadata = extract_metadata(record)
        units = build_heatwave_units(record)

        index = 0
        for unit in units:
            text_chunks = chunk_text(unit["text"], max_chars=max_chars, overlap_chars=overlap_chars)
            for chunk_text_value in text_chunks:
                chunks.append(
                    {
                        "chunk_id": f"{record_id}_chunk_{index}",
                        "record_id": record_id,
                        "chunk_index": index,
                        "text": chunk_text_value,
                        "metadata": {**base_metadata, **unit["metadata_extra"]},
                    }
                )
                index += 1

    return {
        "source": payload.get("source"),
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunking_config": {
            "strategy": "paragraph_first_then_sliding_window",
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
            "rules": [
                "숫자 통계 필드를 장소 단위 문장(총괄 1 + 실외 8 + 실내 5)으로 변환",
                "연속 공백/줄바꿈 정규화",
                "문장 단위 분할 후 max_chars 초과 시 overlap 적용",
                "(연도, 지역) 기준 중복 레코드 제거",
            ],
        },
        "record_count": len(unique_records),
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
        raise FileNotFoundError(
            f"입력 파일을 찾을 수 없습니다: {args.input}\n"
            "먼저 day1_requests_crawler.py 를 실행해 온열질환 데이터를 받으세요."
        )

    source_payload = load_heatwave(args.input)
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

    print(
        f"[품질 검증 통과] chunks — {len(chunks)}건, 빈 text 없음"
    )
    print(
        f"[완료] {chunked_payload['record_count']}개 지역 레코드 -> "
        f"{chunked_payload['chunk_count']}개 청크 저장: {args.output}"
    )


if __name__ == "__main__":
    main()
