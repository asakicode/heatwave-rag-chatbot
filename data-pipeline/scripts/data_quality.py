#!/usr/bin/env python3
"""
1주차 데이터 품질 검증 유틸리티

파이프라인 단계마다 최소한의 검증을 수행해
'조용한 실패'를 줄이는 것이 목표입니다.
"""

from __future__ import annotations

from typing import Any


class DataQualityError(Exception):
    """데이터 품질 검증 실패."""


def validate_heatwave_payload(payload: dict[str, Any], *, min_records: int = 1) -> None:
    """
    행정안전부 폭염 인명피해 API 수집 결과(JSON) 품질 검증.

    검증 항목:
    - records 리스트 존재 및 최소 건수
    - record_count 메타데이터와 실제 건수 일치
    - 각 레코드가 dict 타입인지 확인
    """
    records = payload.get("records")
    if not isinstance(records, list):
        raise DataQualityError("records 필드가 리스트가 아닙니다.")

    if len(records) < min_records:
        raise DataQualityError(
            f"레코드 수 부족: {len(records)}건 (최소 {min_records}건 필요)"
        )

    declared_count = payload.get("record_count")
    if declared_count is not None and declared_count != len(records):
        raise DataQualityError(
            f"record_count 불일치: 메타데이터={declared_count}, 실제={len(records)}"
        )

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataQualityError(f"records[{index}]가 객체(dict)가 아닙니다.")

    print(f"[품질 검증 통과] 온열질환 — {len(records)}건 이상 없음")
def validate_posts_payload(payload: dict[str, Any], *, min_records: int = 1) -> None:
    """
    게시글(posts) 수집 결과(JSON) 품질 검증.

    검증 항목:
    - records 리스트 존재 및 최소 건수
    - record_count 메타데이터와 실제 건수 일치
    - 각 레코드가 dict 타입이며 필수 필드(userId, id, title, body)를 포함하는지 확인
    """
    records = payload.get("records")
    if not isinstance(records, list):
        raise DataQualityError("records 필드가 리스트가 아닙니다.")

    if len(records) < min_records:
        raise DataQualityError(
            f"레코드 수 부족: {len(records)}건 (최소 {min_records}건 필요)"
        )

    declared_count = payload.get("record_count")
    if declared_count is not None and declared_count != len(records):
        raise DataQualityError(
            f"record_count 불일치: 메타데이터={declared_count}, 실제={len(records)}"
        )

    required_fields = {"userId", "id", "title", "body"}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataQualityError(f"records[{index}]가 객체(dict)가 아닙니다.")
        missing = required_fields - record.keys()
        if missing:
            raise DataQualityError(f"records[{index}]에 필수 필드 누락: {missing}")

    print(f"[품질 검증 통과] posts — {len(records)}건 이상 없음")


def validate_guide_payload(payload: dict[str, Any], *, min_records: int = 1) -> None:
    """
    온열질환 대처법/예방수칙 원문(raw_heatwave_guide.json) 품질 검증.

    검증 항목:
    - records 리스트 존재 및 최소 건수
    - record_count 메타데이터와 실제 건수 일치
    - 각 레코드가 dict 타입이며 필수 필드(guide_id, category, title, body, related_place_types)를 포함하는지 확인
    - category가 disease_type/prevention 중 하나인지 확인
    """
    records = payload.get("records")
    if not isinstance(records, list):
        raise DataQualityError("records 필드가 리스트가 아닙니다.")

    if len(records) < min_records:
        raise DataQualityError(
            f"레코드 수 부족: {len(records)}건 (최소 {min_records}건 필요)"
        )

    declared_count = payload.get("record_count")
    if declared_count is not None and declared_count != len(records):
        raise DataQualityError(
            f"record_count 불일치: 메타데이터={declared_count}, 실제={len(records)}"
        )

    required_fields = {"guide_id", "category", "title", "body", "related_place_types"}
    valid_categories = {"disease_type", "prevention"}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataQualityError(f"records[{index}]가 객체(dict)가 아닙니다.")
        missing = required_fields - record.keys()
        if missing:
            raise DataQualityError(f"records[{index}]에 필수 필드 누락: {missing}")
        if record["category"] not in valid_categories:
            raise DataQualityError(
                f"records[{index}].category 값이 올바르지 않습니다: {record['category']!r}"
            )
        if not isinstance(record["related_place_types"], list):
            raise DataQualityError(f"records[{index}].related_place_types는 리스트여야 합니다.")

    print(f"[품질 검증 통과] guide — {len(records)}건 이상 없음")