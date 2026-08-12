#!/usr/bin/env python3
"""
텍스트 정규화 및 문단 우선 + 슬라이딩 윈도우 청킹 공통 유틸리티

preprocess_chunk_heatwave.py(통계 데이터-투-텍스트)와
preprocess_chunk_guide.py(온열질환 대처법 원문)가 공통으로 사용한다.
"""
from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """
    텍스트 정규화: 앞뒤 공백 제거, 연속 공백/줄바꿈 정리.
    """
    cleaned = text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def split_paragraphs(text: str) -> list[str]:
    """
    \\n\\n 기준으로 문단을 1차 분할합니다.
    """
    raw_parts = re.split(r"\n\s*\n", text)
    paragraphs = [normalize_text(part) for part in raw_parts if normalize_text(part)]
    return paragraphs or [text]


def chunk_paragraph(paragraph: str, max_chars: int, overlap_chars: int) -> list[str]:
    """
    긴 문단을 max_chars 이하 슬라이딩 윈도우로 분할합니다.
    """
    if len(paragraph) <= max_chars:
        return [paragraph]

    chunks: list[str] = []
    start = 0
    while start < len(paragraph):
        end = min(start + max_chars, len(paragraph))
        chunks.append(paragraph[start:end].strip())
        if end >= len(paragraph):
            break
        start = max(end - overlap_chars, start + 1)

    return [chunk for chunk in chunks if chunk]


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("--max-chars 값은 1 이상이어야 합니다.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("--overlap-chars는 0 이상이고 --max-chars보다 작아야 합니다.")

    chunks: list[str] = []
    for paragraph in split_paragraphs(text):
        chunks.extend(chunk_paragraph(paragraph, max_chars, overlap_chars))
    return chunks
