"""대한민국 시도 choropleth 지도 (heatwave_app.py 전용).

GeoJSON 피처의 `properties.name`은 정식 행정명칭(예: "경기도")을 쓰지만,
온열질환 통계 컬렉션의 region 값은 축약형(예: "경기")을 쓴다. 이 모듈은 그 둘을
잇는 명시적 매핑을 관리한다 (NLP 질문 매칭용인 heatwave_rag.REGION_SYNONYMS와는
별개의 관심사이며, 절대 서로 재사용하지 않는다 — 하나가 바뀌어도 다른 하나가
깨지지 않아야 한다).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import plotly.express as px
import plotly.graph_objects as go

from src.heatwave_rag import RegionTotal

GEOJSON_PATH = Path(__file__).resolve().parents[1] / "data" / "geo" / "skorea_provinces_2018.geojson"

# 통계 데이터의 축약 지역명 -> GeoJSON properties.name (정식 행정명칭)
REGION_TO_GEOJSON_NAME: dict[str, str] = {
    "서울": "서울특별시",
    "부산": "부산광역시",
    "대구": "대구광역시",
    "인천": "인천광역시",
    "광주": "광주광역시",
    "대전": "대전광역시",
    "울산": "울산광역시",
    "세종": "세종특별자치시",
    "경기": "경기도",
    "강원": "강원도",
    "충북": "충청북도",
    "충남": "충청남도",
    "전북": "전라북도",
    "전남": "전라남도",
    "경북": "경상북도",
    "경남": "경상남도",
    "제주": "제주특별자치도",
}

GEOJSON_NAME_TO_REGION: dict[str, str] = {v: k for k, v in REGION_TO_GEOJSON_NAME.items()}


def load_korea_geojson() -> dict[str, Any]:
    with GEOJSON_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def verify_region_mapping(geojson: dict[str, Any], totals: list[RegionTotal]) -> list[str]:
    """totals에 등장하는 모든 지역이 geojson과 매핑되는지 확인하고, 안 되는 지역명 목록을 반환한다."""
    feature_names = {feat["properties"]["name"] for feat in geojson["features"]}
    missing = []
    for r in totals:
        if r.is_national_total:
            continue
        geojson_name = REGION_TO_GEOJSON_NAME.get(r.region)
        if geojson_name is None or geojson_name not in feature_names:
            missing.append(r.region)
    return missing


def build_region_choropleth(
    geojson: dict[str, Any], totals: list[RegionTotal], selected_region: str | None
) -> go.Figure:
    """지역별 total 값에 비례한 choropleth 지도를 만들고, 선택된 지역을 강조 표시한다."""
    rows = [
        {
            "region": r.region,
            "geojson_name": REGION_TO_GEOJSON_NAME[r.region],
            "total": r.total,
        }
        for r in totals
        if not r.is_national_total
    ]

    fig = px.choropleth(
        rows,
        geojson=geojson,
        locations="geojson_name",
        featureidkey="properties.name",
        color="total",
        color_continuous_scale="OrRd",
        custom_data=["region", "total"],
    )
    fig.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>온열질환자 수: %{customdata[1]:,}명<extra></extra>",
        marker_line_color="white",
        marker_line_width=1,
    )

    if selected_region is not None:
        selected_geojson_name = REGION_TO_GEOJSON_NAME.get(selected_region)
        if selected_geojson_name is not None:
            fig.add_trace(
                go.Choropleth(
                    geojson=geojson,
                    locations=[selected_geojson_name],
                    z=[1],
                    featureidkey="properties.name",
                    showscale=False,
                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                    marker_line_color="#1f77b4",
                    marker_line_width=4,
                    hoverinfo="skip",
                )
            )

    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        coloraxis_colorbar={"title": "발생 인원"},
        height=420,
    )
    return fig
