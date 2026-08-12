"""4주차 확장: 온열질환 통계 + 대처법 검색/시각화 Streamlit 대시보드."""

from __future__ import annotations

from pathlib import Path
# Week 5 추가: 브라우저 쿠키나 개인정보 대신 임의 UUID로 로그 세션을 구분한다.
from uuid import uuid4

import pandas as pd
import streamlit as st

from src.config import get_settings
# Week 5 추가: Streamlit의 사용자 행동을 로컬/Cloud Run 로그 수집기로 보낸다.
from src.event_logger import send_event
from src.heatwave_geo import build_region_choropleth, load_korea_geojson
from src.heatwave_rag import (
    build_guide_where,
    build_stats_where,
    check_gemini_health,
    extract_keyword_filters,
    find_related_guides,
    get_place_breakdown,
    get_region_totals,
    semantic_search,
    synthesize_answer,
)
from src.rag import load_chroma_collection, load_embedding_model, validate_persona_db

ANALYTICS_PAGE = "week4-heatwave-streamlit"
ALL_REGIONS_LABEL = "전체 지역 비교"
PROJECT_SUMMARY = (
    "공공데이터 API → 데이터-투-텍스트 변환 → 임베딩 → ChromaDB 하이브리드 검색 → "
    "Gemini 자연어 질의응답까지, 전체 데이터 파이프라인을 직접 구축한 프로젝트입니다."
)


st.set_page_config(
    page_title="온열질환 통계 · 대처법",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Chroma DB에 연결하는 중입니다.")
def cached_collection(db_path: str, collection_name: str):
    return load_chroma_collection(Path(db_path), collection_name)


@st.cache_resource(show_spinner="임베딩 모델을 불러오는 중입니다.")
def cached_embedding_model(model_name: str, backend: str, device: str, model_path: str):
    return load_embedding_model(model_name, backend, device, Path(model_path))


@st.cache_resource(show_spinner=False)
def cached_geojson():
    return load_korea_geojson()


@st.cache_data(ttl=300, show_spinner="Gemini API 상태를 확인하는 중입니다.")
def cached_gemini_health(api_key: str, model_name: str):
    return check_gemini_health(api_key, model_name)


def render_guide_cards(place: str, guide_collection) -> None:
    guides = find_related_guides(guide_collection, place)
    if not guides:
        st.caption("이 장소에 연결된 예방수칙 안내가 없습니다.")
        return
    for guide in guides:
        with st.expander(f"🛡️ {guide.title}"):
            st.write(guide.body)


def render_chat_history() -> None:
    for turn in st.session_state.heatwave_chat:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if turn["stats_hits"] or turn["guide_hits"]:
                with st.expander("근거 보기"):
                    for text in turn["stats_hits"]:
                        st.caption(f"[통계] {text}")
                    for text in turn["guide_hits"]:
                        st.caption(f"[대처법] {text}")


def render_system_status(
    *, db_ready: bool, stats_collection, guide_collection, llm_label: str, llm_status_label: str
) -> None:
    with st.expander("⚙️ 시스템 상태 (개발자용)", expanded=False):
        cols = st.columns(3)
        cols[0].metric("Chroma 상태", "정상" if db_ready else "확인 필요")
        chunk_count = (stats_collection.count() + guide_collection.count()) if db_ready else None
        cols[1].metric("청크 수 (통계+대처법)", f"{chunk_count:,}" if chunk_count else "-")
        cols[2].metric(f"{llm_label} 상태", llm_status_label)


def main() -> None:
    settings = get_settings()

    # Week 5 추가: 행동 로그의 익명 세션 ID를 만들고 재실행 사이에 유지한다.
    if "analytics_session_id" not in st.session_state:
        st.session_state.analytics_session_id = str(uuid4())
    analytics_session_id = st.session_state.analytics_session_id

    # Week 5 추가: 재실행마다 page_view가 중복되지 않도록 최초 한 번만 전송한다.
    if not st.session_state.get("page_view_logged"):
        st.session_state.page_view_logged = send_event(
            collector_url=settings.log_collector_url,
            event_type="page_view",
            session_id=analytics_session_id,
            page=ANALYTICS_PAGE,
            properties={"app": "heatwave-streamlit-rag"},
        )

    db_status = validate_persona_db(settings.heatwave_db_path)
    db_ready = db_status.ok
    db_path = str(settings.heatwave_db_path)

    if settings.llm_provider == "ollama":
        llm_label = "Ollama"
        llm_ready = bool(settings.ollama_base_url and settings.ollama_model)
        llm_status_label = "준비됨" if llm_ready else "API 설정 필요"
    else:
        llm_label = "Gemini"
        gemini_health = cached_gemini_health(settings.gemini_api_key, settings.gemini_model)
        llm_ready = gemini_health.ok
        llm_status_label = f"{gemini_health.label} · {gemini_health.checked_at} 확인"

    # 1. 헤더 + 한줄 요약
    st.title("온열질환 통계 · 대처법 대시보드")
    st.caption(PROJECT_SUMMARY)

    stats_collection = cached_collection(db_path, settings.heatwave_stats_collection) if db_ready else None
    guide_collection = cached_collection(db_path, settings.heatwave_guide_collection) if db_ready else None

    # Week 5 추가: Chroma가 준비된 뒤 적재 청크 수를 최초 한 번만 기록한다.
    if db_ready and not st.session_state.get("data_loaded_logged"):
        st.session_state.data_loaded_logged = send_event(
            collector_url=settings.log_collector_url,
            event_type="data_loaded",
            session_id=analytics_session_id,
            page=ANALYTICS_PAGE,
            properties={
                "record_count": stats_collection.count() + guide_collection.count()
            },
        )

    if not db_ready:
        st.warning(db_status.message)
        st.caption("누락 항목: " + ", ".join(db_status.missing))
        render_system_status(
            db_ready=db_ready, stats_collection=stats_collection, guide_collection=guide_collection,
            llm_label=llm_label, llm_status_label=llm_status_label,
        )
        return

    totals = get_region_totals(stats_collection)
    region_options = [ALL_REGIONS_LABEL] + [r.region for r in totals if not r.is_national_total]
    national_region = next(r.region for r in totals if r.is_national_total)
    canonical_places = [b.place for b in get_place_breakdown(stats_collection, national_region)]

    with st.sidebar:
        st.header("지역 · 장소 필터")
        region_choice = st.selectbox("지역", region_options)
        place_choice = "전체"
        breakdown = []
        if region_choice != ALL_REGIONS_LABEL:
            breakdown = get_place_breakdown(stats_collection, region_choice)
            place_options = ["전체"] + [b.place for b in breakdown]
            place_choice = st.selectbox("장소", place_options)
        st.divider()
        n_results = st.slider("AI 답변 근거 개수(컬렉션별)", 1, 5, 3)

    # 2. 지도 (지역 선택 겸 시각화)
    st.subheader("지역별 발생 현황 지도")
    geojson = cached_geojson()
    highlighted_region = region_choice if region_choice != ALL_REGIONS_LABEL else None
    fig = build_region_choropleth(geojson, totals, highlighted_region)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # 3. 선택 지역 통계 카드
    card_region_name = region_choice if region_choice != ALL_REGIONS_LABEL else national_region
    card_region = next(r for r in totals if r.region == card_region_name)
    st.subheader(f"{card_region_name} 통계 요약")
    outdoor_pct = (card_region.outdoor_total / card_region.total * 100) if card_region.total else 0
    indoor_pct = (card_region.indoor_total / card_region.total * 100) if card_region.total else 0
    summary_cols = st.columns(3)
    summary_cols[0].metric("총 발생", f"{card_region.total:,}명")
    summary_cols[1].metric("실외", f"{card_region.outdoor_total:,}명", f"{outdoor_pct:.0f}%", delta_color="off")
    summary_cols[2].metric("실내", f"{card_region.indoor_total:,}명", f"{indoor_pct:.0f}%", delta_color="off")

    if region_choice == ALL_REGIONS_LABEL:
        df = pd.DataFrame(
            [{"지역": r.region, "인원": r.total} for r in totals if not r.is_national_total]
        ).set_index("지역")
        st.bar_chart(df["인원"])
    elif place_choice == "전체":
        df = pd.DataFrame([{"장소": b.place, "인원": b.count} for b in breakdown]).set_index("장소")
        st.bar_chart(df["인원"])
    else:
        chosen = next(b for b in breakdown if b.place == place_choice)
        st.metric(f"{region_choice} · {place_choice}", f"{chosen.count:,}명")
        render_guide_cards(place_choice, guide_collection)
        # Week 5 추가: 장소 상세(대처법 카드)를 조회한 행동을 기록한다.
        send_event(
            collector_url=settings.log_collector_url,
            event_type="record_open",
            session_id=analytics_session_id,
            page=ANALYTICS_PAGE,
            properties={"region": region_choice, "place": place_choice},
        )

    # 4. AI에게 질문하기
    st.divider()
    st.subheader("AI에게 질문하기")

    if "heatwave_chat" not in st.session_state:
        st.session_state.heatwave_chat = []

    render_chat_history()

    question = st.chat_input("예: 서울 논밭에서 몇 명 발생했고 어떻게 대처해야 해?")
    if question:
        if not llm_ready:
            st.error(f"{llm_label} 설정이 필요합니다. 시스템 상태 패널을 확인하세요.")
        else:
            with st.spinner("근거를 검색하고 답변을 생성하는 중입니다..."):
                model = cached_embedding_model(
                    settings.embedding_model,
                    settings.embedding_backend,
                    settings.embedding_device,
                    str(settings.embedding_model_path),
                )
                text_regions, text_places = extract_keyword_filters(
                    question, [r.region for r in totals], canonical_places
                )
                effective_regions = (
                    [region_choice] if region_choice != ALL_REGIONS_LABEL else text_regions
                ) or [national_region]
                effective_places = (
                    [place_choice] if place_choice != "전체" else text_places
                )

                where_stats = build_stats_where(effective_regions, effective_places)
                where_guide = build_guide_where(effective_places)
                stats_hits = semantic_search(
                    collection=stats_collection,
                    embedding_model=model,
                    embedding_backend=settings.embedding_backend,
                    query=question,
                    where=where_stats,
                    top_k=max(n_results, len(effective_regions)),
                )
                guide_hits = semantic_search(
                    collection=guide_collection,
                    embedding_model=model,
                    embedding_backend=settings.embedding_backend,
                    query=question,
                    where=where_guide,
                    top_k=max(n_results, len(effective_places)),
                )
                try:
                    answer = synthesize_answer(
                        provider=settings.llm_provider,
                        question=question,
                        stats_hits=stats_hits,
                        guide_hits=guide_hits,
                        gemini_api_key=settings.gemini_api_key,
                        gemini_model=settings.gemini_model,
                        ollama_base_url=settings.ollama_base_url,
                        ollama_model=settings.ollama_model,
                    )
                    st.session_state.heatwave_chat.append(
                        {
                            "question": question,
                            "answer": answer,
                            "stats_hits": [hit.text for hit in stats_hits],
                            "guide_hits": [hit.text for hit in guide_hits],
                        }
                    )
                    # Week 5 추가: 질문 원문 대신 길이·근거 수·제공자만 전송한다.
                    send_event(
                        collector_url=settings.log_collector_url,
                        event_type="record_search",
                        session_id=analytics_session_id,
                        page=ANALYTICS_PAGE,
                        properties={
                            "query_length": len(question.strip()),
                            "stats_hit_count": len(stats_hits),
                            "guide_hit_count": len(guide_hits),
                            "llm_provider": settings.llm_provider,
                        },
                    )
                    st.rerun()
                except Exception as exc:
                    # Week 5 추가: 예외 메시지 대신 오류 종류만 기록한다.
                    send_event(
                        collector_url=settings.log_collector_url,
                        event_type="client_error",
                        session_id=analytics_session_id,
                        page=ANALYTICS_PAGE,
                        properties={"stage": "heatwave_answer", "error_type": type(exc).__name__},
                    )
                    st.error(f"답변 생성 중 오류가 발생했습니다: {exc}")

    # 5. 시스템 상태 (개발자용, 기본 접힘)
    render_system_status(
        db_ready=db_ready, stats_collection=stats_collection, guide_collection=guide_collection,
        llm_label=llm_label, llm_status_label=llm_status_label,
    )


if __name__ == "__main__":
    main()
