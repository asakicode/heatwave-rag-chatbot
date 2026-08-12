# Airflow 실행 캡처

- `01_grid_및_search_성공로그.png`: `heatwave_rag_pipeline` DAG의 6개 태스크
  (preprocess_stats/guide → embed_stats/guide → load_chromadb → search) 전체가
  success(초록)로 완료된 상태와, `search` 태스크 로그에 출력된 통계/대처법 컬렉션
  검색 결과(`=== [통계 컬렉션] ===`, `=== [대처법 컬렉션] ===`)를 함께 보여준다.
- `02_graph_전체구조.png`: Graph 뷰에서 통계 트랙과 대처법 트랙이 각각
  `preprocess → embed`로 병렬 진행되다가 `load_chromadb`에서 합류하고,
  마지막 `search`로 이어지는 태스크 의존성 구조를 보여준다.

## 참고: 실패 케이스

파이프라인 개발 중 `search` 태스크가 임베딩 파일 경로 인자 누락으로 한 번 실패한 적이
있다(`FileNotFoundError: ../data/heatwave_embeddings.json`). 이후 DAG의 `search`
태스크에 `--stats-embeddings`/`--guide-embeddings` 경로를 명시적으로 전달하도록
수정했고, `retries=1` 설정에 따른 자동 재시도로 같은 run이 성공 상태로 종료되었다.
(해당 실패 로그의 스크린샷은 이번 제출에는 포함하지 않았다.)
