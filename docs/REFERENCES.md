# 수업 코드 참고

`ai15-student-demos/demos`의 챗봇·RAG·Qdrant 예제 흐름을 참고했습니다.

| 실습 | 반영한 내용 |
|---|---|
| week-01-wednesday-chatbot | Claude 공식 SDK, 환경설정과 오류 처리 |
| week-01-thursday-langgraph | 구조화 응답 검증과 실패 분리 (LangGraph 자체는 사용하지 않음) |
| week-01-saturday-chatbot | Streamlit 상태 관리 |
| week-02-monday-rag | 질문 임베딩 → 관련 청크 검색 → 근거를 붙인 LLM 답변 |
| week-02-tuesday-pdf-rag | 동일 E5 양자화 모델과 revision, query/passage 접두사, 마스크 풀링 |
| week-02-wednesday-qdrant | 구조를 고려한 청크와 Qdrant 로컬 실행 |
| week-02-thursday-pgvector | 답변 보류·출처 확인 방식. 이 PoC는 Qdrant 선택 |

수업의 Node.js ONNX 실행 대신 Python `onnxruntime`을 사용합니다. 모델과 토크나이저 파일은 SHA256으로 확인합니다. SHA256은 파일 동일성 검증이며 실행기 간 벡터의 완전한 수치 동일성을 보장하지 않습니다. 마스크 평균 풀링, 정규화, 실제 벡터 차원·검색 동작을 검증합니다.

본 저장소의 로더는 특정 회사 정책에 종속되지 않습니다. clone한 사용자가 자기 Markdown·텍스트를 넣어 실행할 수 있도록 자료 경로와 평가 결과를 `data/` 아래로 모았습니다.

- https://platform.claude.com/docs/en/api/messages
- https://github.com/qdrant/qdrant-client
- https://huggingface.co/Xenova/multilingual-e5-small
