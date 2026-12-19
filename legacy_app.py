"""자기 자료를 넣어 실행하는 로컬 RAG 실습 화면."""
import json
import streamlit as st
from config import PocError, ROOT, settings
from ingest import read_manifest, sources
from rag import ask

st.set_page_config(page_title="내 문서 RAG 실습", page_icon="📚", layout="wide")
st.title("📚 내 문서 RAG 실습")
st.caption("내 자료에서 근거를 검색하고, 출처와 함께 답변합니다. 실제 서비스 작업은 실행하지 않습니다.")
try:
    config = settings()
    catalog = sources()
    manifest = read_manifest()
except PocError as error:
    st.warning(str(error))
    st.code("mkdir -p data\n# UTF-8 Markdown 또는 텍스트 자료를 data/에 복사\n.venv/bin/python prepare_model.py\n.venv/bin/python ingest.py", language="bash")
    st.stop()

with st.sidebar:
    st.header("실습 설정")
    mode = st.radio("실행 모드", ["검색만 · API 키 불필요", "검색 + Claude 답변"])
    source_id = st.selectbox("검색할 자료", [None] + [s["id"] for s in catalog],
        format_func=lambda key: "전체 자료" if key is None else next(s["title"] for s in catalog if s["id"] == key))
    include_historical = st.checkbox("구버전·과거 규칙도 검색", value=False)
    st.caption("E5-small · CPU / Qdrant 로컬")
    st.caption(f"Claude: {config.claude_model}")
    st.caption("API 키 설정됨" if config.api_key else "API 키 없음 · 검색만 실습 가능")
    st.caption("자료와 DB는 data/에 보관되며 Git 업로드 대상에서 제외됩니다.")
    if not mode.startswith("검색만"):
        st.caption("질문과 검색된 원문·문서 주의사항을 Claude API로 전달합니다.")

st.caption(f"자료 {manifest['sources']}개 · 청크 {manifest['chunks']}개 · 인덱싱 {manifest['created_at'][:10]}")
examples_path = ROOT / "data/demo-questions.json"
if examples_path.exists():
    try:
        examples = json.loads(examples_path.read_text(encoding="utf-8"))
        if isinstance(examples, list):
            with st.expander("내 실습 질문 예시"):
                for example in examples[:8]:
                    if isinstance(example, str):
                        st.write(example)
    except (ValueError, OSError):
        st.caption("질문 예시 파일을 읽지 못했습니다.")

with st.form("question_form"):
    question = st.text_area("문서에 질문하기", placeholder="자료의 적용 조건과 예외를 알려주세요.", max_chars=2000)
    submitted = st.form_submit_button("근거 찾기", type="primary")
if submitted:
    try:
        with st.spinner("자료를 검색하고 있습니다…"):
            st.session_state["result"] = ask(question, source_id=source_id,
                include_historical=include_historical, search_only=mode.startswith("검색만"))
            st.session_state["result_index"] = manifest["fingerprint"]
    except PocError as error:
        st.session_state.pop("result", None)
        st.error(str(error))
if st.session_state.get("result_index") != manifest["fingerprint"]:
    st.session_state.pop("result", None)
result = st.session_state.get("result")
if result:
    st.subheader("이번 질문")
    st.write(result["question"])
    st.caption(f"검색 {result['retrieval_seconds']}초 · 전체 {result['total_seconds']}초")
    if result["status"] == "search_only":
        st.info("검색 결과입니다. Claude 답변은 생성하지 않았습니다.")
    else:
        st.subheader("답변")
        if result["status"] == "needs_confirmation":
            st.warning("문서에서 추가 확인이 필요한 항목입니다.")
        elif result["status"] == "insufficient":
            st.info("답변 근거가 부족합니다.")
        st.write(result["summary"])
        for number, check in enumerate(result["checks"], 1):
            st.write(f"{number}. {check['item']}")
            st.write("제안 검사 방법: " + check["method"])
            st.write("기대 결과: " + check["expected"])
            st.caption("근거: " + ", ".join(check["evidence_ids"]))
        if result["citations"]:
            st.subheader("답변이 인용한 출처")
        for citation in result["citations"]:
            st.write(citation["source_path"] + " · " + citation["section"])
            st.caption(citation["chunk_id"] + " · " + citation["version"])
        st.caption(f"Claude 토큰 사용량: {result['usage']}")
    st.subheader("검색된 원문과 점수")
    shown_notes = set()
    for hit in result["hits"]:
        with st.expander(f"{hit['score']:.3f} · {hit['section']}"):
            st.text(hit["text"])
            st.caption(hit["source_path"] + " · " + hit["chunk_id"])
    for hit in result["hits"]:
        if hit["source_id"] not in shown_notes and hit.get("document_notes"):
            shown_notes.add(hit["source_id"])
            with st.expander("함께 전달된 문서 소개·주의사항 · " + hit["title"]):
                st.text(hit["document_notes"])
with st.expander("현재 자료 목록"):
    for source in catalog:
        st.write(source["path"] + " · " + source["title"])
        st.caption(source["version"])
