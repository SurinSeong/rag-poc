"""역할별 Mock 정책 RAG 데모 화면."""
import streamlit as st
from config import PocError
from policy_catalog import ROLES, TOPICS
from policy_models import FixedModels, LiveModels
from policy_workflow import run

st.set_page_config(page_title="역할별 정책 RAG", page_icon="📚", layout="wide")
st.title("📚 역할별 정책 RAG")
st.caption("공개 가능한 가상 정책 · E5-small / Qdrant · OpenAI 답변 / Claude 평가")
with st.sidebar:
    role = st.selectbox("역할", list(ROLES), format_func=ROLES.get)
    mode = st.radio("실행 모드", ["고정 응답 · API 키 불필요", "실제 OpenAI + Claude API"])
    st.info("역할 선택은 실습용입니다. 실제 서비스에서는 로그인 세션에서 역할을 결정해야 합니다.")
    st.caption("고정 응답은 품질 평가가 아닌 흐름 시연입니다. 인사 항목은 첫 평가 실패 → 1회 수정 후 통과를 재현합니다.")
    if mode.startswith("실제"):
        st.caption("질문과 권한이 허용된 검색 근거·초안만 외부 API로 전송합니다.")
context = (role, mode)
if st.session_state.get("result_context") != context:
    st.session_state.pop("result", None)
with st.expander("테스트 질문과 권한"):
    st.write("일반 직원·인사팀: 서비스 운영(A), 모든 역할: 공개 이용(C), 인사팀만: 인사 운영(B)")
    st.code("프로젝트 복구 기간과 급여 오류 접수 마감을 알려줘.\n게스트 체험 시간과 프로젝트 복구 기간을 알려줘.\n연차 정정 처리 기한을 알려줘.", language=None)
with st.form("question_form"):
    question = st.text_area("질문", placeholder="프로젝트 복구 기간과 급여 오류 접수 마감을 알려줘.", max_chars=2000)
    submitted = st.form_submit_button("질문 실행", type="primary")
if submitted:
    try:
        with st.spinner("3회 분류 → 권한 확인 → 답변 → 평가…"):
            models = FixedModels() if mode.startswith("고정") else LiveModels()
            st.session_state["result"] = run(question, role, models=models)
            st.session_state["result_context"] = context
    except PocError as error:
        st.session_state.pop("result", None)
        st.error(str(error))
result = st.session_state.get("result")
if result:
    st.subheader("최종 답변")
    st.caption(f"{ROLES[result['role']]} · 모델 호출 {result['model_calls']}회 · {result['response_seconds']:.3f}초")
    if result["message"]:
        st.info(result["message"])
    for item in result["items"]:
        st.markdown(f"**{item['topic']} · {TOPICS[item['topic']]}**")
        if item["status"] == "passed":
            st.success("평가 통과" + (" · 1회 수정 후" if len(item["evaluations"]) == 2 else " · 첫 평가"))
            st.markdown(item["answer"], unsafe_allow_html=False)
            for source in item["sources"]:
                st.caption(f"출처 {source['id']} · {source['source']} · {source['section']}")
        else:
            st.warning(item["message"])
    left, right = st.columns(2)
    with left:
        st.subheader("분류 투표 JSON")
        st.json({"votes": result["votes"], "selected_topics": result["topics"]})
    with right:
        st.subheader("평가 JSON")
        st.json([{"topic": i["topic"], "status": i["status"], "evaluations": i["evaluations"]} for i in result["items"]])
    with st.expander("모델 호출 기록 · 본문 미포함"):
        st.json(result["calls"])
    st.caption(f"권한 없는 문서 노출: {result['unauthorized_document_exposures']}건")
