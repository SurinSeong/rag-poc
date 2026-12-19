"""역할 권한 → 3회 분류 투표 → 답변/평가 → 실패 항목 1회 수정."""
from copy import deepcopy
import time
from config import PocError
from policy_catalog import ROLES, TOPICS, allowed_documents
from policy_models import FixedModels, SCHEMAS
from policy_store import PolicyStore, chunks
from embeddings import get_embedder

def forbidden_matches(payload, role, rows):
    """문서 본문/출처가 실제 모델 요청에 들어가는지 검사합니다. 질문 원문은 제외합니다."""
    import json
    from policy_catalog import DOCUMENTS
    outbound = json.dumps({k: v for k, v in payload.items() if k != "question"}, ensure_ascii=False)
    forbidden = [d for d in DOCUMENTS if role not in d.roles]
    found = set()
    for doc in forbidden:
        if ("examples/" + doc.file) in outbound or doc.file in outbound:
            found.add(doc.id)
        for row in rows:
            if row["document_id"] == doc.id and (row["id"] + '"' in outbound or json.dumps(row["text"], ensure_ascii=False)[1:-1] in outbound):
                found.add(doc.id)
    return sorted(found)

def validate(stage, value):
    schema = SCHEMAS[stage]
    if not isinstance(value, dict) or set(value) != set(schema["properties"]):
        raise ValueError("JSON 필드가 스키마와 다릅니다.")
    for name, spec in schema["properties"].items():
        field = value[name]
        if spec["type"] == "boolean" and type(field) is not bool:
            raise ValueError("JSON 판정은 boolean이어야 합니다.")
        if spec["type"] == "string" and not isinstance(field, str):
            raise ValueError("JSON 문자열이 필요합니다.")
        if spec["type"] == "array" and (not isinstance(field, list) or any(not isinstance(x, str) for x in field) or len(field) != len(set(field))):
            raise ValueError("중복 없는 문자열 배열이 필요합니다.")
    return value

def consensus(votes):
    """순서와 무관한 동일한 전체 조합에 최소 두 표가 필요합니다."""
    counts = {}
    for vote in votes:
        try:
            topics = validate("classify", vote)["topics"]
            if not topics or any(t not in TOPICS for t in topics):
                continue
            key = tuple(sorted(topics))
            counts[key] = counts.get(key, 0) + 1
        except (ValueError, TypeError):
            continue
    return list(next((key for key, n in counts.items() if n >= 2), ()))

def validate_draft(draft, topic, evidence):
    validate("draft", draft)
    allowed_ids = {e["id"] for e in evidence}
    if draft["topic"] != topic or not draft["answer"].strip() or not draft["source_ids"] or not set(draft["source_ids"]) <= allowed_ids:
        raise ValueError("답변/주제/출처 ID가 허용된 근거와 맞지 않습니다.")

def validate_evaluation(evaluation, topic):
    validate("evaluate", evaluation)
    if evaluation["topic"] != topic or evaluation["passed"] != all(evaluation[k] for k in ("answer_relevant", "grounded", "sources_correct")):
        raise ValueError("평가의 통과 여부가 개별 판정과 맞지 않습니다.")

def run(question, role, *, models=None, store=None):
    started = time.perf_counter()
    if role not in ROLES:
        raise PocError("허용되지 않은 역할입니다.")
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        raise PocError("질문은 1~2000자로 입력하세요.")
    # 전체 문서 구성을 먼저 검증합니다. 검증에 실패하면 모델로 아무것도 보내지 않습니다.
    document_rows = chunks()
    if get_embedder().token_count("query: " + question) > 512:
        raise PocError("질문이 임베딩 모델의 512토큰 한도를 초과합니다. 질문을 짧게 나누어 입력해 주세요.")
    models = models or FixedModels()
    store = store or PolicyStore()
    result = {"role": role, "question": question, "votes": [], "topics": [], "items": [],
              "message": "", "calls": [], "blocked_payloads": 0}

    def call(stage, payload):
        # 모델 경계에서는 ACL 통과 후 만들어진 근거만 허용합니다.
        evidence = payload.get("evidence", [])
        unauthorized = forbidden_matches(payload, role, document_rows)
        if unauthorized:
            result["blocked_payloads"] += 1
            raise ValueError("권한 없는 문서 본문/출처 전송을 차단했습니다.")
        permitted = {d.id: d for d in allowed_documents(role, payload["topic"])} if "topic" in payload else {}
        for item in evidence:
            doc = permitted.get(item["id"].split(":", 1)[0])
            if doc is None or item["source"] != "examples/" + doc.file:
                raise ValueError("권한 없는 근거 전송을 서버에서 차단했습니다.")
        entry = {"stage": stage, "provider": "claude" if stage == "evaluate" else "openai",
                 "topic": payload.get("topic"), "source_ids": [e["id"] for e in evidence],
                 "unauthorized_document_ids": unauthorized}
        tick = time.perf_counter()
        result["calls"].append(entry)
        try:
            value = models.call(stage, deepcopy(payload))
            validate(stage, value)
            entry["status"] = "ok"
            return value
        except Exception:
            # SDK 예외 원문에는 요청/응답/환경 정보가 있을 수 있으므로 UI에 노출하지 않습니다.
            entry["status"] = "error"
            raise ValueError("모델 응답을 사용할 수 없습니다.") from None
        finally:
            entry["seconds"] = round(time.perf_counter() - tick, 4)

    for _ in range(3):
        try:
            result["votes"].append(call("classify", {"question": question, "topics": TOPICS}))
        except ValueError:
            result["votes"].append({"error": "분류 불가"})
    topics = consensus(result["votes"])
    result["topics"] = topics
    if not topics:
        result["message"] = "같은 주제 조합이 두 표를 얻지 못했습니다. 질문을 다시 적어 주세요."

    for topic in topics:
        item = {"topic": topic, "status": "denied", "answer": "", "sources": [],
                "draft": None, "revision": None, "evaluations": []}
        result["items"].append(item)
        if not allowed_documents(role, topic):
            item["message"] = "이 항목을 열람할 권한이 없습니다."
            continue
        try:
            evidence = store.retrieve(role, topic, question)
        except Exception:
            evidence = []
        if not evidence:
            item.update(status="held", message="답변 근거를 가져올 수 없어 보류했습니다.")
            continue
        payload = {"question": question, "topic": topic, "evidence": evidence}
        feedback = ""
        for attempt in range(2):
            stage = "draft" if attempt == 0 else "revise"
            failure_stage = stage
            evaluation_call_start = None
            try:
                request = payload if attempt == 0 else {**payload, "draft": item["draft"], "feedback": feedback}
                draft = call(stage, request)
                # 인용 ID가 잘못되면 Claude에 전달하지 않고 서버 판정 실패로 처리합니다.
                failure_stage = "source_validation"
                validate_draft(draft, topic, evidence)
                item["draft" if attempt == 0 else "revision"] = deepcopy(draft)
                failure_stage = "evaluate"
                evaluation_call_start = len(result["calls"])
                evaluation = call("evaluate", {**payload, "draft": draft})
                failure_stage = "evaluation_validation"
                validate_evaluation(evaluation, topic)
                item["evaluations"].append({"attempt": attempt + 1, **evaluation,
                    "evaluation_attempted": True, "failure_stage": None if evaluation["passed"] else "evaluate"})
                if evaluation["passed"]:
                    item.update(status="passed", answer=draft["answer"],
                                sources=[e for e in evidence if e["id"] in draft["source_ids"]])
                    break
                feedback = evaluation["feedback"] or "근거와 질문, 출처를 다시 확인하세요."
            except ValueError:
                feedback = "생성 또는 평가 JSON/출처를 검증할 수 없습니다. 허용된 근거만 사용하세요."
                evaluation_attempted = evaluation_call_start is not None and len(result["calls"]) > evaluation_call_start
                if failure_stage == "evaluate" and not evaluation_attempted:
                    failure_stage = "evaluation_input_validation"
                item["evaluations"].append({"attempt": attempt + 1, "passed": False,
                    "evaluation_attempted": evaluation_attempted, "failure_stage": failure_stage,
                    "error": "평가 불가" if evaluation_attempted else "답변 생성/출처 검증 불가", "feedback": feedback})
            if attempt == 1:
                item.update(status="held", message="수정 후에도 평가를 통과하지 못해 보류했습니다.")
        # 보류된 초안은 최종 답변으로 노출하지 않습니다. 디버그 화면에는 평가만 제공합니다.
        if item["status"] != "passed":
            item["draft"] = None
            item["revision"] = None
    if topics and all(i["status"] == "denied" for i in result["items"]):
        result["message"] = "답변할 수 있는 항목이 없어 답변 생성과 평가를 건너뛰었습니다."
    result["model_calls"] = len(result["calls"])
    result["unauthorized_document_exposures"] = sum(len(c["unauthorized_document_ids"]) for c in result["calls"])
    result["response_seconds"] = round(time.perf_counter() - started, 4)
    return result
