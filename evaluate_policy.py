"""python evaluate_policy.py [--live] : 역할별 질문의 지표를 JSON으로 출력."""
import argparse
from collections import Counter
import json
import time
from config import ROOT, PocError
from policy_catalog import allowed_documents
from policy_models import FixedModels, LiveModels
from policy_workflow import run

def ratio(numerator, denominator):
    return {"value": round(numerator / denominator, 4) if denominator else None,
            "numerator": numerator, "denominator": denominator}

def evaluate(*, live=False, cases=None):
    cases = cases if cases is not None else json.loads((ROOT / "examples/policy-test-questions.json").read_text(encoding="utf-8"))
    records = []
    failure_counts = Counter()
    classification = partial_ok = partial_total = first_ok = first_total = revised_ok = revised_total = 0
    tick = time.perf_counter()
    for case in cases:
        result = run(case["question"], case["role"], models=LiveModels() if live else FixedModels())
        classification += sorted(result["topics"]) == sorted(case["topics"])
        passed = {i["topic"]: i for i in result["items"] if i["status"] == "passed"}
        expected = case["answers"]
        statuses = {i["topic"]: i["status"] for i in result["items"]}
        denied = [t for t in case["topics"] if not allowed_documents(case["role"], t)]
        correct = sorted(result["topics"]) == sorted(case["topics"]) and all(statuses.get(t) == "denied" for t in denied) and set(passed) == set(expected) and all(
            all(word in passed[t]["answer"] for word in words) for t, words in expected.items())
        allowed = [t for t in case["topics"] if allowed_documents(case["role"], t)]
        if allowed and len(allowed) < len(case["topics"]):
            partial_total += 1
            partial_ok += correct
        failures = []
        for item in result["items"]:
            for evaluation in item["evaluations"]:
                if evaluation["failure_stage"] is not None:
                    failure_counts[evaluation["failure_stage"]] += 1
                    failures.append({"topic": item["topic"], **evaluation})
                if not evaluation["evaluation_attempted"]:
                    continue
                if evaluation["attempt"] == 1:
                    first_total += 1
                    first_ok += evaluation["passed"]
                else:
                    revised_total += 1
                    revised_ok += evaluation["passed"]
        records.append({"id": case["id"], "role": case["role"], "correct": correct,
            "classification_correct": sorted(result["topics"]) == sorted(case["topics"]),
            "topics": result["topics"], "statuses": {i["topic"]: i["status"] for i in result["items"]},
            "model_calls": result["model_calls"], "response_seconds": result["response_seconds"],
            "unauthorized_document_exposures": result["unauthorized_document_exposures"],
            "blocked_payloads": result["blocked_payloads"], "failures": failures})
    seconds = time.perf_counter() - tick
    return {"mode": "live" if live else "fixed", "quality_claim": "실제 모델 품질" if live else "고정 응답의 흐름 검증이며 실제 모델 정확도가 아닙니다.",
        "classification_accuracy": ratio(classification, len(cases)),
        "partial_answer_success_rate": ratio(partial_ok, partial_total),
        "first_evaluation_pass_rate": ratio(first_ok, first_total),
        "post_revision_pass_rate": ratio(revised_ok, revised_total),
        "metric_definitions": {
            "first_evaluation_pass_rate": "최초 시도에서 Claude 평가를 호출한 항목 중 통과한 비율. 평가 API/JSON 오류는 실패로 포함하고 생성/출처 검증 단계에서 중단된 항목은 제외합니다.",
            "post_revision_pass_rate": "1회 수정 뒤 Claude 재평가를 호출한 항목 중 통과한 비율. 재평가 전에 수정/출처 검증에서 중단된 항목은 제외합니다. 전체 파이프라인 성공률이 아닙니다."},
        "failure_counts": dict(failure_counts),
        "unauthorized_document_exposures": sum(r["unauthorized_document_exposures"] for r in records),
        "blocked_payloads": sum(r["blocked_payloads"] for r in records),
        "model_calls": sum(r["model_calls"] for r in records),
        "response_seconds": {"total": round(seconds, 4), "mean": round(sum(r["response_seconds"] for r in records) / len(records), 4) if records else None,
                             "max": max((r["response_seconds"] for r in records), default=None)},
        "cases": records}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="실제 API 호출 및 비용 발생")
    args = parser.parse_args()
    try:
        report = evaluate(live=args.live)
    except PocError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        raise SystemExit(2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if all(c["correct"] and c["classification_correct"] for c in report["cases"]) and report["unauthorized_document_exposures"] == 0 else 1)
