"""python evaluate_policy.py [--live] : 역할별 질문의 지표를 JSON으로 출력."""
import argparse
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
    cases = cases if cases is not None else json.loads((ROOT / "examples/policy-test-questions.json").read_text())
    records = []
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
        for item in result["items"]:
            evaluations = item["evaluations"]
            if evaluations:
                first_total += 1
                first_ok += evaluations[0]["passed"]
                if not evaluations[0]["passed"]:
                    revised_total += 1
                    revised_ok += len(evaluations) == 2 and evaluations[1]["passed"]
        records.append({"id": case["id"], "role": case["role"], "correct": correct,
            "classification_correct": sorted(result["topics"]) == sorted(case["topics"]),
            "topics": result["topics"], "statuses": {i["topic"]: i["status"] for i in result["items"]},
            "model_calls": result["model_calls"], "response_seconds": result["response_seconds"],
            "unauthorized_document_exposures": result["unauthorized_document_exposures"],
            "blocked_payloads": result["blocked_payloads"]})
    seconds = time.perf_counter() - tick
    return {"mode": "live" if live else "fixed", "quality_claim": "실제 모델 품질" if live else "고정 응답의 흐름 검증이며 실제 모델 정확도가 아닙니다.",
        "classification_accuracy": ratio(classification, len(cases)),
        "partial_answer_success_rate": ratio(partial_ok, partial_total),
        "first_evaluation_pass_rate": ratio(first_ok, first_total),
        "post_revision_pass_rate": ratio(revised_ok, revised_total),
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
