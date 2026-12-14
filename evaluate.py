"""로컬 data/eval/questions.jsonl로 평가. 결과도 data/에만 저장합니다."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from config import ROOT, PocError
from ingest import read_manifest
from rag import generate, search


def evaluate(path: Path, *, live: bool = False) -> dict:
    if not path.is_file():
        raise PocError("평가 파일이 없습니다. README의 형식으로 data/eval/questions.jsonl을 작성하세요.")
    try:
        questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (ValueError, OSError):
        raise PocError("평가 파일은 UTF-8 JSONL이어야 합니다.") from None
    if not questions:
        raise PocError("평가 질문이 비어 있습니다.")
    results = []
    for item in questions:
        if not isinstance(item, dict) or not isinstance(item.get("question"), str):
            raise PocError("각 평가 항목에는 question 문자열이 필요합니다.")
        hits = search(item["question"], include_historical=item.get("include_historical", False))
        expected = item.get("expected_contains", [])
        if not isinstance(expected, list) or any(not isinstance(x, str) for x in expected):
            raise PocError("expected_contains는 원문 문자열의 목록이어야 합니다.")
        text = "\n".join(hit["text"] for hit in hits)
        row = {"id": item.get("id", str(len(results) + 1)), "question": item["question"],
            "hit": all(value in text for value in expected) if expected else None,
            "hits": [{"chunk_id": hit["chunk_id"], "section": hit["section"], "score": hit["score"]} for hit in hits]}
        if live:
            row["answer"] = generate(item["question"], hits)
            row["status_matches"] = row["answer"]["status"] == item.get("expected_status", "answer")
        results.append(row)
        print(f"{row['id']}: hit={row['hit']}" + (f" status={row['answer']['status']}" if live else ""), flush=True)
    measured = [row for row in results if row["hit"] is not None]
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "index_fingerprint": read_manifest()["fingerprint"],
        "questions": len(results), "retrieval_hit_rate": sum(row["hit"] for row in measured) / len(measured) if measured else None,
        "live": live, "results": results}
    if live:
        report["status_accuracy"] = sum(row["status_matches"] for row in results) / len(results)
    output = ROOT / "data/results"
    output.mkdir(parents=True, exist_ok=True)
    (output / ("evaluation-live.json" if live else "evaluation.json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key!='results'},ensure_ascii=False,indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "data/eval/questions.jsonl")
    parser.add_argument("--live", action="store_true", help="Claude API 호출 비용이 발생합니다.")
    args = parser.parse_args()
    try:
        evaluate(args.questions, live=args.live)
    except PocError as error:
        parser.exit(1,f"{error}\n")
