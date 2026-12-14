"""외부 API 호출 없이 검증하는 근거·실패 처리와 실제 Qdrant/화면 통합 테스트."""
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models
from streamlit.testing.v1 import AppTest

from config import ROOT, PocError, Settings
from embeddings import get_embedder
from ingest import fingerprint, make_chunks, open_db, read_manifest, sources, split_sections, section_units
from rag import generate, search, validate_answer


@pytest.fixture
def hit():
    return {"chunk_id": "test:1", "kind": "document", "title": "Service policy", "version": "v1", "section": "Errors", "source_id": "test",
            "status": "informative", "text": "Identify input errors in text.", "score": 0.85,
            "url": "", "source_path": "data/example.md"}


def answer(key="test:1"):
    return {"status": "answer", "summary": "입력 오류를 텍스트로 안내합니다.", "evidence_ids": [key],
            "checks": [{"item": "오류 안내", "method": "빈 폼을 제출합니다.", "expected": "오류 설명이 표시됩니다.", "evidence_ids": [key]}]}


def test_unknown_citation_is_rejected(hit):
    with pytest.raises(PocError, match="없는 근거"):
        validate_answer(answer("invented:9"), [hit])


def test_each_check_requires_evidence(hit):
    data = answer()
    data["checks"][0]["evidence_ids"] = []
    with pytest.raises(PocError, match="근거가 없는"):
        validate_answer(data, [hit])


def test_insufficient_response_hides_unsupported_summary(hit):
    result = validate_answer({"status": "insufficient", "summary": "확인하지 않은 주장", "evidence_ids": [], "checks": []}, [hit])
    assert "확인하지 않은 주장" not in result["summary"]
    assert result["citations"] == []


def test_missing_key_is_not_a_successful_answer(hit):
    with pytest.raises(PocError, match="API 키"):
        generate("필수 입력란의 오류 안내", [hit], config=Settings())


def test_empty_evidence_skips_api():
    result = generate("내일 날씨", [], config=Settings())
    assert result["status"] == "insufficient" and result["api_called"] is False


def test_sdk_contract_and_citation_mapping(hit):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(stop_reason="tool_use", usage=SimpleNamespace(input_tokens=99, output_tokens=50),
                               content=[SimpleNamespace(type="tool_use", name="qa_answer", input=answer())])

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    result = generate("오류 안내를 점검하려면?", [hit], config=Settings(), client=client)
    assert len(calls) == 1 and calls[0]["tools"][0]["name"] == "qa_answer"
    assert result["citations"][0]["source_path"] == hit["source_path"]
    assert result["usage"] == {"input_tokens": 99, "output_tokens": 50}


def test_truncated_reply_is_rejected(hit):
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(stop_reason="max_tokens")))
    with pytest.raises(PocError, match="길이 제한"):
        generate("오류 안내", [hit], config=Settings(), client=client)


def test_local_qdrant_persists_and_filters(tmp_path):
    path = tmp_path / "qdrant"
    with open_db(path) as db:
        db.create_collection("test", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        db.upsert("test", points=[models.PointStruct(id=1, vector=[1.0, 0.0], payload={"kind": "standard"}),
                                  models.PointStruct(id=2, vector=[0.9, 0.1], payload={"kind": "product"})])
    # 프로세스 수명 밖에도 유지되는 저장과 payload 필터를 실제 DB로 확인합니다.
    with open_db(path) as db:
        result = db.query_points("test", query=[1.0, 0.0], query_filter=models.Filter(
            must=[models.FieldCondition(key="kind", match=models.MatchValue(value="product"))])).points
    assert [row.id for row in result] == [2]


def test_markdown_hierarchy_and_table_headers():
    text = "# Sample\n\nIntro\n## Limits\n\n| Item | Rule |\n|---|---|\n| A | 10 |\n| B | 20 |\n### Old version\n\nPrevious rule"
    sections = split_sections(text)
    assert sections[-1][0] == "Sample > Limits > Old version"
    units = section_units(sections[1][1])
    assert len(units) == 2 and all("| Item | Rule |" in unit for unit in units)


def test_source_discovery_without_private_data(tmp_path):
    (tmp_path / "mine.md").write_text("# Example\n\nUser data", encoding="utf-8")
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed/generated.md").write_text("# Do not ingest", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/legacy.md").write_text("# Old corpus", encoding="utf-8")
    (tmp_path / "settings.json").write_text("{}", encoding="utf-8")
    assert [row["title"] for row in sources(tmp_path)] == ["Example"]


def test_empty_directory_has_instructions(tmp_path):
    with pytest.raises(PocError, match="data/"):
        sources(tmp_path)


@pytest.mark.skipif(not (ROOT / ".models/model_quantized.onnx").exists(), reason="local E5 model not prepared")
def test_real_e5_with_synthetic_document(tmp_path):
    (tmp_path / "policy.md").write_text("# Example\n\nVersion: v1\n## Current\n\n| Item | Rule |\n|---|---|\n| A | 10 per hour |\n## 구버전\n\n20 per hour", encoding="utf-8")
    embedder = get_embedder()
    chunks = make_chunks(sources(tmp_path), embedder)
    assert len(chunks) == len({row["chunk_id"] for row in chunks})
    assert any(row["status"] == "historical" for row in chunks)
    assert all(embedder.token_count("passage: " + row["text"]) <= 320 for row in chunks)
    vectors = embedder.encode(["A service policy"], kind="passage")
    assert vectors.shape == (1,384) and np.linalg.norm(vectors[0]) == pytest.approx(1.0,abs=1e-5)
    with pytest.raises(PocError, match="512토큰"):
        embedder.encode(["word " * 1000], kind="query")


def test_streamlit_without_required_data_dependency():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception


@pytest.mark.skipif(not (ROOT / "data/processed/manifest.json").exists(), reason="local index not prepared")
def test_local_index_searches_multiple_chunks():
    assert read_manifest()["fingerprint"] == fingerprint()
    hits = search("문서에서 설명하는 적용 조건과 예외를 알려주세요.")
    assert hits and all(hit["status"] != "historical" for hit in hits)
    assert len(hits) > 1
