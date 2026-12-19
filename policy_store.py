"""Mock 전용 E5/Qdrant 인덱스. 기존 data/의 회사 문서는 읽지 않습니다."""
import hashlib
import json
import threading
import uuid
from qdrant_client import QdrantClient, models
from config import ROOT, PocError, CHUNK_TOKENS, MODEL_REVISION
from embeddings import get_embedder
from ingest import split_sections, section_units, text_windows
from policy_catalog import DOCUMENTS, allowed_documents, document_path

LOCK = threading.Lock()
DB = ROOT / "data/processed/access-demo-qdrant"

def chunks():
    rows = []
    for doc in DOCUMENTS:
        try:
            text = document_path(doc).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            # 역할에 따라 숨겨야 하는 파일명/경로를 오류 메시지에 포함하지 않습니다.
            raise PocError("Mock 정책 문서 구성을 읽을 수 없습니다. 등록된 파일과 UTF-8 인코딩을 확인해 주세요.") from None
        for i, (section, body) in enumerate(split_sections(text)):
            # 과거/서문은 현재 정책 검색에서 제외합니다.
            if "구버전" in section or " > " not in section or not body.strip():
                continue
            rows.append({"id": f"{doc.id}:{i}", "document_id": doc.id,
                         "topic": doc.topic, "roles": list(doc.roles),
                         "source": f"examples/{doc.file}", "section": section,
                         "text": body.strip()})
    return rows

def index_chunks(rows, embedder):
    """짧은 절은 유지하고, 긴 절은 표 헤더를 보존하여 모델 한도 안에서 나눕니다."""
    result = []
    for row in rows:
        parts = [row["text"]]
        if embedder.token_count("passage: " + row["text"]) > 512:
            parts = [part for unit in section_units(row["text"])
                     for part in text_windows(unit, embedder, CHUNK_TOKENS)]
        for number, text in enumerate(parts):
            result.append({**row, "id": row["id"] if len(parts) == 1 else f"{row['id']}:{number}", "text": text})
    return result

class PolicyStore:
    def retrieve(self, role, topic, question):
        allowed = allowed_documents(role, topic)
        if not allowed:
            return []
        embedder = get_embedder()
        rows = index_chunks(chunks(), embedder)
        if not rows:
            raise PocError("검색 가능한 Mock 정책 내용이 없습니다. 문서의 제목과 본문을 확인해 주세요.")
        signature = hashlib.sha256(json.dumps({"rows": rows, "model": MODEL_REVISION}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
        collection = "mock_acl_v2_" + signature
        with LOCK:
            DB.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(DB))
            try:
                exists = client.collection_exists(collection)
                if not exists or client.count(collection, exact=True).count != len(rows):
                    vectors = embedder.encode([r["text"] for r in rows], kind="passage")
                    if exists:
                        client.delete_collection(collection)
                    client.create_collection(collection, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
                    client.upsert(collection, points=[models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, collection + r["id"])),
                        vector=v.tolist(), payload=r) for r, v in zip(rows, vectors)], wait=True)
                    if client.count(collection, exact=True).count != len(rows):
                        raise PocError("Mock 정책 인덱스 저장이 완료되지 않았습니다. 다시 질문하면 인덱스를 재구축합니다.")
                vector = embedder.encode([question], kind="query")[0].tolist()
                hits = client.query_points(collection, query=vector, limit=3,
                    query_filter=models.Filter(must=[
                        models.FieldCondition(key="document_id", match=models.MatchAny(any=[d.id for d in allowed])),
                        models.FieldCondition(key="topic", match=models.MatchValue(value=topic)),
                        models.FieldCondition(key="roles", match=models.MatchValue(value=role)),
                    ])).points
                result = [dict(h.payload) for h in hits]
                permitted = {d.id for d in allowed}
                if any(r["document_id"] not in permitted or role not in r["roles"] or r["topic"] != topic for r in result):
                    raise PocError("검색 결과 권한 검증에 실패했습니다.")
                # 모델에는 서버 ACL/내부 메타데이터를 보낼 필요가 없습니다.
                return [{k: r[k] for k in ("id", "source", "section", "text")} for r in result]
            finally:
                client.close()
