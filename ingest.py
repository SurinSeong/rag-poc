"""data/ 안의 Markdown·텍스트 → E5 → Qdrant 로컬 인덱스."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid

from qdrant_client import QdrantClient, models

from config import CHUNK_TOKENS, MODEL_REPO, MODEL_REVISION, OVERLAP_TOKENS, ROOT, PocError
from embeddings import Embedder, get_embedder

DATA_DIR = ROOT / "data"
PROCESSED = DATA_DIR / "processed"
DB_PATH = PROCESSED / "qdrant"
MANIFEST_PATH = PROCESSED / "manifest.json"
PARSER_VERSION = 4
EXCLUDED_DIRS = {"processed", "raw", "eval", "results"}


def sources(directory: Path = DATA_DIR) -> list[dict]:
    """별도 sources.json 없이 UTF-8 .md/.txt 파일을 자동 발견합니다."""
    rows = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if (not path.is_file() or path.is_symlink() or path.suffix.lower() not in {".md", ".txt"}
                or any(part.startswith(".") or part in EXCLUDED_DIRS for part in relative.parts)):
            continue
        if not path.resolve().is_relative_to(directory.resolve()):
            continue
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            continue
        heading = re.search(r"(?m)^#\s+(.+)$", text)
        date = re.search(r"(?:기준일|시행일|버전|Version)\s*[:：]\s*([^\n]+)", text)
        rows.append({"id": hashlib.sha256(relative.as_posix().encode()).hexdigest()[:16],
                     "title": heading.group(1).strip() if heading else path.stem,
                     "version": date.group(1).strip()[:80] if date else "문서 내 버전 미기재",
                     "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                     "kind": "document", "url": "", "license_url": ""})
    if not rows:
        raise PocError("data/에 UTF-8 .md 또는 .txt 자료를 넣어 주세요. raw/processed/eval/results는 수집하지 않습니다.")
    return rows


def fingerprint(catalog: list[dict] | None = None) -> str:
    catalog = sources() if catalog is None else catalog
    digest = hashlib.sha256(json.dumps({"sources": catalog, "model": MODEL_REPO, "revision": MODEL_REVISION,
        "chunk_tokens": CHUNK_TOKENS, "overlap_tokens": OVERLAP_TOKENS,
        "parser_version": PARSER_VERSION}, ensure_ascii=False, sort_keys=True).encode())
    for source in catalog:
        path = ROOT / source["path"]
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def open_db(path: Path = DB_PATH):
    try:
        client = QdrantClient(path=str(path))
    except (RuntimeError, OSError):
        raise PocError("Qdrant를 열 수 없습니다. 다른 프로세스의 인덱싱·검색 종료 후 다시 시도하세요.") from None
    try:
        yield client
    finally:
        client.close()


def read_manifest(*, check_sources: bool = True) -> dict:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if (manifest["model_revision"] != MODEL_REVISION or manifest["dimension"] != 384
                or manifest.get("parser_version") != PARSER_VERSION
                or not isinstance(manifest["collection"], str) or manifest["chunks"] < 1
                or not isinstance(manifest["fingerprint"], str)):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise PocError("현재 자료용 인덱스가 없습니다. python ingest.py를 실행하세요.") from None
    if check_sources and manifest["fingerprint"] != fingerprint():
        raise PocError("자료 또는 분할 설정이 바뀌었습니다. python ingest.py로 갱신하세요.")
    return manifest


def split_sections(text: str, kind: str = "document") -> list[tuple[str, str]]:
    """상위 제목을 유지합니다. 코드 블록 안의 #은 제목으로 해석하지 않습니다."""
    sections, headings, lines = [], [], []
    fence = None
    def flush():
        content = "\n".join(lines).strip()
        if content:
            sections.append((" > ".join(title for _, title in headings) or "문서 개요", content))
        lines.clear()
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker.group(1)[0]
            elif marker.group(1)[0] == fence:
                fence = None
            lines.append(line)
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if fence is None else None
        if heading:
            flush()
            level, title = len(heading.group(1)), heading.group(2)
            headings = [(n, value) for n, value in headings if n < level]
            headings.append((level, title))
        else:
            lines.append(line)
    flush()
    return sections


def text_windows(text: str, embedder: Embedder, budget: int) -> list[str]:
    if budget <= OVERLAP_TOKENS:
        raise PocError("청크 제목이 너무 깁니다. 문서 제목을 짧게 해 주세요.")
    encoding = embedder.tokenizer.encode(text, add_special_tokens=False)
    offsets = [offset for offset in encoding.offsets if offset[1] > offset[0]]
    result = []
    for start in range(0, len(offsets), budget - OVERLAP_TOKENS):
        end = min(start + budget, len(offsets))
        result.append(text[offsets[start][0]:offsets[end - 1][1]].strip())
        if end == len(offsets):
            break
    return result


def section_units(content: str) -> list[str]:
    """표는 열 이름과 구분선을 각 행에 반복하여 규칙·근거가 분리되지 않게 합니다."""
    lines = content.splitlines()
    units, prose = [], []
    def flush():
        if any(line.strip() for line in prose):
            units.append("\n".join(prose).strip())
        prose.clear()
    index = 0
    while index < len(lines):
        if (index + 1 < len(lines) and lines[index].strip().startswith("|")
                and re.match(r"^\s*\|[\s:|\-]+\|\s*$", lines[index + 1])):
            flush()
            header = lines[index] + "\n" + lines[index + 1]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                units.append(header + "\n" + lines[index])
                index += 1
        else:
            prose.append(lines[index])
            index += 1
    flush()
    return units


def make_chunks(catalog: list[dict], embedder: Embedder) -> list[dict]:
    chunks = []
    for source in catalog:
        sections = split_sections((ROOT / source["path"]).read_text(encoding="utf-8-sig"))
        # 문서 소개와 불일치·미확인 절은 문서 공통 맥락으로 함께 보존합니다.
        notes = "\n\n".join(f"{heading}\n{body}" for heading, body in sections
            if re.search(r"확인 필요|불일치|확인 범위", heading) or len(heading.split(" > ")) == 1)[:14000]
        for section, content in sections:
            status = "historical" if re.search(r"구버전|과거|폐기|참고만", section) else "needs_review" if re.search(r"불일치|확인 필요|미확정", section) else "as_documented"
            header = f"{source['version']} | {section} | {status}"
            budget = CHUNK_TOKENS - embedder.token_count(f"passage: {header}\n") - 8
            for unit_index, unit in enumerate(section_units(content)):
                for number, window in enumerate(text_windows(unit, embedder, budget)):
                    body = f"{header}\n{window}"
                    if embedder.token_count(f"passage: {body}") > CHUNK_TOKENS:
                        raise PocError("청크 길이 초과: 문서 제목 또는 표 행을 짧게 나누어 주세요.")
                    key = hashlib.sha256(f"{section}:{unit_index}:{number}:{window}".encode()).hexdigest()[:12]
                    chunks.append({**source, "chunk_id": f"{source['id']}:{key}", "source_id": source["id"],
                        "source_path": source["path"], "section": section, "status": status,
                        "text": body, "embedding_text": window, "document_notes": notes})
    if not chunks:
        raise PocError("생성된 청크가 없습니다.")
    return chunks


def ingest(*, force: bool = False) -> dict:
    catalog = sources()
    signature = fingerprint(catalog)
    if not force and MANIFEST_PATH.exists():
        try:
            old = read_manifest(check_sources=False)
        except PocError:
            old = None
        if old and old["fingerprint"] == signature:
            with open_db() as client:
                if client.collection_exists(old["collection"]) and client.count(old["collection"], exact=True).count == old["chunks"]:
                    return {**old, "reused": True}
    embedder = get_embedder()
    chunks = make_chunks(catalog, embedder)
    print(f"자료 {len(catalog)}개 · 청크 {len(chunks)}개 임베딩 중…", flush=True)
    # 긴 공통 제목이 짧은 표 행의 의미를 압도하지 않도록 본문으로 임베딩합니다.
    # 전체 제목 경로와 버전은 payload에 보존해 답변·출처 표시에서 사용합니다.
    vectors = embedder.encode([chunk["embedding_text"] for chunk in chunks], kind="passage")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    collection = f"documents_{signature[:12]}_{uuid.uuid4().hex[:8]}"
    with open_db() as client:
        client.create_collection(collection, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
        for start in range(0, len(chunks), 64):
            points = [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
                vector=vector.tolist(), payload=chunk) for chunk, vector in zip(chunks[start:start + 64], vectors[start:start + 64])]
            client.upsert(collection, points=points, wait=True)
        if client.count(collection, exact=True).count != len(chunks):
            raise PocError("Qdrant 저장 건수가 일치하지 않습니다.")
    manifest = {"fingerprint": signature, "collection": collection, "chunks": len(chunks),
        "sources": len(catalog), "model": MODEL_REPO, "model_revision": MODEL_REVISION,
        "dimension": 384, "chunk_tokens": CHUNK_TOKENS, "overlap_tokens": OVERLAP_TOKENS,
        "parser_version": PARSER_VERSION, "created_at": datetime.now(timezone.utc).isoformat(), "vector_db": "Qdrant local"}
    (PROCESSED / "chunks.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    temporary = MANIFEST_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(MANIFEST_PATH)
    return {**manifest, "reused": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="변경이 없어도 새 컬렉션 생성")
    args = parser.parse_args()
    try:
        print(json.dumps(ingest(force=args.force), ensure_ascii=False, indent=2))
    except (PocError, OSError, ValueError) as error:
        parser.exit(1, f"인덱싱 실패: {error}\n")
