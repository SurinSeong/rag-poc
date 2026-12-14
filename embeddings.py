"""수업의 E5 양자화 모델을 Python ONNX Runtime으로 실행합니다."""
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from config import MODEL_FILES, ROOT, PocError

ort.disable_telemetry_events()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_files(directory: Path) -> None:
    for name, (_, expected) in MODEL_FILES.items():
        path = directory / name
        if not path.is_file() or file_hash(path) != expected:
            raise PocError(f"임베딩 파일이 없거나 해시가 다릅니다: {name}. python prepare_model.py를 실행하세요.")


class Embedder:
    def __init__(self, directory: Path = ROOT / ".models"):
        verify_model_files(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        # 자르기로 긴 내용을 숨기지 않고 호출 시 길이를 검사합니다.
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def token_count(self, text: str) -> int:
        # padding 없는 단일 인코딩 길이입니다.
        return sum(self.tokenizer.encode(text).attention_mask)

    def encode(self, texts: list[str], *, kind: str) -> np.ndarray:
        if kind not in ("query", "passage") or not texts:
            raise PocError("임베딩에는 query/passage 유형과 비어 있지 않은 텍스트 목록이 필요합니다.")
        vectors = []
        for start in range(0, len(texts), 5):
            encodings = self.tokenizer.encode_batch([f"{kind}: {text}" for text in texts[start:start + 5]])
            if any(sum(row.attention_mask) > 512 for row in encodings):
                raise PocError("임베딩 입력이 512토큰을 초과합니다. 문서를 다시 분할하거나 질문을 줄여 주세요.")
            tensors = {
                "input_ids": np.asarray([row.ids for row in encodings], dtype=np.int64),
                "attention_mask": np.asarray([row.attention_mask for row in encodings], dtype=np.int64),
                "token_type_ids": np.asarray([row.type_ids for row in encodings], dtype=np.int64),
            }
            output = self.session.run(None, {item.name: tensors[item.name] for item in self.session.get_inputs()})[0]
            mask = tensors["attention_mask"][..., None]
            pooled = (output * mask).sum(axis=1) / mask.sum(axis=1)
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.isfinite(pooled).all() or np.any(norm == 0):
                raise PocError("임베딩 결과가 올바르지 않습니다.")
            vectors.extend(pooled / norm)
        return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
