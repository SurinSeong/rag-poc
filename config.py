"""실행 위치와 관계없이 이 프로젝트의 설정만 읽습니다."""
from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
MODEL_REPO = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_FILES = {
    "tokenizer.json": ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    "model_quantized.onnx": ("onnx/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
}
CHUNK_TOKENS = 320
OVERLAP_TOKENS = 40
TOP_K = 5


class PocError(Exception):
    """사용자가 조치할 수 있는 오류. 비밀 값은 메시지에 포함하지 않습니다."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default="", repr=False)
    claude_model: str = "claude-haiku-4-5"
    min_similarity: float = 0.0


def settings() -> Settings:
    values = {**dotenv_values(ROOT / ".env"), **os.environ}
    try:
        threshold = float(values.get("MIN_SIMILARITY", "0"))
        if not -1 <= threshold <= 1:
            raise ValueError
    except (ValueError, TypeError):
        raise PocError("MIN_SIMILARITY는 -1~1 사이의 숫자여야 합니다.") from None
    return Settings(
        api_key=(values.get("ANTHROPIC_API_KEY") or "").strip(),
        claude_model=(values.get("CLAUDE_MODEL") or "claude-haiku-4-5").strip(),
        min_similarity=threshold,
    )
