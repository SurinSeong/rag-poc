"""고정 revision 모델 다운로드 또는 기존 수업 캐시 복사. SHA256 검증 후 사용."""
import argparse
from pathlib import Path
import shutil
from urllib.request import urlopen

from config import MODEL_FILES, MODEL_REPO, MODEL_REVISION, ROOT, PocError
from embeddings import file_hash


def prepare(from_dir: Path | None = None) -> None:
    target = ROOT / ".models"
    target.mkdir(exist_ok=True)
    aliases = {"tokenizer.json": "e5.json", "model_quantized.onnx": "e5.onnx"}
    for name, (remote, expected) in MODEL_FILES.items():
        dest = target / name
        if dest.is_file() and file_hash(dest) == expected:
            print(f"검증 완료: {name}")
            continue
        partial = dest.with_suffix(dest.suffix + ".part")
        try:
            if from_dir:
                candidate = from_dir / name
                if not candidate.exists():
                    candidate = from_dir / aliases[name]
                shutil.copyfile(candidate, partial)
            else:
                url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{remote}"
                print(f"다운로드: {name}", flush=True)
                with urlopen(url, timeout=60) as response, partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if file_hash(partial) != expected:
                raise PocError(f"모델 해시 불일치: {name}")
            partial.replace(dest)
        except (OSError, PocError) as error:
            partial.unlink(missing_ok=True)
            raise PocError(f"모델 준비 실패 ({name}): {type(error).__name__}") from None
        print(f"준비 완료: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="선택: 수업 .models 캐시에서 검증 후 복사")
    args = parser.parse_args()
    try:
        prepare(args.from_dir)
    except PocError as error:
        parser.exit(1, f"{error}\n")
