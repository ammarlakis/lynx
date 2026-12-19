"""Fetch the selected upstream weights and check them against the release hashes."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

MODELS = Path(__file__).resolve().parents[1] / "models"
BASE = {
    "yolox.onnx": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
    "pose.onnx": "https://huggingface.co/JunkyByte/easy_ViTPose/resolve/e83805274e89428969355ec4afffcbc413e79188/onnx/apt36k/vitpose-s-apt36k.onnx",
    "deeplab.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite",
    "yamnet.tflite": "https://storage.googleapis.com/audioset/yamnet.tflite",
}
FACE = "https://huggingface.co/hugocornellier/cat-face-landmarks/resolve/8404a7a9a98ba7752a48f55dfba0f957381ee775/"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def ensure(path, url, expected, check):
    if path.exists() or check:
        verify(path, expected)
        return
    print(f"Downloading {path.name} ...", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        partial = Path(temp) / path.name
        with urlopen(url, timeout=90) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify(partial, expected)
        partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify offline only")
    parser.add_argument(
        "--with-face", action="store_true", help="Include CC BY-NC 4.0 face weights"
    )
    parser.add_argument(
        "--with-voting",
        action="store_true",
        help="Include Perch and CatMeows for local voting",
    )
    args = parser.parse_args()
    urls = BASE.copy()
    if args.with_voting:
        print("CatMeows · University of Milan · CC BY-NC 4.0 · see models/README.md")
        urls["perch_v2_backbone.tflite"] = (
            "https://huggingface.co/biodiversica/Perch-onnx-backbone/resolve/"
            "0352630b17d84f37566bf94676fb51ac4b99e562/perch_v2_backbone.tflite"
        )
        urls["catmeows.zip"] = (
            "https://zenodo.org/api/records/4008297/files/dataset.zip/content"
        )
    if args.with_face:
        print(
            "Face weights © 2026 Hugo Cornellier · CC BY-NC 4.0 · see models/README.md"
        )
        for name in ("cat_face_localizer.tflite", "cat_face_landmarks_full.tflite"):
            urls[name] = FACE + name
    hashes = {
        name: digest
        for digest, name in (
            row.split() for row in (MODELS / "SHA256SUMS").read_text().splitlines()
        )
    }
    for name, url in urls.items():
        try:
            ensure(MODELS / name, url, hashes[name], args.check)
        except (OSError, ValueError) as error:
            raise SystemExit(f"Cannot verify {name}: {error}") from error
    print(f"Verified {len(urls)} files.")


if __name__ == "__main__":
    main()
