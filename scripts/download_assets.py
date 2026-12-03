"""Download and verify the public dataset and MediaPipe task asset."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "dataset": {
        "url": "https://data.mendeley.com/public-files/datasets/smzggbnkd2/files/290fc681-61c7-4666-ad92-f2544b10790f/file_downloaded",
        "path": ROOT / "data" / "external" / "attention_detection_dataset_v3.csv",
        "sha256": "b577cb262d35f8b4b31db3bcb4132e82ed09aca0514f430178f3d3959154e685",
    },
    "landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "path": ROOT / "models" / "face_landmarker.task",
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    },
    "hand_landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        "path": ROOT / "models" / "hand_landmarker.task",
        "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    },
    "object_detector": {
        "url": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
        "path": ROOT / "models" / "efficientdet_lite0.tflite",
        "sha256": "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, *, force: bool) -> Path:
    asset = ASSETS[name]
    path = asset["path"]
    if path.exists() and not force:
        actual = sha256(path)
        if actual == asset["sha256"]:
            print(f"Verified existing {name}: {path}")
            return path
        raise ValueError(f"Existing {path} has unexpected SHA-256: {actual}")

    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        asset["url"],
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    )
    with urlopen(request) as response, path.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    actual = sha256(path)
    if actual != asset["sha256"]:
        path.unlink()
        raise ValueError(f"Downloaded {name} has unexpected SHA-256: {actual}")
    print(f"Downloaded and verified {name}: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force", action="store_true", help="redownload even if the existing hash matches"
    )
    parser.add_argument("names", nargs="*", choices=sorted(ASSETS), default=sorted(ASSETS))
    args = parser.parse_args()
    for name in args.names:
        download(name, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
