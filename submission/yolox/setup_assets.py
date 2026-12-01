"""Fetch the pinned official YOLOX source and tiny weights; do not install/build YOLOX.

Run with .venv/Scripts/python.exe submission/yolox/setup_assets.py from repo root.
Archives are retained under ignored data/yolox/, outside the submitted source tree.
"""
from pathlib import Path
import hashlib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/yolox"
ASSETS = (
    ("https://github.com/Megvii-BaseDetection/YOLOX/archive/refs/tags/0.3.0.zip",
     "yolox-0.3.0.zip", "50b484d2fe08dd8d90fe66d41b71072eb10c7065a661086364b1482d98413bf6"),
    ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth",
     "yolox_tiny.pth", "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0"),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    for url, name, expected in ASSETS:
        path = BASE / name
        if not path.exists() or digest(path) != expected:
            partial = path.with_name(path.name + ".part")
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if digest(partial) != expected:
                raise RuntimeError(f"SHA256 mismatch for {url}; refusing to use download")
            partial.replace(path)
        print(name, path.stat().st_size, digest(path))
    source = BASE / "source"
    if not source.exists():
        with zipfile.ZipFile(BASE / "yolox-0.3.0.zip") as archive:
            root = BASE.resolve()
            if not all((root / name).resolve().is_relative_to(root) for name in archive.namelist()):
                raise RuntimeError("Unsafe archive path")
            archive.extractall(BASE)
        (BASE / "YOLOX-0.3.0").rename(source)
    print("Source:", source)
    print("Image:", source / "assets/dog.jpg")


if __name__ == "__main__":
    main()
