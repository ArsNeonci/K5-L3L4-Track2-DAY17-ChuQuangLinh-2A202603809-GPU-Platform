"""Download and verify the official Keras CIFAR-10 mirror, then run the frozen preparer.

Run from any directory: python submission/tools/prepare_data_mirror.py
HTTPS certificate verification remains enabled. No frozen source files are modified.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data" / "raw" / "cifar-10-python.tar.gz"
MIRROR_URL = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    "cifar-10-python.tar.gz"
)
SOURCE_URL = (
    "https://raw.githubusercontent.com/keras-team/keras/master/"
    "keras/src/datasets/cifar10.py"
)
EXPECTED_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_archive() -> None:
    if ARCHIVE.is_file() and sha256_file(ARCHIVE) == EXPECTED_SHA256:
        print(f"Verified existing archive: {ARCHIVE}")
        return

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    partial = ARCHIVE.with_name(ARCHIVE.name + ".part")
    digest = hashlib.sha256()
    print(f"Downloading: {MIRROR_URL}")
    request = urllib.request.Request(MIRROR_URL, headers={"User-Agent": "Lab17-CIFAR10-Setup/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        if not response.geturl().lower().startswith("https://"):
            raise RuntimeError("Refusing a redirect that downgrades HTTPS")
        while chunk := response.read(CHUNK_SIZE):
            output.write(chunk)
            digest.update(chunk)

    actual = digest.hexdigest()
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            f"Archive SHA256 mismatch: expected {EXPECTED_SHA256}, got {actual}. "
            f"Unverified download retained at {partial}; the preparer was not run."
        )
    partial.replace(ARCHIVE)
    print(f"SHA256 verified: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare_archive()
    sys.path.insert(0, str(ROOT))
    # Lazy import: --help and syntax checks never load PyTorch or start a benchmark.
    from lab.s1.prepare_data import main as prepare_data

    prepare_data()


if __name__ == "__main__":
    main()
