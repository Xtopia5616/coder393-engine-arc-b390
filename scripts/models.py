"""Check the two GGUFs for this profile, optionally fetching missing weights."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "target": (
        "https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/"
        "resolve/3e1508a670e83a619ee9b7d932455bfc4b752ede/GGUF/"
        "Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3_LynnStyle.gguf",
        13813944800,
        "1425c4a8e8d669d87ec4451d8b06bb1598520755a55861068d934ad4b7b5941b",
    ),
    "draft": (
        "https://huggingface.co/Xtopia/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Spellbreak-GGUF/"
        "resolve/3b50624f52d505d380af200c23b3b8419ad6ce19/"
        "dflash-Muse-Glimmer-1.5-30B-Coder393-Assistant-FFN_Q2_K.gguf",
        1096904832,
        "d826beb783958cef557b9f3600337244d072caa9d6557ed545d2f8351a4704c2",
    ),
}


def read_blocks(source, output, expected):
    digest = hashlib.sha256()
    written = 0
    step = 256 * 1024 * 1024
    while block := source.read(4 * 1024 * 1024):
        written += len(block)
        if written > expected:
            raise ValueError("File larger than the pinned size")
        digest.update(block)
        if output is not None:
            output.write(block)
            if written % step < len(block):
                print(f"  {written / expected:.0%}", flush=True)
    if written != expected:
        raise ValueError(f"Incomplete file ({written} of {expected} bytes)")
    return digest.hexdigest()


def ensure(path, spec, download):
    url, size, sha = spec
    if path.exists():
        with path.open("rb") as source:
            if path.stat().st_size != size or read_blocks(source, None, size) != sha:
                raise ValueError(f"Wrong size or SHA-256 for {path}. File left unchanged.")
        return
    if not download:
        raise FileNotFoundError(f"{path} is missing. Supply the GGUF or pass --download.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < size:
        raise OSError(f"Insufficient disk space for {path}")
    print(f"Downloading {path.name} ({size:,} bytes) from Hugging Face", flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as f:
        temp = Path(f.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as source, temp.open("wb") as output:
            if read_blocks(source, output, size) != sha:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
        # link() publishes the verified file without replacing any existing file.
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true", help="fetch missing models, about 14.9 GB in total")
    ap.add_argument("--model", type=Path, default=ROOT / "models/target.gguf")
    ap.add_argument("--draft", type=Path, default=ROOT / "models/draft.gguf")
    args = ap.parse_args()
    try:
        for key, path in (("target", args.model), ("draft", args.draft)):
            ensure(path, FILES[key], args.download)
            print(f"Verified {key}: {FILES[key][2]}")
    except (OSError, ValueError) as exc:
        print(f"Model check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
