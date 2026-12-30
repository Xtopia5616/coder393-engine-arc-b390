"""Test the exact reuse state machine from the patched engine, with fixture types."""
from pathlib import Path
import sys


def main(source: Path, target: Path):
    text = source.read_text(encoding="utf-8")
    start = text.index("struct v52_code_state {")
    end = text.index('#include "rerank55.h"', start)
    state = text[start:end].rstrip()
    if not state.endswith("};") or "CODER_V55_REUSE" not in state:
        raise ValueError("Unexpected DFlash2 implementation. Check the pinned patch.")
    target.write_text("namespace candidate {\n" + state + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
