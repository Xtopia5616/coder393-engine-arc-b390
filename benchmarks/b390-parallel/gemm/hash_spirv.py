"""Hash the SPIR-V words in a generated B390 header, independent of C++ formatting."""
import hashlib
from pathlib import Path
import re
import struct


def modules(header):
    parsed = {}
    items = re.finditer(rb"static const uint32_t (\w+)\[(\d+)\] = \{(.*?)\};", header, re.S)
    for item in items:
        name = item[1].decode("ascii")
        fields = item[3].strip().rstrip(b",").split(b",")
        if name in parsed or len(fields) != int(item[2]):
            raise ValueError(f"Duplicate or truncated module {name}")
        words = []
        for raw in fields:
            word = raw.strip()
            if not re.fullmatch(rb"0x[0-9A-Fa-f]{8}u", word):
                raise ValueError(f"Invalid word in {name}")
            words.append(int(word[:-1], 16))
        if len(words) < 5 or words[0] != 0x07230203:
            raise ValueError(f"Missing SPIR-V header for {name}")
        binary = struct.pack(f"<{len(words)}I", *words)
        parsed[name] = hashlib.sha256(binary).hexdigest()
    if not parsed:
        raise ValueError("No B390 shader modules")
    return parsed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headers", type=Path, nargs="+")
    for path in parser.parse_args().headers:
        for key, digest in modules(path.read_bytes()).items():
            print(digest, key)
