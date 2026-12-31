"""Recompute shader comparisons from same-buffer, paired B390 device timings."""
import json
import math
from pathlib import Path
import re
from statistics import median


def verify(d):
    q = d["kind"] == "q4"
    n = 10 if q else 6
    controls = {"spv_q4k_cmf_64x16", "spv_q4k_cmf_64x32"} if q else {"spv_v50_fa_dec_i8qk_t128"}
    if d["device"] != "B390" or d["kind"] not in ("q4", "split") or d["rounds"] != n:
        raise ValueError("Wrong device or workload")
    if len(d["variants"]) != 11 or set(d["modules"]) != (set(d["variants"]) | controls):
        raise ValueError("Incomplete pipeline set")
    if d.get("module_format") != "sha256-spirv-le32":
        raise ValueError("Unspecified module representation")
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in d["modules"].values()):
        raise ValueError("Bad module hash")
    expected = {("synthetic", v) for v in (True, False)}
    if q:
        expected.update({("weights", v) for v in (True, False)})
    shapes = None
    for trial in d["runs"]:
        name = (trial["input"], trial["reverse"])
        if name not in expected:
            raise ValueError("Wrong input or direction")
        expected.remove(name)
        dims = {tuple(b["dimensions"]) for b in trial["shapes"]}
        if len(trial["shapes"]) != len(dims) or len(dims) != (30 if q else 18):
            raise ValueError("Missing or duplicate dimension")
        if shapes is not None and dims != shapes:
            raise ValueError("Dimensions changed")
        shapes = dims
        for batch in trial["shapes"]:
            size = batch["dimensions"]
            if not all(type(v) is int and v >= 0 for v in size) or len(size) != (3 if q else 5):
                raise ValueError("Invalid dimension")
            candidates = [k for k, v in d["variants"].items()
                          if not q or v["BN"] == (16 if size[2] <= 16 else 32)]
            if batch["labels"] != ["stock", *candidates]:
                raise ValueError("Missing or misplaced reference")
            m = len(candidates)+1
            if len(batch["order"]) != n or len(batch["us"]) != n:
                raise ValueError("Incomplete timing")
            for i, (order, times) in enumerate(zip(batch["order"], batch["us"], strict=True)):
                if sorted(order) != list(range(m)) or (i%2 and order[::-1] != batch["order"][i-1]):
                    raise ValueError("Missing pair")
                if len(times) != m or not all(math.isfinite(v) and v > 0 for v in times):
                    raise ValueError("Invalid duration")
    if expected:
        raise ValueError("Missing pass")


def scores(d, source="synthetic", include=lambda size: True):
    verify(d)
    groups = {v: [] for v in d["variants"]}
    for trial in d["runs"]:
        if trial["input"] != source:
            continue
        for b in trial["shapes"]:
            if not include(b["dimensions"]):
                continue
            for row in b["us"]:
                for k, t in zip(b["labels"][1:], row[1:], strict=True):
                    groups[k].append(100*(1-t/row[0]))
    if not any(groups.values()):
        raise ValueError("No matching timings")
    return {k: (len(values), round(median(values), 2), sum(v > 0 for v in values))
            for k, values in groups.items() if values}


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    data = json.loads((folder / "q4k.json").read_bytes())
    print("Q4_K synthetic", scores(data))
    print("Q4_K weights", scores(data, "weights"))
    data = json.loads((folder.parent / "decode-probes" / "split.json").read_bytes())
    print("Split attention", scores(data, include=lambda size: size[-1] == 0))
    print("Mask controls", scores(data, include=lambda size: size[-1] != 0))
    data = json.loads((folder.parent / "decode-probes" / "long-mask.json").read_bytes())
    print("Extended plan to 48K", scores(data, include=lambda s: s[-1] == 0 and s[1] <= 49152))
    print("Extended plan over 48K", scores(data, include=lambda s: s[-1] == 0 and s[1] > 49152))
    print("Extended controls", scores(data, include=lambda s: s[-1] != 0))
