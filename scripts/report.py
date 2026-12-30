"""Recompute paired totals from compare.py JSON. No extra packages or server required."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import math
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.workloads import tasks
from scripts.compare import payload_for

ORDER = ("plain", "stock3", "stock6", "stock15", "b390")
PARTS = ("short", "zh", "en", "new_code", "edit", "refactor", "prefill", "follow")
TITLES = {"short":"中文短答", "zh":"中文续写", "en":"英文续写", "new_code":"新写 Python",
          "edit":"中文编辑", "refactor":"代码重构", "prefill":"首次长输入", "follow":"短追问",
          "fixed":"固定长度补全", "all":"整组"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(directory, candidate=None):
    paths = [directory / (key+".json") for key in ORDER if (directory / (key+".json")).is_file()]
    require(len(paths) >= 2, "Need at least two complete profile files")
    if candidate is not None:
        require(candidate.stem == "b390" and (directory/"b390.json").is_file(),
                "Compare two B390 profiles with a shared upstream baseline")
        paths.append(candidate)
    loaded = {}
    for idx, path in enumerate(paths):
        is_update = candidate is not None and idx == len(paths)-1
        result = json.loads(path.read_text(encoding="utf8"))
        label = path.stem
        require(result["complete"] is True and result["profile"] == label, f"{label}: incomplete")
        require(math.isfinite(result["ready_s"]) and result["ready_s"] > 0, label)
        fixture = list(tasks())
        require(len(result["rows"]) == len(fixture), f"{label}: task count")
        for row, case in zip(result["rows"], fixture):
            name, group, _, expected, limit, _ = case
            sig = sha256(payload_for(case)).hexdigest()
            require(row["request"] == sig and (row["name"],row["group"]) == (name,group),
                    f"{label}/{name}: different request")
            require(row["limit"] == limit and 0 < row["n"] <= limit, name)
            require(row["prompt"] > 0 and row["cached"] >= 0, name)
            if group == "follow":
                require(row["cached"] >= 8192, f"{label}/{name}: prefix not reused")
            require(row["ok"] is None if expected is None else type(row["ok"]) is bool, name)
            require(re.fullmatch("[0-9a-f]{64}", row["output"]), name)
            for field in ("pp_ms","decode_ms","first_ms","wall_ms"):
                require(math.isfinite(row[field]) and row[field] > 0, name)
            require(row["first_ms"] <= row["wall_ms"], name)
            require(0 <= row["accepted"] <= row["proposed"], name)
            if group in ("zh","en","new_code"):
                require(row["n"] == limit, f"{label}/{name}: fixed length failed")
        require((sum(r["proposed"] for r in result["rows"]) == 0) == (label == "plain"), label)
        if loaded:
            base = next(iter(loaded.values()))
            require(result["ctx"] == base["ctx"], "Context mismatch")
            require((result["version"] != base["version"]) == is_update, "Unexpected project version")
            for x,y in zip(base["rows"], result["rows"]):
                require(x["cached"]+x["prompt"] == y["cached"]+y["prompt"], "Total input differs: "+x["name"])
        loaded[label+"-v"+result["version"] if is_update else label] = result
    return loaded


def summarize(rows, ref):
    total = lambda key: sum(r[key] for r in rows)
    n, a, d = total("n"), total("accepted"), total("proposed")
    return dict(cases=len(rows), tokens=n, tps=1000*n/total("decode_ms"),
                input_tps=1000*total("prompt")/total("pp_ms"),
                first_ms=median(r["first_ms"] for r in rows),
                wall_s=total("wall_ms")/1000, pp_ms=total("pp_ms"), new_input=total("prompt"),
                cached=total("cached"), accepted=a, proposed=d, acceptance_pct=100*a/d if d else None,
                scored=sum(r["ok"] is not None for r in rows), passed=sum(r["ok"] is True for r in rows),
                failed=[r["name"] for r in rows if r["ok"] is False],
                changed=[r["name"] for r in rows if r["output"] != ref[r["name"]]["output"]])


def analyze(data):
    baseline = next(iter(data))
    ref = {r["name"]:r for r in data[baseline]["rows"]}
    tables = {}
    for group in (*PARTS, "fixed", "all"):
        tab = {}
        for label, run in data.items():
            rows = [r for r in run["rows"] if group=="all" or r["group"]==group or
                    (group=="fixed" and r["group"] in ("zh","en","new_code"))]
            tab[label] = summarize(rows, ref)
        tables[group] = tab
    cases = {name: {label: summarize([run["rows"][idx]], ref)
                    for label, run in data.items()} for idx, name in enumerate(ref)}
    return dict(baseline=baseline, context=data[baseline]["ctx"],
                startup_s={k:v["ready_s"] for k,v in data.items()}, groups=tables, cases=cases)


def markdown(report):
    base = report["baseline"]
    print("## 对照结果\n")
    print(f"窗口 {report['context']}。正文变化按返回文本的 SHA-256 与 {base} 比较。首字为每组首个非空文本块耗时的中位数，等待为整组合计，不含启动和预热。固定长度补全汇总了中文续写、英文续写和新写 Python，各行有重叠。\n")
    print("进程启动至就绪用时 " + "，".join(f"{k} {s:.3f} s" for k,s in report["startup_s"].items()) + "。\n")
    print("| 首次长文预填充 | 新输入词元 | 缓存词元 | 预填充 ms | 输入 tps |")
    print("|---|---:|---:|---:|---:|")
    for label, row in report["groups"]["prefill"].items():
        print(f"| {label} | {row['new_input']} | {row['cached']} | {row['pp_ms']:.3f} | {row['input_tps']:.2f} |")
    print()
    print("| 任务 | 配置 | 输出词元 | 生成 t/s | 首字 ms | 等待 s | 接受 / 送验 | 接受率 | 通过 / 判定 | 正文变化数 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group, table in report["groups"].items():
        for label,r in table.items():
            rate = "—" if not r["proposed"] else f"{r['acceptance_pct']:.2f}%"
            fraction = "—" if not r["proposed"] else f"{r['accepted']}/{r['proposed']}"
            score = "—" if not r["scored"] else f"{r['passed']}/{r['scored']}"
            print(f"| {TITLES[group]} | {label} | {r['tokens']} | {r['tps']:.2f} | {r['first_ms']:.0f} | "
                  f"{r['wall_s']:.2f} | {fraction} | {rate} | {score} | {len(r['changed'])} |")
    print("\n## 逐题生成速度（t/s）\n")
    print("✓ 表示通过，✗ 表示失败，无标记的题目只计时。极短输出请优先看上表的等待时间。\n")
    print("| 题目 | " + " | ".join(report["startup_s"]) + " |")
    print("|---|" + "---:|" * len(report["startup_s"]))
    for name, table in report["cases"].items():
        def cell(r):
            mark = (" ✓" if r["passed"] else " ✗") if r["scored"] else ""
            return f"{r['tps']:.2f}{mark}"
        print(f"| {name} | " + " | ".join(map(cell, table.values())) + " |")


def chat_stats(directory):
    """Recheck visible answers and aggregate the four independent chat requests."""
    from scripts.probe import chat_payload
    cases = [c for c in tasks() if c[1] in ("prefill", "follow")]
    tables = {}
    context = None
    for label in ORDER:
        path = directory / (label+".json")
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf8"))
        if context is None:
            context = data["ctx"]
        require(data["profile"] == label and data["ctx"] == context, label)
        rows = data["rows"]
        require(len(rows) == len(cases), "Use probe.py --chat-only")
        for row, (name, _, prompt, expected, _, _) in zip(rows, cases):
            require(row["method"] == "chat" and row["name"] == name, label)
            require(row["request"] == sha256(chat_payload(prompt)).hexdigest(), name)
            ok = row["output"] == sha256(expected.encode()).hexdigest() and row["stop"] == "stop"
            require(row["ok"] is ok and 0 < row["n"] <= 384, name)
            require(0 < row["wall_ms"] < math.inf and row["cached"] >= 0, name)
        tables[label] = dict(first_s=rows[0]["wall_ms"]/1000,
                             later_s=median(r["wall_ms"] for r in rows[1:])/1000,
                             total_s=sum(r["wall_ms"] for r in rows)/1000,
                             tokens=sum(r["n"] for r in rows), passed=sum(r["ok"] for r in rows))
    require(tables, "No chat results")
    return {"context": context, "profiles": tables}


def chat_markdown(stats):
    print("## 聊天接口查码\n")
    print(f"窗口 {stats['context']}。按客户端收到完整响应的时间计，不含启动和预热。生成词元含思考过程。\n")
    print("| 配置 | 首问 s | 后三问中位 s | 合计 s | 生成词元 | 通过 |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, s in stats["profiles"].items():
        print(f"| {label} | {s['first_s']:.2f} | {s['later_s']:.2f} | {s['total_s']:.2f} | "
              f"{s['tokens']} | {s['passed']}/4 |")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--chat", action="store_true", help="Read probe.py --chat-only results")
    parser.add_argument("--candidate", type=Path, help="Also compare a newer release's b390.json")
    options = parser.parse_args()
    if options.chat and options.candidate:
        parser.error("--candidate is for raw completions")
    stats = chat_stats(options.directory) if options.chat else analyze(inputs(options.directory, options.candidate))
    if options.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False))
    elif options.chat:
        chat_markdown(stats)
    else:
        markdown(stats)
