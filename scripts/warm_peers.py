"""Check effects of a changed neighbour on resident and restored text histories."""
import argparse
import json
from pathlib import Path
import re
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.compare import binary_id, check, check_idle, digest, service
from scripts.peer_isolation import compare_peers
from scripts.probe_slots import post

WIDTHS = (1, 7, 8, 9, 16, 17, 64)
CASES = ["rollback", *["append-" + str(w) for w in WIDTHS]]


def mixed_widths(slots):
    # Put a long prompt after the short rows. Fill all 512 positions
    # in the second batch, then check every cache on the next step.
    return {
        "mixed-7": [7] * (slots-1) + [383],
        "mixed-16": [16] * (slots-1) + [512 - 16*(slots-1)],
        "after-mixed": [1] * slots,
    }


def layouts(slots):
    # Change just one peer at a time. A two-slot configuration needs a
    # third pattern to cover two different changes for each target.
    yield [0] * slots
    for variant in ([1, 2] if slots == 2 else [1]):
        for i in range(slots):
            yield [variant if j == i else 0 for j in range(slots)]


def fingerprint(ids):
    return digest(json.dumps(ids, separators=(",", ":")).encode())


def restored_slots(trace):
    return [int(n) for n in re.findall(r"\bid\s+(\d+)\s*\|\s*task\s+\d+\s*\|\s*restored context checkpoint\b", trace)]


def compare(processes, slots):
    check([p["layout"] for p in processes] == list(layouts(slots)), "Missing or reordered layout")
    extra = mixed_widths(slots) if processes[0].get("mixed_widths") else {}
    cases = [*CASES, *extra] + (["reload"] if processes[0].get("reload") else [])
    rows = []
    for p in processes:
        check(all(p.get(k,False) == processes[0].get(k,False) for k in ("reload","batch_widths","mixed_widths")),
              "Probe mode changed")
        check(p["complete"] and p["restores"] >= slots and p["restored_slots"]==list(range(slots)),
              "Did not exercise checkpoint restoration on every slot")
        samples = p["samples"]
        check([(r["case"],r["slot"]) for r in samples] ==
              [(name,i) for name in cases for i in range(slots)], "Probe order or slot changed")
        previous = [0] * slots
        for row, ref in zip(samples, processes[0]["samples"]):
            check((row["lengths"],row["cached"],row["prompt"]) ==
                  (ref["lengths"],ref["cached"],ref["prompt"]), "Different history geometry")
            check(len(row["lengths"]) == slots and row["cached"] + row["prompt"] == row["lengths"][row["slot"]],
                  "Incorrect prompt accounting")
            if row["case"] == "reload":
                check(row["cached"] == 0 and row["prompt"] >= 512 and row["prompt"] == row["lengths"][row["slot"]],
                      "Reload was not a full prefill")
            else:
                check(row["cached"] > 0 and row["prompt"] > 0, "Cold request in history probe")
            slot = row["slot"]
            if row["case"] in extra:
                check(row["cached"] == previous[slot] and row["prompt"] == extra[row["case"]][slot],
                      "Mixed suffix was not evaluated at the requested width")
            previous[slot] = row["lengths"][slot]
            # The changed sequence is a control input, not a scored target.
            if p["layout"][row["slot"]] == 0:
                check(row["input"] == ref["input"], "Unexpected change to target")
                rows.append(row)
            else:
                check(row["input"] != ref["input"], "Control sequence was not varied")
    result = compare_peers(rows, cases, slots)
    result["scored"] = len(rows)
    return result


def exercise(base, layout, length, process):
    slots = len(layout)

    def ids(text):
        return post(base, "/tokenize", dict(content=text, add_special=False))["tokens"]

    histories = []
    patterns = ("A long green meadow beside the river. ", "茶山上长着三十种不同的树。", "struct Part { int n; }; // checked\n")
    for i,variant in enumerate(layout):
        seed = ids(f"Session {i}:\n" + patterns[variant])
        check(seed, "Empty tokenization")
        n = length + 11*i
        histories.append((seed * (1 + n//len(seed)))[:n])

    # Track every prompt sent to each slot, including discarded suffixes.
    sent = [[] for _ in layout]
    lengths = [0]*slots

    options = dict(n_predict=1, seed=42, temperature=0, stream=False, ignore_eos=True,
                   n_probs=6, post_sampling_probs=False, return_tokens=True)

    def request(i, tokens, case=None):
        r = post(base, "/completion", dict(id_slot=i, prompt=tokens, cache_prompt=case != "reload", **options))
        sent[i].append(fingerprint(tokens))
        lengths[i] = len(tokens)
        record(i, tokens, case, r)

    def record(i, tokens, case, r):
        tm = r["timings"]
        check(r.get("id_slot")==i and tm["predicted_n"]==1 and not r.get("truncated"), "Slot or length changed")
        check(tm["cache_n"] + tm["prompt_n"] == len(tokens), "Unexpected prompt accounting")
        if case is not None:
            choice = r["completion_probabilities"][0]
            top = [[t["id"],t["logprob"]] for t in choice["top_logprobs"]]
            check(len(top)==6 and top[0][0]==choice["id"], "Incomplete ranking")
            process["samples"].append(dict(
                slot=i, case=case, input=sent[i][-1], peers=fingerprint(sent[:i]+sent[i+1:]),
                lengths=lengths.copy(), prompt=tm["prompt_n"], cached=tm["cache_n"], top=top))

    for i,h in enumerate(histories):
        request(i,h)
    # Make the discarded suffix long enough to force the sliding window
    # past the fork. Follow it with a different continuation of the prefix.
    for i,h in enumerate(histories):
        request(i,h + [31+i]*1536)
    for h in histories:
        h.extend(ids("\nPlease list three possible next steps for the report.\n"))
    for i,h in enumerate(histories):
        request(i,h,"rollback")
    extra = mixed_widths(slots) if process.get("mixed_widths") else {}
    plan = {f"append-{w}": [w] * slots for w in WIDTHS}
    for case, widths in {**plan, **extra}.items():
        for i,h in enumerate(histories):
            h.extend([55+i]*widths[i])
        if process.get("batch_widths") or case in extra:
            # One array keeps all rows in the same scheduling pass. Assert
            # the server returned the original slot for every history.
            replies = post(base, "/completion", dict(prompt=histories, cache_prompt=True, **options))
            check(isinstance(replies, list) and len(replies) == slots, "Missing batch replies")
            for i,h in enumerate(histories):
                sent[i].append(fingerprint(h))
                lengths[i] = len(h)
            for i,h in enumerate(histories):
                record(i,h,case,replies[i])
        else:
            for i,h in enumerate(histories):
                request(i,h,case)
    if process.get("reload"):
        for i,h in enumerate(histories):
            request(i,h[:length+11*i],"reload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--slots", type=int, choices=(2,4), default=2)
    parser.add_argument("--length", type=int, choices=(3072,4352,9216), default=3072)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--batch-widths", action="store_true", help="submit each suffix as one array of prompts")
    parser.add_argument("--mixed-widths", action="store_true", help="mix short and long suffixes, then recheck all slots")
    parser.add_argument("--reload", action="store_true", help="also score fresh prefills beside occupied slots")
    args = parser.parse_args()
    check_idle()
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.out/"run.json"
    data=dict(version=run.version(), complete=False, slots=args.slots, length=args.length, keep_idle=True,
              target="original" if args.original else "spellbreak", processes=[])

    def save():
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,indent=1)+"\n",encoding="utf8")
        tmp.replace(path)

    try:
        for step,layout in enumerate(layouts(args.slots)):
            check_idle()
            with socket.socket() as sock:
                sock.bind((run.HOST,0))
                port=sock.getsockname()[1]
            cmd,env=run.command(port=port,server=args.server,slots=args.slots,context=131072,spellbreak=not args.original)
            cmd.append("--no-cache-idle-slots")
            run.validate_files(cmd,full=True)
            run.validate_parallel(cmd)
            identity=binary_id(Path(cmd[0]))
            if not step:
                data.update(files=identity,runtime=run.runtime_version(cmd[0]))
            check(data["files"]==identity, "Engine changed between trials")
            entry=dict(profile="b390",complete=False,layout=layout,samples=[],slots=args.slots,
                       batch_widths=args.batch_widths,mixed_widths=args.mixed_widths,reload=args.reload)
            data["processes"].append(entry)
            save()
            log=args.out/("server-"+str(step)+".log")
            print("Layout",layout,flush=True)
            with service(cmd,env,log,entry) as (_,base):
                exercise(base,layout,args.length,entry)
            trace=log.read_text(encoding="utf8",errors="replace")
            restored = restored_slots(trace)
            entry.update(restores=len(restored),restored_slots=sorted(set(restored)))
            entry["complete"]=True
            save()
            print("Restores",entry["restores"],"cached",[r["cached"] for r in entry["samples"][:args.slots]],flush=True)
        data["comparison"]=compare(data["processes"],args.slots)
        data["complete"]=True
        print("Scored",data["comparison"]["scored"],"stable",data["comparison"]["ok"],flush=True)
        return 0 if data["comparison"]["ok"] else 1
    finally:
        save()


if __name__=="__main__":
    raise SystemExit(main())
