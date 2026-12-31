"""Read-only first-token diagnostics, independent of graded completion tests."""
import math
from scripts.compare import check, digest
from scripts.probe_slots import post, together


def sample(name, payload, result):
    tm = result["timings"]
    choices = result["completion_probabilities"]
    check(result["id_slot"] == payload["id_slot"] and not result["truncated"], "Lost slot or truncated prompt")
    check(tm["predicted_n"] == 1 and len(choices) == 1, "Expected one diagnostic prediction")
    choice = choices[0]
    top = [[item["id"], item["logprob"]] for item in choice["top_logprobs"]]
    check(len(top) == 6 and choice["id"] == top[0][0] and all(math.isfinite(p) for _,p in top)
          and all(a[1] >= b[1] for a,b in zip(top,top[1:])), "Invalid greedy ranking")
    return dict(name=name, prompt=digest(payload["prompt"].encode()), slot=result["id_slot"],
                cached=tm["cache_n"], fresh=tm["prompt_n"], newline=result["content"].startswith("\n"), top=top)


def probe(base, slots, cases, runs, group):
    """Pin the same two inputs, reverse their slots, then change only how they arrive.

    Use a single greedy token without stop strings so that a leading newline
    remains observable. This is never scored as a normal answer.
    """
    check(slots in (1,2), "Use one or two slots for first-token diagnostics")
    pairs = [("key0","key1"), ("key2","key3")] if group == "long" else [("audio_upload","lock")]
    batches = []
    modes = ["serial", "together"][:slots]
    for turn in range(runs):
        for reverse in range(slots):
            for mode in (modes if (turn + reverse) % 2 == 0 else reversed(modes)):
                for names in pairs:
                    payloads = [dict(prompt=cases[name][2], seed=42, temperature=0, stream=False, n_predict=1,
                                     id_slot=(i+reverse)%slots, cache_prompt=group=="long", n_probs=6,
                                     post_sampling_probs=False, return_tokens=True) for i,name in enumerate(names)]
                    replies = together(base,payloads) if mode=="together" else [
                        post(base,"/completion",p) for p in payloads]
                    check(len(replies) == 2, "Lost first-token reply")
                    rows = [sample(n,p,r) for n,p,r in zip(names,payloads,replies)]
                    batches.append(dict(repeat=turn,mode=mode,rows=rows))
    return dict(group=group,batches=batches)
