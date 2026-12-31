"""Controls for the restored history comparison. No model needed."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch
from scripts import warm_peers as warm


def simulated(n):
    processes = []
    for layout in warm.layouts(n):
        rows = []
        for case in warm.CASES:
            for i, variant in enumerate(layout):
                rows.append(dict(case=case, slot=i, input=str((variant, case, i)),
                                 peers=str(layout[:i]+layout[i+1:]), lengths=[19+j for j in range(n)],
                                 cached=17, prompt=2+i, top=[[j,-float(j)] for j in range(6)]))
        processes.append(dict(layout=layout, complete=True, samples=rows, restores=n,
                              restored_slots=list(range(n))))
    return processes


class TestWarmProfiles(unittest.TestCase):
    def test_array_submissions_track_all_histories_before_comparing_slots(self):
        sizes = [0,0]
        batches = []

        def fake(_base, path, body):
            if path == "/tokenize":
                return {"tokens": list(body["content"].encode())}
            prompts = body["prompt"]
            def reply(slot, tokens):
                cached = min(sizes[slot],len(tokens)-1) if body["cache_prompt"] else 0
                sizes[slot] = len(tokens)
                top = [dict(id=i,logprob=-i) for i in range(6)]
                return dict(id_slot=slot,timings=dict(cache_n=cached,prompt_n=len(tokens)-cached,predicted_n=1),
                            completion_probabilities=[dict(id=0,top_logprobs=top)])
            if "id_slot" in body:
                return reply(body["id_slot"],prompts)
            replies = [reply(i,p) for i,p in enumerate(prompts)]
            batches.append(sizes.copy())
            return replies

        data = dict(batch_widths=True,mixed_widths=True,reload=True,samples=[])
        with patch.object(warm,"post",fake):
            warm.exercise("local",[0,1],3072,data)
        rows = data["samples"]
        self.assertEqual(len(batches),len(warm.WIDTHS)+3)
        self.assertEqual([r["prompt"] for r in rows[-8:-2]], [7, 383, 16, 496, 1, 1])
        self.assertEqual([r["lengths"] for r in rows[2:-2]], [sizes for sizes in batches for _ in range(2)])
        self.assertEqual([r["prompt"] for r in rows[-2:]],[3072,3083])

    def test_mixed_suffixes_require_both_the_exact_width_and_an_intact_history(self):
        data = simulated(4)
        widths = warm.mixed_widths(4)
        self.assertEqual(widths["mixed-16"], [16, 16, 16, 464])
        for p in data:
            p["mixed_widths"] = True
            lengths = [19+i for i in range(4)]
            for name, delta in widths.items():
                updated = [a+b for a,b in zip(lengths,delta)]
                for i, row in enumerate(p["samples"][:4]):
                    p["samples"].append(dict(row,case=name,cached=lengths[i],lengths=updated,prompt=delta[i]))
                lengths = updated
        self.assertTrue(warm.compare(data,4)["ok"])
        for p in data:
            p["samples"][-5]["cached"] -= 1
            p["samples"][-5]["prompt"] += 1
        with self.assertRaisesRegex(ValueError, "Mixed suffix"):
            warm.compare(data,4)

    def test_reload_is_separate_from_cached_suffixes(self):
        data = simulated(2)
        for p in data:
            p.update(reload=True,batch_widths=True)
            for i in range(2):
                row = p["samples"][i]
                p["samples"].append(dict(row,case="reload",cached=0,prompt=4096+i,lengths=[4096,4097]))
        self.assertTrue(warm.compare(data,2)["ok"])
        data[-1]["samples"][-1]["cached"] = 1
        with self.assertRaises(ValueError):
            warm.compare(data,2)
        data[-1]["samples"][-1]["cached"] = 0
        data[-1]["batch_widths"] = False
        with self.assertRaisesRegex(ValueError, "mode"):
            warm.compare(data,2)

    def test_each_physical_slot_has_three_or_more_peer_patterns(self):
        for slots in (2,4):
            processes=simulated(slots)
            self.assertEqual(len(processes),5)
            self.assertTrue(all(sum(bool(v) for v in p["layout"])==1 for p in processes[1:]))
            result=warm.compare(processes,slots)
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["groups"]),slots*len(warm.CASES))
            self.assertTrue(all(g["variants"]>=3 for g in result["groups"]))
            self.assertEqual(result["scored"],(5*slots-4)*len(warm.CASES))

    def test_cannot_compare_identically_miscounted_inputs(self):
        processes = simulated(4)
        for p in processes:
            p["samples"][0]["prompt"] += 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            warm.compare(processes, 4)

    def test_changed_target_is_a_control_and_others_are_scored(self):
        p=simulated(2)
        p[1]["samples"][0]["top"][0][1] -= .2
        self.assertTrue(warm.compare(p,2)["ok"])
        q=deepcopy(p)
        q[1]["samples"][1]["top"][0][1] -= .00011
        self.assertFalse(warm.compare(q,2)["ok"])
        p[1]["samples"][1]["top"][5][0] += 1
        self.assertFalse(warm.compare(p,2)["ok"])

    def test_incomplete_or_unmatched_placements_are_invalid(self):
        p=simulated(4)
        for change in [
            lambda t:t.pop(),
            lambda t:t[1].update(complete=False),
            lambda t:t[1].update(restores=0),
            lambda t:t[1].update(restored_slots=[1,2,3]),
            lambda t:t[2]["samples"].pop(),
            lambda t:t[3]["samples"][1].update(input="wrong"),
            lambda t:t[4]["samples"][3].update(input=t[0]["samples"][3]["input"]),
            lambda t:t[4]["samples"][0]["top"][0].__setitem__(1,math.nan),
            lambda t:t[3]["samples"][2].update(cached=0),
            lambda t:t[4]["samples"][1].update(lengths=[1,2,3,5]),
        ]:
            data=deepcopy(p)
            change(data)
            with self.assertRaises(ValueError):
                warm.compare(data,4)

    def test_restore_evidence_is_per_slot(self):
        log='0.1 I slot  operator (): id  1 | task 45 | restored context checkpoint (n_past=99)\n'
        log+='0.2 I slot operator (): id 0 | task 54 | keeping restored checkpoint at 42\n'
        self.assertEqual(warm.restored_slots(log+log),[1,1])
