from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import cache_rotation as rotation
from scripts.warm_peers import fingerprint


def example(edit=0):
    cases = []
    for turn in range(3):
        for group in range(3):
            rows = []
            for i in range(2):
                h = rotation.render([11]*(4096 + 11*i), group, i, turn, edit)
                remaining = max(4, edit) if turn else len(h)
                rows.append(dict(slot=i, n=1, prompt=remaining, cached=len(h)-remaining,
                                 pp=12.0, decode=0.0, accepted=0, proposed=0,
                                 input=fingerprint(h), output=fingerprint([123]),
                                 top=[[123+k, -1.8-k/10] for k in range(6)]))
            cases.append(dict(turn=turn, group=group, ms=100+5*turn, rows=rows))
    return dict(complete=True, target="spellbreak", slots=2, ctx=65536, length=4096, groups=3, rounds=2,
                runtime="test", cache_ram_mib=512, edit_tail=edit, no_cache_trim=False,
                dispatch=dict(prompt_cache=dict(limit_mib=512, peak_mib=483.0),
                              cache_trim=dict(events=2, points=3, bytes=101), cache_evictions=0), cases=cases)


class CacheRotation(unittest.TestCase):
    def test_joint_call_is_unpinned_and_sorted(self):
        records = [{"index": 1, "id_slot": 0}, {"index": 0, "id_slot": 1}]
        queries = [rotation.resident.request(i, [42, i], 1) for i in range(2)]
        with patch.object(rotation, "post", return_value=records) as mock:
            replies = rotation.joint_results("local", queries)
            self.assertEqual([r["id_slot"] for r in replies], [1, 0])
            payload = mock.call_args.args[2]
            self.assertNotIn("id_slot", payload)
            self.assertEqual(payload["prompt"], [[42, 0], [42, 1]])
            self.assertEqual(queries[1]["id_slot"], 1)
            records[0]["index"] = 1
            with self.assertRaises(ValueError):
                rotation.joint_results("local", queries)

    def test_single_neighbor_control(self):
        h = list(range(100))
        plain = rotation.render(h, 0, 0, 0, 0)
        self.assertEqual(plain, rotation.render(h, 0, 0, 0, 0, 1))
        self.assertEqual(rotation.render(h, 0, 0, 0, 0, 0)[25:50], plain[25:50][::-1])
        control = dict(example(), joint=True)
        for b in control["cases"]:
            for r in b["rows"]:
                r["slot"] = 1-r["slot"]
        variant = deepcopy(control)
        variant["change_slot"] = 1
        for b in variant["cases"]:
            b["rows"][1]["input"] = fingerprint([70, b["group"]])
            b["rows"][1]["top"][-1][1] -= 0.5
        self.assertEqual(rotation.compare_peers([control, variant]),
                         [dict(changed=1, rows=6, same_first=6, same_top6=6)])
        variant["cases"][-1]["rows"][0]["top"][-1][1] -= 0.5
        self.assertEqual(rotation.compare_peers([control, variant])[0]["same_top6"], 5)
        for values in ([control], [variant, control], [control, control]):
            with self.assertRaises(ValueError):
                rotation.compare_peers(values)
        for bad in ("index", "geometry", "input", "mode", "layout"):
            wrong = deepcopy(variant)
            row = wrong["cases"][-1]["rows"][1]
            if bad == "index":
                wrong["change_slot"] = 2
            elif bad == "geometry":
                row.update(cached=0, prompt=4107)
            elif bad == "input":
                wrong["change_slot"] = 0
            elif bad == "mode":
                wrong["joint"] = False
            elif bad == "layout":
                row["slot"] = 1
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rotation.compare_peers([control, wrong])

    def test_render_keeps_control_input(self):
        ids = [77]*100
        a = rotation.render(ids, 1, 1, 0, 8)
        b = rotation.render(ids, 1, 1, 1, 8)
        self.assertEqual(ids, [77]*100)
        self.assertEqual([i for i in range(100) if a[i] != b[i]], [92])
        self.assertEqual(len({rotation.render(ids, g, i, 0, 0)[0] for g in range(6) for i in range(4)}), 24)

    def test_replay_and_suffix_edits(self):
        for edit in rotation.EDITS:
            base = example(edit)
            control = deepcopy(base)
            control["dispatch"].pop("cache_trim")
            control["no_cache_trim"] = True
            other = control["cases"][-1]["rows"][0]
            other.update(cached=0, prompt=4096)
            other["top"][5][1] -= 1
            a, b = rotation.compare([base, control])
            self.assertEqual(a["initial_ms"], 300)
            self.assertEqual(a["return_ms"], 322.5)
            self.assertEqual(a["recomputed"], [6*max(edit, 4)]*2)
            self.assertEqual((a["trimmed_points"], b["trimmed_points"]), (3, 0))
            self.assertEqual(a["hits"], [6, 6])
            self.assertEqual(b["hits"], [6, 5])
            self.assertEqual(b["max_prompt"], [max(4, edit), 4096])
            self.assertEqual(b["returns"], dict(rows=12, same_first=12, same_top6=11))

    def test_reject_bad_series(self):
        good = example()
        for bad in ("missing", "order", "slot", "repeated", "changed", "length", "time",
                    "warm", "policy", "pressure", "peak", "badcount", "duplicate"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                d = deepcopy(good)
                b = d["cases"][-1]
                row = b["rows"][0]
                if bad == "missing":
                    d["cases"].pop()
                elif bad == "order":
                    b["group"] = 1
                elif bad == "slot":
                    b["rows"].reverse()
                elif bad == "repeated":
                    for c in d["cases"]:
                        c["rows"][0]["input"] = fingerprint([333])
                elif bad == "changed":
                    row["input"] = fingerprint([77])
                elif bad == "length":
                    row["prompt"] += 1
                elif bad == "time":
                    b["ms"] = float("nan")
                elif bad == "warm":
                    d["cases"][0]["rows"][0].update(cached=10, prompt=4086)
                elif bad == "policy":
                    d["no_cache_trim"] = True
                elif bad == "pressure":
                    d["dispatch"]["cache_trim"]["points"] = 1
                elif bad == "peak":
                    d["dispatch"]["prompt_cache"]["peak_mib"] = 600
                elif bad == "badcount":
                    d["dispatch"]["cache_trim"]["events"] = -1
                elif bad == "duplicate":
                    row["top"][5][0] = 123
                rotation.compare([d])

    def test_reject_different_comparisons_and_invalid_edits(self):
        a = example(64)
        b = deepcopy(a)
        b["cases"][-1]["rows"][1]["input"] = fingerprint([22])
        with self.assertRaises(ValueError):
            rotation.compare([a, b])
        a["cases"][-1]["rows"][1].update(prompt=63, cached=4044)
        with self.assertRaises(ValueError):
            rotation.compare([a])
