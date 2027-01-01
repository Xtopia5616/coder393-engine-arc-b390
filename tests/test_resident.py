"""Validate history comparisons without a running service or model."""
from copy import deepcopy
import unittest

from scripts.resident import (compare, compare_replays, fingerprint, phase_request, replay_schedule,
                              request, result, schedule, summarize)


def sample(slots=2, *, grouped=False):
    cases = []
    sizes = [4096+11*i for i in range(slots)]
    for group, turn, order in schedule(slots,1,grouped):
        rows = []
        for slot in order:
            if group.startswith("width-"):
                prompt = int(group.split("-")[1])
                sizes[slot] += prompt
            else:
                prompt = sizes[slot] if group=="initial" else 1
            predict = 64 if group in ("single","all") else 1
            packet = request(slot,[slot]*sizes[slot],predict)
            timings = dict(predicted_n=predict,cache_n=sizes[slot]-prompt,prompt_n=prompt,
                           prompt_ms=80,predicted_ms=predict*10)
            scores = [dict(id=100-i,logprob=-i) for i in range(6)]
            reply = dict(id_slot=slot,timings=timings,tokens=[100]*predict,
                         completion_probabilities=[dict(id=100,top_logprobs=scores)])
            rows.append(result(packet,reply))
        cases.append(dict(group=group,turn=turn,ms=5000 if turn==-1 else 800,rows=rows))
    return dict(complete=True,rounds=1,target="model",runtime="mock",slots=slots,ctx=131072//slots,
                layout="normal",length=4096,cases=cases,batch_widths=grouped)


class ResidentTests(unittest.TestCase):
    def test_fixed_suffixes_can_be_submitted_together(self):
        data = sample(4, grouped=True)
        self.assertEqual([len(case["rows"]) for case in data["cases"][4:9]], [4]*5)
        self.assertEqual(compare([data])[0]["fixed"], 20)
        with self.assertRaisesRegex(ValueError, "Submission mode"):
            compare([data,sample(4)])
        data["cases"][4]["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Schedule"):
            compare([data])

    @staticmethod
    def replay():
        data = sample()
        fresh = [b["rows"][0] for b in data["cases"] if b["group"]=="initial"]
        resumed = data["cases"][-1]["rows"]
        data.update(active=[1,2], cases=[])
        for group, turn, order in replay_schedule(2, 1, [1,2]):
            rows = []
            for i in order:
                row = (fresh if group == "cold" else resumed)[i].copy()
                row["input"] = fingerprint([turn+1, len(order), i])
                if group == "resume":
                    row.update(prompt=4, cached=4096+11*i-4)
                rows.append(row)
            ms = 8000 if turn < 0 else (600 if group == "cold" else 200)
            data["cases"].append(dict(group=group, turn=turn, ms=ms, rows=rows))
        return data

    def test_replays_cover_short_prompts_and_nearly_full_dual_contexts(self):
        for length in (1024, 61440):
            d = self.replay()
            d["length"] = length
            for item in d["cases"]:
                for r in item["rows"]:
                    field = "cached" if item["group"] == "resume" else "prompt"
                    r[field] += length - 4096
            one, both = compare_replays([d])
            self.assertEqual((one["prompt_tokens"], both["prompt_tokens"]), (length, 2*length+11))
            self.assertEqual((one["max_recomputed"], both["max_recomputed"]), (4, 4))
        with self.assertRaisesRegex(ValueError, "Unexpected workload"):
            compare_replays([dict(d, slots=4, ctx=32768)])

    def test_short_single_slot_bypass_reports_full_recomputation_not_a_cache_hit(self):
        d = self.replay()
        d.update(length=1024, slots=1, ctx=131072, active=[1])
        d["cases"] = [b for b in d["cases"] if len(b["rows"]) == 1]
        for batch in d["cases"]:
            batch["rows"][0].update(cached=0, prompt=1024)
        row, = compare_replays([d])
        self.assertEqual((row["max_recomputed"], row["full_replays"], row["generated"]), (1024, 1, 1))
        for other in (dict(d, slots=2, ctx=65536), dict(d, cache_miss=True)):
            with self.assertRaisesRegex(ValueError, "Lost prompt"):
                compare_replays([other])
        d["cases"][-1]["rows"][0].update(cached=1, prompt=1023)
        with self.assertRaisesRegex(ValueError, "Lost prompt"):
            compare_replays([d])
        d["cases"][-1]["rows"][0].update(cached=1023, prompt=1)
        self.assertEqual(compare_replays([d])[0]["full_replays"], 0)

    def test_replay_pairs_cold_and_resume_per_width(self):
        first = self.replay()
        other = deepcopy(first)
        other.update(compact_prefill=True, cold_tail=False)
        other["cases"][-1]["rows"][0]["output"] = fingerprint([11]*64)
        a,b,c,d = compare_replays([first,other])
        self.assertEqual([r["active"] for r in (a,b,c,d)], [1,2,1,2])
        self.assertEqual(d["median_ms"], {"cold":600, "resume":200, "total":800})
        self.assertEqual([r["prompt_tokens"] for r in (a, b, c, d)], [4096, 8203, 4096, 8203])
        self.assertEqual(d["wall_tps"], {"cold_input":13671.67, "resume_output":640})
        self.assertEqual(c["wall_tps"]["resume_output"], 320)
        self.assertTrue(d["compact_prefill"])
        self.assertFalse(d["cold_tail"])
        self.assertEqual(d["max_recomputed"], 4)
        self.assertEqual((b["same_output"], d["same_output"]), (4,3))
        self.assertEqual((d["cold"],d["same_top6"],d["same_first"]), (2,2,2))
        self.assertEqual((d["generated"],d["same_generation"]), (2,1))
        other["cases"][-2]["rows"][0]["top"][1][1] = -1.1
        changed = compare_replays([first,other])[-1]
        self.assertEqual((changed["same_first"],changed["same_top6"]), (2,1))

    def test_cache_miss_keeps_caching_enabled_and_cannot_mix_with_a_bypass(self):
        self.assertFalse(phase_request(0, [15], 1, "cold", False)["cache_prompt"])
        self.assertTrue(phase_request(0, [15], 1, "cold", True)["cache_prompt"])
        for mode in (True, False):
            self.assertTrue(phase_request(0, [15], 64, "resume", mode)["cache_prompt"])
        base = self.replay()
        miss = dict(base, cache_miss=True)
        self.assertFalse(compare_replays([base])[0]["cache_miss"])
        self.assertTrue(all(r["cache_miss"] for r in compare_replays([miss])))
        for pair in ([base, miss], [miss, base], [dict(miss, cache_miss=1)], [base, dict(base, cache_miss=0)]):
            with self.assertRaisesRegex(ValueError, "cold cache settings"):
                compare_replays(pair)
        miss["cases"][-2]["rows"][0]["input"] = miss["cases"][0]["rows"][0]["input"]
        with self.assertRaisesRegex(ValueError, "Reused a cache-miss"):
            compare_replays([miss])

    def test_cache_miss_cli_only_changes_new_replay_trials(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from scripts import resident

        with patch.object(resident, "execute") as execute:
            for switches in (["--out", "demo"], ["--compare", "run.json", "--replay", "1"]):
                with patch("sys.argv", ["resident.py", "--cache-miss", *switches]), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        resident.main()
                    self.assertEqual(error.exception.code, 2)
            execute.assert_not_called()
            for flags in ([], ["--cache-miss"]):
                with patch("sys.argv", ["resident.py", "--out", "demo", "--replay", "1", *flags]):
                    resident.main()
                    self.assertIs(execute.call_args.args[0].cache_miss, bool(flags))

    def test_compare_identifies_reduced_ram_cache_and_prior_default(self):
        for source, render in ((self.replay(), compare_replays), (sample(), compare)):
            rows = render([source, dict(source, cache_ram_mib=512)])
            self.assertEqual(rows[0]["cache_ram_mib"], 1024)
            self.assertEqual(rows[-1]["cache_ram_mib"], 512)
            for value in (False, 512.0, 0, -1):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "budget"):
                    render([dict(source, cache_ram_mib=value)])

    def test_same_active_load_can_be_compared_with_different_slot_budgets(self):
        two = self.replay()
        two["active"] = [1]
        two["cases"] = [b for b in two["cases"] if len(b["rows"]) == 1]
        one = dict(two, slots=1, ctx=131072)
        rows = compare_replays([one, two])
        self.assertEqual([(r["slots"],r["active"]) for r in rows], [(1,1),(2,1)])
        with self.assertRaisesRegex(ValueError, "active widths"):
            list(replay_schedule(1,2,[2]))

    def test_replay_detects_incomplete_requests_and_lost_cache(self):
        for width in ([0], [3], [1,1], []):
            with self.assertRaises(ValueError):
                list(replay_schedule(2,1,width))
        for i, change in ((-2,dict(cached=1,prompt=4095)), (-2,dict(top=[])),
                          (-1,dict(n=63)), (-1,dict(cached=0,prompt=4096)),
                          (-1,dict(input="9"*64)), (-1,dict(decode=float("nan")))):
            data = self.replay()
            data["cases"][i]["rows"][0].update(change)
            with self.assertRaises(ValueError):
                compare_replays([data])
        first = self.replay()
        other = deepcopy(first)
        for batch in other["cases"][-2:]:
            batch["rows"][0]["input"] = fingerprint([1234])
        with self.assertRaisesRegex(ValueError, "hashes"):
            compare_replays([first,other])
        with self.assertRaises(ValueError):
            compare_replays([dict(first, cases=first["cases"][:-1])])

    def test_score_and_free_generation_are_independent_and_exclude_warmup(self):
        for slots in (2,4):
            a = sample(slots)
            b = deepcopy(a)
            b["cases"][slots]["rows"][0]["top"][1][1] = -1.25
            b["cases"][-1]["rows"][0]["output"] = fingerprint([55]*64)
            before, after = compare([a,b])
            self.assertEqual(before["median_ms"]["all"],800)
            self.assertEqual(before["same_initial"],slots)
            self.assertEqual(before["fixed"],5*slots)
            self.assertEqual(before["generated"],2*slots)
            self.assertEqual(after["same_top6"],5*slots-1)
            self.assertEqual(after["same_token"],5*slots)
            self.assertEqual(after["same_output"],2*slots-1)

    def test_reject_incomplete_or_incompatible_trials(self):
        a = sample()
        with self.assertRaises(ValueError):
            compare([a,sample(4)])
        with self.assertRaises(ValueError):
            summarize(dict(a,complete=False))
        with self.assertRaises(ValueError):
            summarize(dict(a,cases=a["cases"][:-1]))
        for idx,change in ((0,dict(input="5"*64)), (0,dict(prompt=4095,cached=1)),
                           (-1,dict(prompt=4137,cached=0))):
            b = deepcopy(a)
            b["cases"][idx]["rows"][0].update(change)
            with self.assertRaises(ValueError):
                compare([a,b])
        for delta in (dict(cached=0),dict(slot=1),dict(prompt=10),dict(n=4),dict(proposed=1,accepted=3),
                      dict(input="a"*64),dict(output="c"*64),dict(pp=float("nan")),dict(top=[])):
            b = deepcopy(a)
            b["cases"][2]["rows"][0].update(delta)
            with self.assertRaises(ValueError):
                compare([a,b])

    def test_checked_response_must_report_full_predicted_tokens_and_the_selected_id(self):
        q = request(1,[33,34],1)
        t = dict(predicted_n=1,cache_n=1,prompt_n=1,prompt_ms=1, predicted_ms=15)
        r = dict(tokens=[2],id_slot=1,timings=t,completion_probabilities=[dict(id=2,top_logprobs=[])])
        for delta in (dict(truncated=True),dict(id_slot=0),dict(tokens=[]),dict(tokens=[1]),
                      dict(timings=dict(t,prompt_n=0))):
            with self.assertRaises(ValueError):
                result(q,dict(r,**delta))
