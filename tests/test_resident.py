"""Validate history comparisons without a running service or model."""
from copy import deepcopy
import unittest

from scripts.resident import compare, fingerprint, request, result, schedule, summarize


def sample(slots=2):
    cases = []
    sizes = [4096+11*i for i in range(slots)]
    for group, turn, order in schedule(slots,1):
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
                layout="normal",length=4096,cases=cases)


class ResidentTests(unittest.TestCase):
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
