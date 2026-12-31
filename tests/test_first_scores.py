"""The first-token diagnostics must never weaken the graded API requests."""
import json
from unittest import TestCase
from unittest.mock import patch
from scripts import first_scores
from scripts.concurrency import CASES


def response(body, token=17):
    return dict(id_slot=body["id_slot"], truncated=False, content="\n",
                timings=dict(cache_n=42, prompt_n=11, predicted_n=1),
                completion_probabilities=[dict(id=token, top_logprobs=[
                    dict(id=i+17, logprob=-0.15-i*0.01) for i in range(6)])])


class FirstTokenTests(TestCase):
    def test_slot_permutations_both_arrivals_and_no_change_to_graded_requests(self):
        prior = json.dumps(CASES, sort_keys=True)
        for n, group in [(1,"long"), (2,"long"), (2,"edit")]:
            with (patch.object(first_scores,"post",side_effect=lambda base, path, body:response(body)) as single,
                  patch.object(first_scores,"together",side_effect=lambda base, batch:list(map(response,batch))) as both):
                result = first_scores.probe("loopback", n, CASES, 2, group)
                batches = result["batches"]
                pairs = 2 if group=="long" else 1
                self.assertEqual(len(batches),2*n*n*pairs)
                self.assertEqual(both.call_count,(n-1)*2*n*pairs)
                self.assertEqual(single.call_count,4*n*pairs)
                slots = {tuple(r["slot"] for r in b["rows"]) for b in batches}
                self.assertEqual(slots,{(0,1),(1,0)} if n==2 else {(0,0)})
                self.assertEqual({b["mode"] for b in batches}, {"serial","together"} if n==2 else {"serial"})
                for _, args, _ in single.mock_calls:
                    req = args[-1]
                    self.assertEqual(req["n_predict"],1)
                    self.assertEqual(req["cache_prompt"],group=="long")
                self.assertTrue(all(r["newline"] and len(r["top"])==6 for b in batches for r in b["rows"]))
                self.assertNotIn("content",json.dumps(result))
        self.assertEqual(json.dumps(CASES, sort_keys=True),prior)

    def test_reject_wrong_slot_invalid_greedy_choice_or_invalid_scores(self):
        req = dict(id_slot=0,prompt="fixture")
        for changes in (dict(truncated=True),dict(id_slot=1),dict(completion_probabilities=[])):
            with self.assertRaises(ValueError):
                first_scores.sample("fixture",req,{**response(req),**changes})
        with self.assertRaises(ValueError):
            first_scores.sample("fixture",req,response(req,token=1))
        row = response(req)
        row["completion_probabilities"][0]["top_logprobs"][1]["logprob"] = float("nan")
        with self.assertRaises(ValueError):
            first_scores.sample("fixture",req,row)
