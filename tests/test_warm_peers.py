"""Controls for the restored history comparison. No model needed."""
from copy import deepcopy
import math
import unittest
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
