"""Anonymized physical placements must correspond to the measured HTTP requests."""
from copy import deepcopy
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel/history"
trace = run_path(str(HERE/"placement.py"))


class Placement(unittest.TestCase):
    def test_server_and_http_rows_match_including_the_warmup(self):
        saved = json.loads((HERE/"mixed-trace.json").read_bytes())
        data = trace["report"]()
        self.assertEqual(len(data), 16)
        for name, groups in data.items():
            self.assertEqual(len(saved[name]), 24)
            self.assertEqual(list(map(len, groups)), [2, 4]*3)
        for name, expected in (("rc6-suite2", [4, 4, 4, 1, 4, 1]),
                               ("rc6-suite2-r", [7, 7, 7, 4, 7, 7])):
            invoice = [b[0] for b in data[name]]
            self.assertEqual({slot for slot, _, _ in invoice}, {0, 1})
            self.assertEqual([n for _, n, _ in invoice], expected)
            self.assertEqual(sum(ok for _, _, ok in invoice), 6 if name.endswith("-r") else 0)
        trial = trace["mixed"]["load"]("suite2")[0]
        for i, value in enumerate((3, 2, 0, -1, 0, -1)):
            broken = deepcopy(saved["rc6-suite2"])
            broken[1][i] = value
            with self.assertRaises(ValueError):
                trace["verify"](trial, broken)

    def test_reverse_input_order_and_same_slot_after_queue(self):
        # Simulate two queued jobs on one slot. Server timestamps come in
        # the opposite order. Keep only placement and timing measurements.
        rows = [dict(name="work-invoice", cached=4373, prompt=4, pp_ms=10.004, n=50, decode_ms=90, ok=True),
                dict(name="work-lock", cached=4416, prompt=7, pp_ms=12.008, n=45, decode_ms=93, ok=False)]
        trial = dict(slots=1, batches=[dict(group="work2", rows=rows, repeat=-1)])
        lines = []
        for i, r in enumerate(reversed(rows)):
            prefix = f"I slot: id  0 | task {i} | "
            lines.extend([prefix+"new prompt, n_ctx_slot = 65536, n_keep = 0, task.n_tokens = "+str(r["cached"]+r["prompt"]),
                          "private material",
                          prefix+f"prompt eval time =  {r['pp_ms']:.2f} ms /  {r['prompt']} tokens",
                          prefix+f"       eval time =  {r['decode_ms']:.2f} ms /  {r['n']} tokens"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"log"
            path.write_text("\n".join(lines), encoding="utf8")
            visits = trace["records"](trial, path)
            self.assertEqual(visits, [[1, 0, 4, 10, 50, 90], [0, 0, 7, 12.01, 45, 93]])
            self.assertEqual(trace["verify"](trial, visits), [])
            path.write_text("\n".join(lines[:-1]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Missing server timings"):
                trace["records"](trial, path)
