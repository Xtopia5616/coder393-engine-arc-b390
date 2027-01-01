"""Check the batch schedule, ranking controls and strict peer comparisons offline."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import batch_probe as probe
from scripts.warm_peers import fingerprint


def example(slots=2, rounds=1, change_slot=None):
    lengths = [0]*slots
    cases = []
    for t, width, sizes in probe.plan(slots, rounds):
        rows = []
        for i, n in enumerate(sizes):
            rows.append(dict(slot=i, n=1, prompt=n, cached=lengths[i], pp=1.0, decode=0.0,
                             accepted=0, proposed=0, input=fingerprint([i, lengths[i], int(i == change_slot)]),
                             output=fingerprint([20]), top=[[20+j, -2.0-j] for j in range(6)]))
            lengths[i] += n
        cases.append(dict(turn=t, width=width, ms=(9000 if t < 0 else width), rows=rows))
    return dict(complete=True, target="spellbreak", runtime="test", files={}, checkpoints=0, rounds=rounds,
                slots=slots, ctx=131072//slots, keep_idle=False, no_batch_gemm=False, change_slot=change_slot,
                dispatch=dict(batch_gemm=[], saves=10, restores=10, retained=0), cases=cases)


class BatchProbeTest(unittest.TestCase):
    def test_connection_counters(self):
        d = example()
        d.update(separate=True, http_mode="reuse", socket_calls=[len(d["cases"])-1]*2)
        self.assertEqual(probe.compare([d])[0]["http_mode"], "reuse")
        for flags in [dict(separate=False), dict(socket_calls=None), dict(http_mode="bad"), dict(socket_calls=[21]),
                      dict(socket_calls=[21, 22]), dict(socket_calls=[20.0, 20])]:
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "connection counts"):
                probe.compare([dict(d, **flags)])

    def test_reused_connections_fail_if_a_socket_changes(self):
        from io import BytesIO
        from unittest.mock import Mock
        def reply():
            body = BytesIO(b'{"ok": true}')
            body.status = 200
            return body

        clients = [Mock(), Mock()]
        for c in clients:
            c.getresponse.side_effect = reply
        with patch.object(probe, "HTTPConnection", side_effect=clients):
            pool = probe.Connections(8093, 2)
            try:
                for _ in range(2):
                    self.assertEqual(pool.together([{}, {}]), [{"ok": True}]*2)
                self.assertEqual(pool.calls, [2, 2])
                clients[0].sock = object()
                with self.assertRaisesRegex(ValueError, "connection change"):
                    pool.together([{}, {}])
                self.assertEqual(clients[0].request.call_count, 2)
            finally:
                pool.close()
        for c in clients:
            c.close.assert_called_once_with()

    def test_fresh_connections_are_closed_once_per_reply(self):
        from io import BytesIO
        from unittest.mock import Mock
        def reply():
            body = BytesIO(b"{}")
            body.status = 200
            return body

        conn = Mock()
        conn.getresponse.side_effect = reply
        with patch.object(probe, "HTTPConnection", return_value=conn):
            pool = probe.Connections(8093, 1, reuse=False)
            try:
                for _ in range(2):
                    conn.sock = object()
                    pool.together([{}])
                self.assertEqual(pool.calls, [2])
                self.assertEqual(conn.close.call_count, 2)
                with self.assertRaisesRegex(ValueError, "connection change"):
                    pool.together([{}])
            finally:
                pool.close()

    def test_require_separate_clients(self):
        from argparse import Namespace
        for reuse in [True, False]:
            with self.assertRaisesRegex(ValueError, "requires --separate"):
                probe.execute(Namespace(reuse_connection=reuse, fresh_connection=not reuse, separate=False))

    def test_plan_fits_local_attention_window(self):
        for slots in (2, 4):
            initial, *rows = probe.plan(slots, 11)
            lengths = initial[-1].copy()
            for turn in range(-1, 11):
                group = [b for b in rows if b[0] == turn]
                self.assertCountEqual([w for _, w, _ in group], probe.WIDTHS)
                for _, width, sizes in group:
                    self.assertEqual(sum(sizes), width)
                    self.assertLessEqual(max(sizes)-min(sizes), 1)
                    lengths = [a+b for a, b in zip(lengths, sizes, strict=True)]
            self.assertLessEqual(max(lengths), 2048)
        for start in (4096, 8192):
            first, *rest = probe.plan(4, 1, start)
            self.assertEqual(first[-1], [start + 11*i for i in range(4)])
            self.assertEqual(len(rest), len(probe.WIDTHS)*2)
            with self.assertRaises(ValueError):
                list(probe.plan(4, 1, start+1))
        for params in ((2, 0), (2, 12), (4, True), (3, 2)):
            with self.assertRaises(ValueError):
                list(probe.plan(*params))

    def test_warmup_results_are_checked_but_not_timed(self):
        ref = example()
        test = deepcopy(ref)
        test["cases"][3]["rows"][0]["top"][0][1] = -2.5
        report = probe.compare([ref, test])[1]
        self.assertEqual((report["narrow_ms"], report["wide_ms"], report["control_ms"]), (15, 26, 20.5))
        self.assertEqual((report["same_slot"], report["same_first"], report["same_top6"]), (42, 42, 41))
        self.assertEqual(report["medians_ms"], {w: w for w in probe.WIDTHS})

    def test_incomplete_or_mixed_run_cannot_pass(self):
        ref = example(4)
        for key, val in [("complete", False), ("target", "original"), ("ctx", 65536),
                         ("rounds", 3), ("checkpoints", 6), ("keep_idle", True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.compare([ref, dict(ref, **{key: val})])
        for key, val in [("cached", 0), ("prompt", 200), ("slot", 1), ("slot", False),
                         ("top", []), ("input", fingerprint([999])), ("n", 2)]:
            trial = deepcopy(ref)
            trial["cases"][-1]["rows"][0][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.compare([ref, trial])

    def test_observed_kernel_and_cache_switches_must_agree(self):
        trial = example()
        tr = trial["dispatch"]
        tr["batch_gemm"] = ["b390_cmi8_32", "b390_q3k_cmi8_16"]
        probe.compare([trial])
        for key in ("no_batch_gemm", "dense_kv"):
            with self.assertRaises(ValueError):
                probe.compare([dict(trial, **{key: True})])
        tr["retained"] = 1
        with self.assertRaises(ValueError):
            probe.compare([dict(trial, no_queue_reuse=True)])
        tr["batch_gemm"].append("unknown")
        with self.assertRaises(ValueError):
            probe.compare([trial])

    def test_require_identical_physical_layout_for_peer_control(self):
        ref, alt = example(4), example(4, change_slot=3)
        # Only the original rows count, including initial input and warmup.
        alt["cases"][-1]["rows"][3]["top"][0][1] -= .1
        self.assertEqual(probe.compare_peers([ref, alt]),
                         [dict(changed=3, rows=63, same_top6=63, same_first=63)])
        with self.assertRaises(ValueError):
            probe.compare([ref, alt])
        with self.assertRaises(ValueError):
            probe.compare_peers([ref, dict(alt, files={"library": "different"})])
        with self.assertRaises(ValueError):
            probe.compare_peers([ref, dict(alt, change_slot=0)])
        a, b, *_ = alt["cases"][0]["rows"]
        a["slot"], b["slot"] = b["slot"], a["slot"]
        with self.assertRaisesRegex(ValueError, "Physical slot"):
            probe.compare_peers([ref, alt])

    def test_native_array_needs_one_ranked_result_per_input(self):
        replies = [dict(index=1, id_slot=0), dict(index=0, id_slot=1)]
        with patch.object(probe, "post", return_value=replies) as api:
            with self.assertRaisesRegex(ValueError, "ranking"):
                probe.sample("local", [[10], [11]])
            q = api.call_args.args[2]
            self.assertNotIn("id_slot", q)
            self.assertEqual((q["prompt"], q["n_probs"]), ([[10], [11]], 6))
            for r in replies:
                r["completion_probabilities"] = [{}]
            with patch.object(probe.resident, "result", side_effect=lambda req, _: req):
                ms, rows = probe.sample("local", [[10], [11]])
                self.assertGreaterEqual(ms, 0)
                self.assertEqual([(r["id_slot"], r["prompt"]) for r in rows], [(1, [10]), (0, [11])])
