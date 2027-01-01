"""Recheck the release evidence and both distribution layouts offline."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/rc6"
tools = runpy.run_path(str(DATA/"audit.py"))


def record():
    return json.loads((DATA/"rc6-health2.json").read_bytes())


class Archive(unittest.TestCase):
    def test_archived_measurements(self):
        summary = tools["audit"]()
        self.assertEqual(json.loads(json.dumps(summary)), {"1.0.2":{"records":30,"processes":30,"sampled":30,"retries":1,"retry_ms":1023.01,"startup":1,"workload":0,"workload_ms":0,"unassigned":0,"min_free":[889,"rc6-daily-suite1-r.json"],"peak":[16758337536,"rc6-daily-single60.json"]},"1.1.0-rc.4":{"records":54,"processes":54,"sampled":54,"retries":29,"retry_ms":29607.24,"startup":28,"workload":1,"workload_ms":1005.335,"unassigned":0,"min_free":[473,"rc6-base4-suite4.json"],"peak":[16731480064,"rc6-base4-suite4.json"]},"1.1.0-rc.5":{"records":22,"processes":22,"sampled":22,"retries":18,"retry_ms":18410.351,"startup":18,"workload":0,"workload_ms":0,"unassigned":0,"min_free":[674,"rc6-base5-miss-four4.json"],"peak":[16745050112,"rc6-base5-suite4.json"]},"1.1.0-rc.5-cache-b":{"records":18,"processes":18,"sampled":18,"retries":0,"retry_ms":0,"startup":0,"workload":0,"workload_ms":0,"unassigned":0,"min_free":[1372,"pbo-rotate2-normal.json"],"peak":[16718143488,"pbo-desk4-512.json"]},"1.1.0-rc.6":{"records":249,"processes":267,"sampled":237,"retries":123,"retry_ms":125555.018,"startup":119,"workload":1,"workload_ms":1009.292,"unassigned":3,"min_free":[311,"rc6-stagger4.json"],"peak":[16797323264,"rc6-dual60.json"]}})
        self.assertGreater(summary["1.1.0-rc.6"]["processes"], 0)

    def test_wrong_settings(self):
        verify = tools["verify"]
        d = record()
        known = {}
        verify("rc6-health2", d, known)
        for edit in (dict(complete=False), dict(slots=4), dict(target="original"),
                     dict(min_free_mib=255), dict(runtime="1.1.0-rc.5"), dict(ctx=4096)):
            with self.subTest(edit=edit):
                with self.assertRaises(ValueError):
                    verify("rc6-health2", dict(d, **edit), {})
        verify("rc6-health2", dict(d, connect_retries=1, connect_retry_ms=1000), known)
        for update in (dict(connect_retries=True, connect_retry_ms=1), dict(connect_retries=2),
                       dict(connect_retry_ms=0), dict(connect_retries=1, connect_retry_ms=float("nan")),
                       dict(connect_retries=1, connect_retry_ms=-1)):
            with self.assertRaisesRegex(ValueError, "retry"):
                verify("rc6-health2", dict(d, **update), {})
        both = dict(d, connect_retries=2, connect_retry_ms=2000)
        verify("rc6-health2", dict(both, startup_connect_retries=1, startup_connect_retry_ms=1000), known)
        for n, ms in ((3, 1000), (0, 1000), (1, 2001), (2, 1000), (True, 1000)):
            with self.assertRaisesRegex(ValueError, "startup retry"):
                verify("rc6-health2", dict(both, startup_connect_retries=n, startup_connect_retry_ms=ms), {})
        for row in tools["audit"]().values():
            self.assertEqual(row["retries"], row["startup"] + row["workload"] + row["unassigned"])
        changed = deepcopy(d)
        changed["files"]["llama-server.exe"] = "0"*64
        with self.assertRaises(ValueError):
            verify("rc6-health2", changed, known)

    def test_zip_and_directory_checks(self):
        check = tools["check_build"]
        info = record()
        data = {name: name.encode() for name in info["files"]}
        info["files"] = {name: hashlib.sha256(b).hexdigest() for name, b in data.items()}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root/"runtime"
            directory.mkdir()
            (root/"VERSION").write_text(info["runtime"])
            archive = root/"test.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("coder393-engine-arc-b390/VERSION", info["runtime"])
                for name, b in data.items():
                    (directory/name).write_bytes(b)
                    z.writestr("coder393-engine-arc-b390/runtime/"+name, b)
            for path in (archive, directory):
                self.assertEqual(check(path, info), 9)
            with ZipFile(archive, "a") as z:
                z.writestr("coder393-engine-arc-b390/runtime/other.dll", b"extra")
            (directory/"llama.dll").write_bytes(b"other")
            for path in (archive, directory):
                with self.assertRaises(ValueError):
                    check(path, info)
