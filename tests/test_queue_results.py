"""Check both directions of the result queue experiment without a GPU."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel/queue"
driver = runpy.run_path(str(ROOT/"summarize.py"))
EXPECTED = {
    "8": {
        "held2": [406.253, 0],
        "round1": [8.616, 0],
        "round4": [45.499, 46.875],
        "burst4": [15.453, 15.625],
        "round16": [49.488, 78.125],
        "burst16": [14.28, 46.875],
        "same16": [132.196, 523.438],
    },
    "16": {
        "held2": [409.401, 0],
        "round1": [10.785, 15.625],
        "round4": [48.209, 31.25],
        "burst4": [14.38, 31.25],
        "round16": [45.855, 46.875],
        "burst16": [12.322, 39.062],
        "same16": [136.656, 539.062],
    },
    "old": {
        "held2": [410.849, 398.438],
        "round1": [7.087, 7.812],
        "round4": [43.336, 85.938],
        "burst4": [15.245, 31.25],
        "round16": [146.444, 593.75],
        "burst16": [21.794, 117.188],
        "same16": [149.742, 804.688],
    },
    "plain": {
        "held2": [407.962, 0],
        "round1": [6.41, 15.625],
        "round4": [41.388, 78.125],
        "burst4": [15.685, 46.875],
        "round16": [125.942, 484.375],
        "burst16": [20.43, 78.125],
        "same16": [128.657, 578.125],
    },
}


STRIDES = {
    "locked16": {
        "held2": [408.379, 0],
        "round1": [12.184, 7.812],
        "round4": [46.847, 46.875],
        "burst4": [15.004, 31.25],
        "round16": [46.94, 46.875],
        "burst16": [12.766, 62.5],
        "by16x16": [131.029, 460.938],
        "by17x16": [51.982, 46.875],
    },
    "open16": {
        "held2": [411.364, 0],
        "round1": [14.113, 15.625],
        "round4": [47.701, 46.875],
        "burst4": [14.854, 15.625],
        "round16": [46.341, 39.062],
        "burst16": [11.361, 31.25],
        "by16x16": [98.406, 351.562],
        "by17x16": [51.63, 31.25],
    },
    "locked17": {
        "held2": [406.127, 0],
        "round1": [12.774, 7.812],
        "round4": [48.922, 46.875],
        "burst4": [14.878, 15.625],
        "round16": [46.011, 54.688],
        "burst16": [11.943, 46.875],
        "by16x16": [48.014, 39.062],
        "by17x16": [120.81, 445.312],
    },
    "open17": {
        "held2": [404.879, 0],
        "round1": [7.901, 0],
        "round4": [49.032, 46.875],
        "burst4": [15.099, 31.25],
        "round16": [47.066, 46.875],
        "burst16": [12.072, 46.875],
        "by16x16": [49.52, 46.875],
        "by17x16": [100.793, 312.5],
    },
}


class ResultQueue(unittest.TestCase):
    def test_loopback_clients_against_echo(self):
        echo = runpy.run_path(str(ROOT/"loopback.py"))
        d = json.loads((ROOT/"loopback.json").read_bytes())
        self.assertTrue(d["complete"])
        self.assertEqual(echo["verify"](d), d["summary"])
        self.assertEqual(d["summary"], {"2-urllib":[164,328,328,0],"2-fresh":[164,328,328,0],"2-reuse":[164,8,328,0],"4-urllib":[150,603,603,1],"4-fresh":[164,656,656,0],"4-reuse":[164,16,656,0]})
        later = json.loads((ROOT/"connected.json").read_bytes())
        self.assertTrue(later["complete"] and later["recover"])
        self.assertEqual(echo["verify"](later), later["summary"])
        self.assertEqual(later["summary"], {"2-urllib":[164,328,328,0],"2-fresh":[164,328,328,0],"2-reuse":[164,8,328,0],"4-urllib":[164,656,656,0],"4-fresh":[164,656,656,0],"4-reuse":[164,16,656,0]})
        self.assertEqual(sum(x["retries"] for x in later["cases"]), 0)
        later["cases"][0]["retries"] = -1
        with self.assertRaisesRegex(ValueError, "retry"):
            echo["verify"](later)
        d["cases"][0]["posts"] = -1
        with self.assertRaisesRegex(ValueError, "request count"):
            echo["verify"](d)

    def test_published_cpu_and_elapsed(self):
        self.assertEqual(driver["report"](), EXPECTED)

    def test_strides(self):
        self.assertEqual(driver["strides"](), STRIDES)

    def test_preserve_slot_orders_and_failures(self):
        d = json.loads((ROOT/"timings.json").read_bytes())
        d["trials"][1], d["trials"][2] = d["trials"][2], d["trials"][1]
        with self.assertRaisesRegex(ValueError, "order"):
            driver["summarize"](d)
        d["trials"][1], d["trials"][2] = d["trials"][2], d["trials"][1]
        d["trials"][1]["data"]["burst4"][0] = -1
        with self.assertRaisesRegex(ValueError, "timing"):
            driver["summarize"](d)
