"""Check paired B390 dispatch durations without loading model weights."""
import json
from pathlib import Path
import runpy
import unittest

BASE = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
scores = runpy.run_path(str(BASE/"gemm/compare_shaders.py"))["scores"]


def q4():
    return json.loads((BASE/"gemm/q4k.json").read_bytes())


def attention():
    return json.loads((BASE/"decode-probes/split.json").read_bytes())


class Shaders(unittest.TestCase):
    def test_spirv_representation(self):
        parse = runpy.run_path(str(BASE / "gemm/hash_spirv.py"))["modules"]
        header = (b"static const uint32_t spv_a[5] = {0x07230203u,0x00010600u,"
                  b"0x00000000u,0x00000001u,0x00000000u};")
        expected = parse(header)["spv_a"]
        spaced = header.replace(b",", b", \n    ").replace(b"};", b",\n};")
        self.assertEqual(parse(spaced)["spv_a"], expected)
        self.assertNotEqual(parse(spaced.replace(b"00000001", b"00000002"))["spv_a"], expected)
        for raw in (b"", header*2, header.replace(b"[5]", b"[7]"),
                    header.replace(b"0x07", b"0x17"), header.replace(b"0x00", b"0xX0")):
            with self.assertRaises(ValueError):
                parse(raw)

    def test_q4(self):
        d = q4()
        self.assertEqual(scores(d), {
            "q4_16_16_8_pitch": (240, -43.2, 19),
            "q4_16_32_8_plain": (240, -7.06, 43),
            "q4_16_32_8_unrollpitch": (240, -6.27, 47),
            "q4_16_64_8_pair": (240, -2.63, 82),
            "q4_16_128_8_unroll": (240, -2.38, 91),
            "q4_32_32_8_plain": (360, 1.96, 217),
            "q4_32_32_8_unroll": (360, 6.67, 284),
            "q4_32_64_8_plain": (360, 10.44, 313),
            "q4_32_64_8_pair": (360, 9.99, 317),
            "q4_32_64_8_unroll": (360, 10.99, 326),
            "q4_32_64_16_pair": (360, 0.91, 202),
        })
        self.assertEqual(scores(d, "weights"), {
            "q4_16_16_8_pitch": (240, -42.8, 14),
            "q4_16_32_8_plain": (240, -4.08, 62),
            "q4_16_32_8_unrollpitch": (240, -3.28, 75),
            "q4_16_64_8_pair": (240, -2.85, 86),
            "q4_16_128_8_unroll": (240, -1.19, 101),
            "q4_32_32_8_plain": (360, -0.56, 170),
            "q4_32_32_8_unroll": (360, 2.67, 249),
            "q4_32_64_8_plain": (360, 5.49, 291),
            "q4_32_64_8_pair": (360, 4.61, 271),
            "q4_32_64_8_unroll": (360, 6.73, 307),
            "q4_32_64_16_pair": (360, 0.63, 198),
        })

    def test_split(self):
        d = attention()
        self.assertEqual(scores(d, include=lambda dims: dims[-1] == 0), {
            "split010": (168, -0.51, 76),
            "split100": (168, 0.51, 89),
            "split110": (168, 0.36, 88),
            "split001": (168, 5.05, 118),
            "split011": (168, 1.64, 101),
            "split101": (168, 6.08, 134),
            "split111": (168, 5.7, 125),
            "split002": (168, 22.97, 125),
            "split012": (168, 21.89, 119),
            "split102": (168, 25.26, 123),
            "split112": (168, 24.89, 123),
        })
        self.assertEqual(scores(d, include=lambda dims: dims[-1] != 0), {
            "split010": (48, -0.61, 21),
            "split100": (48, 0.23, 24),
            "split110": (48, 0.47, 29),
            "split001": (48, -1, 22),
            "split011": (48, -2.37, 17),
            "split101": (48, -0.46, 24),
            "split111": (48, 0.53, 25),
            "split002": (48, 6.63, 32),
            "split012": (48, 2.78, 32),
            "split102": (48, 7.95, 34),
            "split112": (48, 6.96, 32),
        })

    def test_extended_split(self):
        d = json.loads((BASE / "decode-probes/long-mask.json").read_bytes())
        self.assertEqual(d["plan_tiles"], 96)
        self.assertEqual(scores(d, include=lambda s: not s[-1] and s[1] <= 49152), {
            "split1000": (96, 28.97, 92),
            "split1100": (96, 29.05, 89),
            "split0000": (96, 27.62, 93),
            "split1010": (96, 29.56, 94),
            "split0110": (96, 25.2, 91),
            "split1110": (96, 30.34, 93),
            "split1001": (96, 32.81, 92),
            "split1101": (96, 38.53, 95),
            "split1011": (96, 32.96, 93),
            "split1111": (96, 38.22, 95),
            "split0011": (96, 33.26, 93),
        })
        self.assertEqual(scores(d, include=lambda s: not s[-1] and s[1] > 49152), {
            "split1000": (72, 40.38, 72),
            "split1100": (72, 41.06, 72),
            "split0000": (72, 40.9, 72),
            "split1010": (72, 41.64, 72),
            "split0110": (72, 38.25, 72),
            "split1110": (72, 39.57, 72),
            "split1001": (72, 44.96, 72),
            "split1101": (72, 48.9, 72),
            "split1011": (72, 44.64, 72),
            "split1111": (72, 48.43, 72),
            "split0011": (72, 44.8, 72),
        })
        self.assertEqual(scores(d, include=lambda s: s[-1] != 0), {
            "split1000": (48, 18.67, 37),
            "split1100": (48, 21.06, 37),
            "split0000": (48, 15.47, 36),
            "split1010": (48, 20.9, 36),
            "split0110": (48, 13.44, 36),
            "split1110": (48, 20.95, 35),
            "split1001": (48, 17.92, 35),
            "split1101": (48, 21.55, 37),
            "split1011": (48, 19.18, 37),
            "split1111": (48, 23.34, 40),
            "split0011": (48, 17.59, 38),
        })

    def test_invalid_samples(self):
        for key in ("duration", "order", "pass", "duplicate", "missing", "label"):
            with self.subTest(error=key):
                d = q4()
                group = d["runs"][0]["shapes"]
                b = group[0]
                if key == "duration":
                    b["us"][0][0] = float("nan")
                elif key == "order":
                    b["order"][0] = b["order"][1]
                elif key == "pass":
                    d["runs"].pop()
                elif key == "duplicate":
                    group[0] = group[1]
                elif key == "missing":
                    b["us"][1].pop()
                else:
                    b["labels"].reverse()
                with self.assertRaises(ValueError):
                    scores(d)
