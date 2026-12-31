"""Check the saved measurements and rejection of incomplete comparisons."""

import json
import unittest

from precision_audit import SOURCE, audit, compare


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(SOURCE.read_text(encoding="utf-8"))
        self.models = self.record["timing"]["models"]

    def test_totals(self):
        result = audit()
        self.assertEqual(result["models"], 4)
        self.assertEqual(result["lower_forward_p95"], 3)
        self.assertEqual(result["lower_pipeline_p95"], 2)
        self.assertEqual(result["lower_peak_memory"], 4)
        self.assertEqual(result["reversals"], ["xattn"])

    def test_signed_differences(self):
        expected = {
            "xattn": (-7.13, 5.87, -1.9, -74.1),
            "unet_r34": (4.98, 0.54, -0.5, -63.4),
            "segformer_b2": (-31.05, -76.8, 0.6, -91.4),
            "fpn_pvtv2b2": (-18.03, -1.26, 1.0, -80.7),
        }
        rows = compare(self.record)
        self.assertEqual(rows.keys(), expected.keys())
        for name, values in expected.items():
            d = rows[name]["change"]
            self.assertEqual(
                (
                    d["forward_ms"],
                    d["pipeline_ms"],
                    d["pipeline_fps"],
                    d["forward_mib"],
                ),
                values,
            )

    def test_precision_order_is_irrelevant(self):
        original = compare(self.record)
        for name, runs in self.models.items():
            self.models[name] = dict(reversed(runs.items()))
        self.assertEqual(original, compare(self.record))

    def test_ties_are_neutral(self):
        runs = self.models["xattn"]
        runs["fp16"]["pipeline"] = runs["fp32"]["pipeline"]
        row = compare(self.record)["xattn"]
        self.assertEqual(row["change"]["pipeline_ms"], 0)
        self.assertFalse(row["reversal"])

    def test_missing_precision(self):
        del self.models["unet_r34"]["fp32"]
        with self.assertRaises(ValueError):
            compare(self.record)

    def test_missing_memory(self):
        del self.models["xattn"]["fp16"]["forward"]["peak_vram_mib"]
        with self.assertRaises(ValueError):
            compare(self.record)

    def test_invalid_measurements(self):
        for value in (None, True, "12", -1, 0, float("inf"), float("nan")):
            self.models["segformer_b2"]["fp16"]["pipeline"]["fps"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare(self.record)

    def test_empty_input(self):
        self.models.clear()
        with self.assertRaises(ValueError):
            compare(self.record)


if __name__ == "__main__":
    unittest.main()
