import unittest
from decimal import Decimal
from io import StringIO

from compare_models import DATA, exceptions, read_scores, summary

SOURCE = DATA.read_text(encoding="utf-8")
RUNS = read_scores(StringIO(SOURCE))


class ComparisonTest(unittest.TestCase):
    def test_all_runs(self):
        self.assertEqual(len(RUNS), 12)
        self.assertEqual(sum(map(len, RUNS.values())), 60)

    def test_paired_values(self):
        self.assertEqual(
            RUNS["segformer_b2", "44"]["clinicdb"],
            (Decimal("0.9045"), Decimal("0.8469")),
        )

    def test_macro_and_ranges(self):
        base, small, gap, base_span, small_span = summary(RUNS, "fpn_pvtv2b2")
        self.assertEqual(base, Decimal("0.85056"))
        self.assertEqual(round(small, 5), Decimal("0.81211"))
        self.assertEqual(round(gap, 5), Decimal("0.03845"))
        self.assertEqual(
            (base_span, small_span), (Decimal("0.00472"), Decimal("0.00644"))
        )

    def test_one_set(self):
        self.assertEqual(summary(RUNS, "unet_r34", ("etis",))[0], Decimal("0.6586"))

    def test_exceptions(self):
        self.assertEqual(
            [(m, s, d, b - a) for m, s, d, a, b in exceptions(RUNS)],
            [
                ("unet_r34", "43", "colondb", Decimal("0.0023")),
                ("xattn", "43", "colondb", Decimal("0.0065")),
            ],
        )

    def test_row_order_independent(self):
        header, *body = SOURCE.splitlines()
        self.assertEqual(read_scores([header, *reversed(body)]), RUNS)

    def test_reject_duplicate_or_incomplete(self):
        lines = SOURCE.splitlines()
        for rows in (lines[:-1], [*lines, lines[-1]], lines[1:]):
            with self.assertRaises(ValueError):
                read_scores(rows)

    def test_reject_invalid_score(self):
        for bad in ("", "NaN", "Inf", "-0.1", "1.01"):
            with self.assertRaises(ValueError):
                read_scores(StringIO(SOURCE.replace("0.9045", bad)))
