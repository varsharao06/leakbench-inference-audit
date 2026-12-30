import unittest

from blur_by_dataset import compare, pooled_bounds
from review import load, totals


class BlurAuditTests(unittest.TestCase):
    def setUp(self):
        self.blur = load()["blur"]
        self.rows = self.blur["conditions"]

    def test_all_conditions_reconcile(self):
        reports = compare(self.blur)
        self.assertEqual(len(reports), 10)
        self.assertNotIn("sharp", reports)
        for key, changes in reports.items():
            self.assertEqual(len(changes), 5)
            self.assertEqual(sum(c.blurred for c in changes), totals(self.rows[key])[0])
            self.assertEqual(sum(c.sharp for c in changes), 691)

    def test_level_15_breakdown(self):
        changes = compare(self.blur)["defocus_L15"]
        biggest = max(changes, key=lambda c: c.drop_points)
        self.assertEqual((biggest.dataset, biggest.net_drop), ("ETIS", 102))
        self.assertAlmostEqual(biggest.drop_points, 52.04, places=2)
        self.assertEqual(biggest.lost_bounds, (102, 149))
        self.assertEqual(pooled_bounds(changes), (249, 356))

    def test_high_blur_split_constraints(self):
        changes = compare(self.blur)["defocus_L31"]
        self.assertEqual(pooled_bounds(changes), (532, 611))

    def test_constant_perfect_split(self):
        changes = compare(self.blur)["linear_L5"]
        clinic = next(c for c in changes if c.dataset == "CVC-ClinicDB")
        self.assertEqual(clinic.lost_bounds, (0, 0))

    def test_missing_split(self):
        del self.rows["defocus_L15"]["test_etis"]
        with self.assertRaisesRegex(ValueError, "split list"):
            compare(self.blur)

    def test_shifted_denominator(self):
        self.rows["linear_L9"]["test_colondb"]["n"] -= 1
        with self.assertRaisesRegex(ValueError, "changed size"):
            compare(self.blur)

    def test_wrong_frame_total(self):
        self.blur["n_pos"] += 1
        with self.assertRaisesRegex(ValueError, "Frame totals"):
            compare(self.blur)

    def test_inconsistent_false_alarm_rate(self):
        self.rows["sharp"]["_fa_neg_polypgen"] = self.rows["defocus_L31"][
            "_fa_neg_polypgen"
        ]
        with self.assertRaisesRegex(ValueError, "False alarm"):
            compare(self.blur)
