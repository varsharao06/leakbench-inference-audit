import unittest

from benchmark import disk_kernel, linear_kernel, score, stat, time_callable
from review import hits, latency, load, totals

R = load()


class Review(unittest.TestCase):
    def test_conditions(self):
        self.assertEqual(len(R["blur"]["conditions"]), 11)
        for row in R["blur"]["conditions"].values():
            h, n, a, m = totals(row)
            self.assertEqual((n, m), (798, 2000))
            self.assertTrue(0 <= h <= n and 0 <= a <= m)

    def test_sharp(self):
        self.assertEqual(totals(R["blur"]["conditions"]["sharp"]), (691, 798, 77, 2000))

    def test_strongest_blur(self):
        c = R["blur"]["conditions"]
        self.assertEqual(totals(c["linear_L31"]), (266, 798, 19, 2000))
        self.assertEqual(totals(c["defocus_L31"]), (159, 798, 14, 2000))

    def test_rounding_guard(self):
        with self.assertRaises(ValueError):
            hits(1, 0.55)
        with self.assertRaises(ValueError):
            hits(30000, 0.5)

    def test_budget(self):
        results = list(latency(R, 25))
        self.assertEqual(len(results), 8)
        self.assertAlmostEqual(min(x[4] for x in results), 12.83)
        self.assertTrue(all(x[4] > 0 for x in latency(R, 30)))

    def test_latency_fields(self):
        for entries in R["timing"]["models"].values():
            for r in entries.values():
                for s in r.values():
                    self.assertLessEqual(s["p50_ms"], s["p95_ms"])
                    self.assertAlmostEqual(s["fps"], 1000 / s["mean_ms"], delta=0.1)

    def test_negative_rates(self):
        for r in R["blur"]["conditions"].values():
            for s in ("neg_polypgen", "neg_hyperkvasir"):
                self.assertEqual(r[s]["rate"], r["_fa_" + s])

    def test_kernel_mass(self):
        for length in (5, 9, 15, 21, 31):
            for kernel in [linear_kernel(length, 37), disk_kernel(length)]:
                self.assertAlmostEqual(float(kernel.sum()), 1, places=5)

    def test_timing_index_rule(self):
        data = [p["fp16"]["forward"]["p50_ms"] for p in R["timing"]["models"].values()]
        self.assertEqual(stat(data)["p95_ms"], max(data))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            list(latency(R, 0))
        with self.assertRaises(ValueError):
            score([], None, kind="unknown")
        with self.assertRaises(ValueError):
            time_callable(None, None, iters=0)
