"""Recheck the saved LeakBench summaries without access to the models."""

import argparse
import json
from math import isfinite
from pathlib import Path


def load():
    return json.loads(Path(__file__).with_name("recorded.json").read_text())


def hits(n, rate):
    """Require exactly one integer compatible with the recorded four-place rounding."""
    options = [h for h in range(n + 1) if round(h / n, 4) == rate]
    if len(options) != 1:
        raise ValueError("Ambiguous or invalid recorded rate.")
    return options[0]


def totals(row):
    def pooled(prefix):
        subsets = [s for k, s in row.items() if k.startswith(prefix)]
        return sum(hits(s["n"], s["rate"]) for s in subsets), sum(
            s["n"] for s in subsets
        )

    pos, n = pooled("test_")
    alarms, m = pooled("neg_")
    if round(pos / n, 4) != row["_pos_detection"]:
        raise ValueError("Counts and recorded positive rate disagree.")
    return pos, n, alarms, m


def latency(record, fps):
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Use a positive finite frame rate.")
    for model, results in record["timing"]["models"].items():
        for precision, entry in results.items():
            p = entry["pipeline"]
            yield model, precision, p["fps"], p["p95_ms"], p["p95_ms"] - 1000 / fps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fps", type=float, default=25)
    args = ap.parse_args()
    record = load()
    print("Configuration      Mean FPS     Pipeline p95    Over budget (+ms)")
    for model, precision, mean_fps, p95, gap in latency(record, args.fps):
        print(f"{model:13} {precision} {mean_fps:8.1f} {p95:12.2f} ms {gap:+15.2f}")
    print("\nCondition         Positive hits   Negative alarms")
    for condition, row in record["blur"]["conditions"].items():
        h, n, a, m = totals(row)
        print(f"{condition:14} {h:4}/{n} {h / n:7.2%}  {a:3}/{m} {a / m:6.2%}")
