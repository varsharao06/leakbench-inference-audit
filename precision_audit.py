"""Compare FP16 with FP32 within each model using only saved timing summaries."""

import json
from math import isfinite
from pathlib import Path

SOURCE = Path(__file__).with_name("recorded.json")
METRICS = {
    "forward_ms": ("forward", "p95_ms"),
    "pipeline_ms": ("pipeline", "p95_ms"),
    "pipeline_fps": ("pipeline", "fps"),
    "forward_mib": ("forward", "peak_vram_mib"),
}


def read_values(entry):
    values = {}
    for name, (stage, metric) in METRICS.items():
        value = entry[stage][metric]
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {stage} {metric}")
        values[name] = value
    return values


def compare(record):
    """Return differences at the reported precision. Ties are not reversals."""
    try:
        models = record["timing"]["models"]
        if not isinstance(models, dict) or not models:
            raise ValueError("Expected model timing summaries")
        rows = {}
        for model, runs in models.items():
            half = read_values(runs["fp16"])
            full = read_values(runs["fp32"])
            delta = {k: round(half[k] - full[k], 2) for k in full}
            rows[model] = {
                "fp32": full,
                "fp16": half,
                "change": delta,
                "reversal": delta["forward_ms"] * delta["pipeline_ms"] < 0,
            }
    except (KeyError, TypeError) as exc:
        raise ValueError("Each model needs complete FP16 and FP32 summaries") from exc
    return rows


def audit():
    rows = compare(json.loads(SOURCE.read_text(encoding="utf-8")))
    return {
        "models": len(rows),
        "lower_forward_p95": sum(r["change"]["forward_ms"] < 0 for r in rows.values()),
        "lower_pipeline_p95": sum(
            r["change"]["pipeline_ms"] < 0 for r in rows.values()
        ),
        "lower_peak_memory": sum(r["change"]["forward_mib"] < 0 for r in rows.values()),
        "reversals": [name for name, row in rows.items() if row["reversal"]],
        "comparisons": rows,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
