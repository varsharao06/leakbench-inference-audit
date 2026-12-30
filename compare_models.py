"""Compare matched aggregate test scores across four LeakBench models."""

import csv
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path
from statistics import mean

MODELS = ("fpn_pvtv2b2", "segformer_b2", "unet_r34", "xattn")
SEEDS = ("42", "43", "44")
SETS = ("clinicdb", "colondb", "cvc300", "etis", "kvasir")
DATA = Path(__file__).with_name("model_scores.csv")


def read_scores(stream):
    """Reject incomplete runs, mixed schemas, and invalid scores before pairing."""
    reader = csv.DictReader(stream)
    columns = ["test_" + name + suffix for name in SETS for suffix in ("", "_small")]
    if reader.fieldnames != ["model", "seed", *columns]:
        raise ValueError("Expected the published aggregate score schema")
    runs = {}
    for row in reader:
        key = row["model"], row["seed"]
        if key in runs or None in row or None in row.values():
            raise ValueError("Duplicate or malformed run")
        try:
            values = [Decimal(row[col]) for col in columns]
        except InvalidOperation as exc:
            raise ValueError("Invalid score") from exc
        if not all(v.is_finite() and 0 <= v <= 1 for v in values):
            raise ValueError("Expected finite scores from zero to one")
        runs[key] = dict(zip(SETS, zip(values[::2], values[1::2])))
    if set(runs) != set(product(MODELS, SEEDS)):
        raise ValueError("Expected one run per model and seed")
    return runs


def summary(runs, model, datasets=SETS):
    """Average within each seed first, then give the three seeds equal weight."""
    pairs = [[runs[model, s][d] for d in datasets] for s in SEEDS]
    base = [mean(a for a, _ in row) for row in pairs]
    small = [mean(b for _, b in row) for row in pairs]
    return (
        mean(base),
        mean(small),
        mean(a - b for row in pairs for a, b in row),
        max(base) - min(base),
        max(small) - min(small),
    )


def exceptions(runs):
    for model, seed, dataset in product(MODELS, SEEDS, SETS):
        a, b = runs[model, seed][dataset]
        if b >= a:
            yield model, seed, dataset, a, b


def main():
    with DATA.open(newline="", encoding="utf-8") as stream:
        runs = read_scores(stream)
    print("model         test set       base    _small       gap   range B   range S")
    for model in MODELS:
        for group in (SETS, *((d,) for d in SETS)):
            label = "macro" if group == SETS else group[0]
            scores = summary(runs, model, group)
            print(f"{model:13} {label:9}", *(f"{n:9.5f}" for n in scores))
    other = list(exceptions(runs))
    count = len(runs) * len(SETS)
    print(f"Lower _small scores in {count - len(other)} of {count} comparisons.")
    for model, seed, dataset, a, b in other:
        print(f"{model} seed {seed} on {dataset} | base {a:.4f} | _small {b:.4f}")


if __name__ == "__main__":
    main()
