"""Compare each saved blur condition with sharp frames from the same split."""

from dataclasses import dataclass

from review import hits, load, totals

POSITIVES = {
    "test_kvasir": "Kvasir",
    "test_clinicdb": "CVC-ClinicDB",
    "test_colondb": "CVC-ColonDB",
    "test_etis": "ETIS",
    "test_cvc300": "CVC-300",
}
NEGATIVES = {"neg_polypgen": "PolypGen", "neg_hyperkvasir": "HyperKvasir"}


@dataclass(frozen=True)
class Change:
    dataset: str
    n: int
    sharp: int
    blurred: int

    @property
    def net_drop(self):
        return self.sharp - self.blurred

    @property
    def drop_points(self):
        return 100 * self.net_drop / self.n

    @property
    def lost_bounds(self):
        """Sharp hits that became misses, assuming the same frames in both runs."""
        return max(0, self.net_drop), min(self.sharp, self.n - self.blurred)


def compare(blur):
    conditions = blur["conditions"]
    sharp = conditions["sharp"]
    names = POSITIVES | NEGATIVES
    for key, row in conditions.items():
        if {s for s in row if s.startswith(("test_", "neg_"))} != names.keys():
            raise ValueError(f"Unexpected split list in {key}")
        for split in names:
            n = row[split]["n"]
            if type(n) is not int or n <= 0 or n != sharp[split]["n"]:
                raise ValueError(f"Invalid or changed size in {key} for {split}")
        _, n, _, m = totals(row)
        if (n, m) != (blur["n_pos"], blur["n_neg"]):
            raise ValueError(f"Frame totals disagree in {key}")
        for split in NEGATIVES:
            if row[split]["rate"] != row["_fa_" + split]:
                raise ValueError(f"False alarm rates disagree in {key}")
    result = {}
    for key, row in conditions.items():
        if key == "sharp":
            continue
        changes = []
        for split, name in POSITIVES.items():
            n = row[split]["n"]
            changes.append(
                Change(
                    name, n, hits(n, sharp[split]["rate"]), hits(n, row[split]["rate"])
                )
            )
        result[key] = changes
    return result


def pooled_bounds(changes):
    """Add the bounds within splits to preserve each split's fixed margins."""
    lower, upper = zip(*(change.lost_bounds for change in changes))
    return sum(lower), sum(upper)


if __name__ == "__main__":
    for condition, changes in compare(load()["blur"]).items():
        print(f"\n{condition}")
        print(
            "Dataset         Frames   Sharp   Blurred   Net drop   Drop (pp)   Possible losses"
        )
        for c in changes:
            low, high = c.lost_bounds
            print(
                f"{c.dataset:14} {c.n:7} {c.sharp:7} {c.blurred:9} {c.net_drop:10} {c.drop_points:11.2f}   {low}–{high}"
            )
        low, high = pooled_bounds(changes)
        print(
            f"Net drop {sum(c.net_drop for c in changes)} | Possible losses {low}–{high}"
        )
