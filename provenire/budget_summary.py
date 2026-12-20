"""Summarize paired comparisons. Run python3 -m provenire.budget_summary."""
import csv
import numpy as np
from .budget import ROOT, SEEDS, SIZES, ARMS, STEPS, COLUMNS


def read():
    data = {}
    for size in SIZES:
        with (ROOT / f"budget_{size}.csv").open() as f:
            for r in csv.DictReader(f):
                key = int(r["seed"]), int(r["size"]), r["arm"], int(r["step"])
                if key in data or key[1] != size:
                    raise ValueError(key)
                data[key] = {k: float(r[k] or "nan") for k in COLUMNS[4:]}
    expected = {(s, n, a, t) for s in SEEDS for n in SIZES for a in ARMS for t in STEPS}
    if set(data) != expected:
        raise ValueError("Unexpected or missing budget rows")
    return data


def values(data, size, arm, step=300, metric="loss"):
    return np.array([data[s, size, arm, step][metric] for s in SEEDS])


def paired_stats(delta):
    idx = np.random.default_rng(219).integers(len(delta), size=(10000, len(delta)))
    lo, hi = np.percentile(delta[idx].mean(1), [2.5, 97.5])
    return delta.mean(), delta.std(ddof=1), (delta < 0).sum(), lo, hi


def main():
    data = read()
    print("Step 300", *COLUMNS[4:])
    for n in SIZES:
        for arm in ARMS:
            print(n, arm, *(round(values(data, n, arm, metric=k).mean(), 5)
                            for k in COLUMNS[4:]))
    print("Paired differences: mean, SD, lower count, interval")
    for arm, other_n, other in [("shape", 96, "repeat"), ("shape", 48, "repeat"),
                                 ("repeat", 96, "repeat"), ("shape", 48, "control")]:
        delta = values(data, 48, arm) - values(data, other_n, other)
        print(48, arm, "minus", other_n, other, np.round(paired_stats(delta), 6))
    for n, arm in [(48, "shape"), (48, "repeat"), (96, "repeat")]:
        print(n, arm, "held-out", [round(values(data, n, arm, t).mean(), 4) for t in STEPS])
        print(n, arm, "training", [round(values(data, n, arm, t, "train_loss").mean(), 4)
                                   for t in STEPS])


if __name__ == "__main__":
    main()
