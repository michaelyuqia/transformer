"""Run python3 -m provenire.mechanism_summary."""
import csv
import numpy as np
from .mechanism import ARMS, STEPS, SEEDS, ROOT, FIELDS
from .budget_summary import paired_stats


def read():
    with (ROOT / "mechanism.csv").open() as f:
        rows = list(csv.DictReader(f))
    values = {(int(r["seed"]), r["arm"], int(r["step"])): [float(r[k]) for k in FIELDS]
              for r in rows}
    if len(rows) != len(values) or len(rows) != len(SEEDS) * len(ARMS) * len(STEPS):
        raise ValueError("Missing or duplicate rows")
    return np.array([[[values[s, a, t] for t in STEPS] for a in ARMS] for s in SEEDS])


def main():
    data = read()
    print("Steps", STEPS, "metrics", FIELDS)
    for arm, curve in zip(ARMS, data.mean(0)):
        print(arm, curve.round(5))
    r, h, q, c, s = data[:, :, -1, 0].T
    print("Difference, SD, positive count, 95% interval")
    for name, diff in [("repeat-control", r-c), ("majority contrast", (r-h)-0.5*(r-c)),
                       ("repeat-half", r-h), ("half-prompt", h-q), ("prompt-control", q-c),
                       ("control-shape", c-s), ("half-shape", h-s), ("repeat-shape", r-s)]:
        stats = list(paired_stats(diff))
        stats[2] = int((diff > 0).sum())
        print(name, np.round(stats, 6))


if __name__ == "__main__":
    main()
