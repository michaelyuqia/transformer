"""Average within each seed first. Repeated splits are not independent runs."""

import csv
import numpy as np
from .experiment import ROOT, ARMS


def read():
    with (ROOT / "metrics.csv").open() as f:
        return list(csv.DictReader(f))


def by_seed(rows, arm, metric, early=True, split=None, reverse=None):
    values = [[] for _ in range(10)]
    for r in rows:
        step = int(r["step"])
        if r["arm"] != arm or not (25 <= step <= 150 if early else step == 400):
            continue
        if split is not None and int(r["split"]) != split:
            continue
        if reverse is not None and int(r["reverse"]) != reverse:
            continue
        values[int(r["seed"])].append(float(r[metric]))
    if any(not v for v in values):
        raise ValueError("Missing results")
    return np.array([np.mean(v) for v in values])


def main():
    rows = read()
    for early in (True, False):
        print(
            "Early" if early else "Final",
            "loss, full accuracy, two-choice, routed, tag accuracy",
        )
        for arm in ARMS:
            keys = ["nll", "accuracy", "two_choice", "routed_accuracy"]
            if arm != "routing_only":
                keys.append("tag_accuracy")
            print(arm, *(round(by_seed(rows, arm, k, early).mean(), 5) for k in keys))
    print("Step and mean accuracy for", *ARMS)
    for t in (25, 100, 150, 200, 250, 300, 350, 400):
        print(
            t,
            *(
                round(
                    np.mean(
                        [
                            float(r["accuracy"])
                            for r in rows
                            if r["arm"] == arm and int(r["step"]) == t
                        ]
                    ),
                    5,
                )
                for arm in ARMS
            )
        )
    for split, reverse in [(None, None), (0, 0), (0, 1), (1, 0), (1, 1)]:
        a, b = [by_seed(rows, k, "nll", split=split, reverse=reverse) for k in ARMS[:2]]
        diff = a - b
        print(
            "split",
            split,
            "reverse",
            reverse,
            "mean",
            diff.mean(),
            "SD",
            diff.std(ddof=1),
            "wins",
            sum(diff < 0),
        )
        if split is None:
            print("per seed", diff.round(4))


if __name__ == "__main__":
    main()
