"""Summarize by seed before comparing matched arms."""

import csv
import numpy as np
from .experiment import ROOT


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def means(rows, arm, metric, start=25, end=150):
    return np.array(
        [
            np.mean(
                [
                    float(r[metric])
                    for r in rows
                    if r["arm"] == arm
                    and int(r["seed"]) == s
                    and start <= int(r["step"]) <= end
                ]
            )
            for s in range(10)
        ]
    )


def compare(rows, other, reference="aligned"):
    print(
        reference,
        "versus",
        other,
        "| metric, end step, means, paired difference, SD, negative count",
    )
    for key in [
        "nll",
        "accuracy",
        "technique_mass",
        "conditional_nll",
        "train_accuracy",
        "family_accuracy",
    ]:
        if other == "repeat" and key == "family_accuracy":
            continue
        for start, end in [(25, 150), (500, 500)]:
            a, b = [means(rows, k, key, start, end) for k in (reference, other)]
            d = a - b
            print(
                key,
                end,
                *(round(x, 5) for x in [a.mean(), b.mean(), d.mean(), d.std(ddof=1)]),
                "negative",
                sum(d < 0)
            )
            if key == "nll":
                print("paired", d.round(4))


if __name__ == "__main__":
    compare(read("metrics.csv"), "unrelated")
    compare(read("metrics.csv") + read("exploratory.csv"), "repeat")
    compare(read("swapped.csv"), "unrelated_flip", "aligned_flip")
