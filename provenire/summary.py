"""Use one paired result per seed, not one independent observation per checkpoint."""

import csv
import numpy as np
from .experiment import ROOT, ARMS


def read():
    with (ROOT / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == 680
        and len({(r["seed"], r["arm"], r["step"]) for r in rows}) == 680
    )
    return rows


def values(rows, arm, key, steps):
    return np.array(
        [
            np.mean(
                [
                    float(r[key])
                    for r in rows
                    if r["arm"] == arm
                    and int(r["seed"]) == seed
                    and int(r["step"]) in steps
                ]
            )
            for seed in range(10)
        ]
    )


def main():
    rows = read()
    for steps in [range(25, 151, 25), [400]]:
        print("Updates / 更新步数", list(steps))
        keys = "nll accuracy two_choice conflict_accuracy follows_photo masked_nll masked_accuracy".split()
        print(*keys)
        for arm in ARMS:
            print(arm, *(round(values(rows, arm, k, steps).mean(), 5) for k in keys))
        diff = values(rows, "linked", "nll", steps) - values(
            rows, "mislinked", "nll", steps
        )
        print("Linked minus mislinked loss / 损失差", diff.round(4))
        print(
            "Mean, SD, wins / 均值、标准差、胜出次数",
            diff.mean(),
            diff.std(ddof=1),
            sum(diff < 0),
        )
    print(
        "Steps, linked accuracy, follows photo on conflicts / 步数、准确率、冲突时跟随照片的比例"
    )
    for step in range(0, 401, 25):
        print(
            step,
            *(
                round(values(rows, "linked", k, [step]).mean(), 4)
                for k in ("accuracy", "follows_photo")
            )
        )


if __name__ == "__main__":
    main()
