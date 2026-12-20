"""Run python3 -m provenire.transfer_summary after training."""
import csv
import numpy as np
from .transfer import ARMS, FIELDS, ROOT


def summarize():
    with (ROOT / "transfer.csv").open() as f:
        rows = list(csv.DictReader(f))
    values = {(int(r["seed"]), r["arm"], int(r["step"])):
              [float(r[k] or "nan") for k in FIELDS] for r in rows}
    assert len(rows) == len(values) == 720
    a = np.array([[[values[s, arm, t] for t in range(25, 301, 25)]
                   for arm in ARMS] for s in range(20, 40)])
    indices = np.random.default_rng(731).integers(20, size=(10000, 20))
    print("Steps, then mean origin loss by arm", ARMS)
    for i, row in enumerate(a[:, :, :, 0].mean(0).T):
        print(25 * (i + 1), row.round(5))
    for stage, data in [("early", a[:, :, :6].mean(2)), ("final", a[:, :, -1])]:
        print(stage, FIELDS)
        for arm, row in zip(ARMS, data.mean(0)):
            print(arm, row.round(6))
        for j in (1, 2):
            diff = data[:, 0, 0] - data[:, j, 0]
            ci = np.percentile(diff[indices].mean(1), [2.5, 97.5])
            print("shape minus", ARMS[j], "mean, SD, wins, interval",
                  diff.mean(), diff.std(ddof=1), (diff < 0).sum(), ci)


if __name__ == "__main__":
    summarize()
