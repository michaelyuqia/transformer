"""Replay the last 25 minibatches. Run python3 -m provenire.order."""
import csv
import numpy as np
from model import loss_and_grad
from .experiment import ROOT, build, run, prompt, assess


def replay(train, test, seed, arm):
    # Stop the original training generator before update 376.
    state = {}
    def save(step, weights):
        if step == 375:
            state.update(weights)

    for row in run(train, test, seed, arm, save):
        if row[2] == 375:
            break

    idx = np.random.default_rng(1000 + seed).integers(0, len(train), size=(400, 16))
    views = np.stack([prompt(train, arm), prompt(train, "scan")], axis=1)
    data = np.concatenate([views, np.repeat(train[:, None, -1:], 2, axis=1)], axis=2)
    batches = data[idx[375:]].reshape(25, 32, 6)
    rng = np.random.default_rng(8200 + seed)
    for trial in range(11):
        order = np.arange(25) if trial == 0 else rng.permutation(25)
        p = {k: v.copy() for k, v in state.items()}
        for batch in batches[order]:
            grad = loss_and_grad(p, batch[:, :-1], batch[:, 1:], True)
            for k in p:
                p[k] -= 0.15 * grad[k]
        yield [seed, arm, trial, *assess(p, test, "scan")[:2], assess(p, test, arm)[1]]


def main():
    train, test = build()
    with (ROOT / "metrics.csv").open() as f:
        original = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(f) if r["step"] == "400"}
    rows = []
    fields = ["masked_nll", "masked_accuracy", "accuracy"]
    for seed in range(10):
        for arm in ("scan", "linked"):
            trials = list(replay(train, test, seed, arm))
            expected = [float(original[seed, arm][key]) for key in fields]
            np.testing.assert_allclose(trials[0][3:], expected, atol=1e-9, rtol=0)
            rows.extend(trials)
    with (ROOT / "order.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["seed", "arm", "trial", *fields])
        out.writerows(rows)
    values = np.array([r[3:] for r in rows]).reshape(10, 2, 11, 3)
    for name, v in [("original", values[:, :, :1]), ("reordered", values[:, :, 1:])]:
        gap = (v[:, 1] - v[:, 0]).mean(axis=1)
        print(name, fields, v.mean(axis=(0, 2)), "paired gap", gap.mean(axis=0))
        print("per seed hidden accuracy gap", gap[:, 1])
        print("linked range widths", np.ptp(v[:, 1, :, 1], axis=1))


if __name__ == "__main__":
    main()
