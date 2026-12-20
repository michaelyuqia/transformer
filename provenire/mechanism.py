"""Run python3 -m provenire.mechanism to regenerate the matched interventions."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from model import initialize, loss_and_grad, forward, softmax
from .budget import draw, schedule, STEPS
from .experiment import build, ROOT
from .transfer import WORDS, FIRST, GROUP, paired, evaluate

ARMS = ("repeat", "half", "prompt", "control", "shape")
SEEDS = range(64, 96)
FIELDS = ("loss", "accuracy", "answer_mass", "binary_loss", "train_loss")


def intervention(train, groups, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    masked = arm in ("half", "prompt")
    data = paired(train, groups, "repeat" if masked else arm)
    if arm == "prompt":
        data[:, 1, 3] = GROUP
    weights = np.ones((32, 4))
    if masked:
        weights[1::2, -1] = 0
    return data, weights


def run(seed):
    ordered, test, groups = draw(build(), seed)
    train = ordered[:, :6].reshape(48, 5)
    x, inv = np.unique(test[:, :4], axis=0, return_inverse=True)
    y = np.stack([test[inv.reshape(-1) == i, 4] for i in range(len(x))])
    counts = (y[:, :, None] == [FIRST, FIRST + 1]).sum(1)
    indices = schedule(seed, 48)
    rows = []
    for arm in ARMS:
        data, weights = intervention(train, groups, arm)
        p = initialize(len(WORDS), 4, 32, seed)
        for step, idx in enumerate(indices, 1):
            batch = data[idx].reshape(32, 5)
            grad = loss_and_grad(p, batch[:, :-1], batch[:, 1:], True, weights=weights)
            for k in p:
                p[k] -= 0.15 * grad[k]
            if step in STEPS:
                pred = softmax(forward(p, train[:, :4])[0][:, -1])
                fit = -np.log(pred[np.arange(48), train[:, 4]]).mean()
                # Always score origin with no auxiliary information.
                scores = evaluate(p, x, y, counts, groups, "repeat")[:4]
                rows.append([seed, arm, step, *scores, fit])
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as workers:
        rows = [row for block in workers.map(run, SEEDS) for row in block]
    with (ROOT / "mechanism.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["seed", "arm", "step", *FIELDS])
        for row in rows:
            out.writerow(row[:3] + [f"{v:.10g}" for v in row[3:]])
