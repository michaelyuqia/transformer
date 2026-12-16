"""Run python3 -m provenire.experiment from the repository root."""

import csv
import numpy as np
from model import initialize, forward, loss_and_grad, softmax
from .geometry import ROOT, ANGLES, DEPTHS, measure, patch

ARMS = ("scan", "shape", "mislinked", "linked")
ANSWERS = ("intentional", "later")
VOCAB = (
    ["straight", "wavy"]
    + [f"{d}mm" for d in DEPTHS]
    + [f"{a}deg" for a in ANGLES]
    + ["missing", "linear", "curved", "visible", "absent", "origin?"]
    + list(ANSWERS)
)
ID = {w: i for i, w in enumerate(VOCAB)}


def build():
    """Sixteen mutually exclusive synthetic histories per patch. Never feed history IDs."""
    train, test = [], []
    for wavy in (False, True):
        for i, d in enumerate(DEPTHS):
            for j, angle in enumerate(ANGLES):
                shape, depth, direction = measure(patch(wavy, d, angle))
                common = int(wavy)
                truth = np.array([common] * 12 + [1 - common] * 4)
                seen = truth.copy()
                seen[[0, 12]] = 1 - seen[[0, 12]]
                # There are 11+1=12 records matching the common origin.
                # Reassign those records to 9 of 12 majority and 3 of 4 minority histories.
                # The mislinked observation is exactly independent of origin within each scan.
                shuffled = np.array(([common] * 3 + [1 - common]) * 4)
                for n in range(16):
                    (test if i == j else train).append(
                        [
                            ID[shape],
                            ID[f"{depth}mm"],
                            ID[f"{direction}deg"],
                            ID["visible"] + int(seen[n]),
                            ID["visible"] + int(shuffled[n]),
                            ID[ANSWERS[truth[n]]],
                        ]
                    )
    return np.array(train), np.array(test)


def prompt(rows, arm):
    x = np.empty((len(rows), 5), dtype=int)
    x[:, :3] = rows[:, :3]
    x[:, 3] = {
        "scan": ID["missing"],
        "shape": ID["linear"] + rows[:, 0],
        "linked": rows[:, 3],
        "mislinked": rows[:, 4],
    }[arm]
    x[:, 4] = ID["origin?"]
    return x


def assess(p, rows, arm):
    logits = forward(p, prompt(rows, arm))[0][:, -1]
    pred = logits.argmax(1)
    y = rows[:, -1]
    prob = softmax(logits)[np.arange(len(y)), y]
    two = logits[:, [ID[a] for a in ANSWERS]].argmax(1) + ID["intentional"]
    photo = rows[:, 3] - ID["visible"] + ID["intentional"]
    disagree = photo != rows[:, 0] + ID["intentional"]
    return [
        -np.log(prob).mean(),
        (pred == y).mean(),
        (two == y).mean(),
        (pred[disagree] == y[disagree]).mean(),
        (pred[disagree] == photo[disagree]).mean(),
    ]


def run(train, test, seed, arm, observe=None):
    p = initialize(len(VOCAB), 5, 32, seed)
    indices = np.random.default_rng(1000 + seed).integers(0, len(train), size=(400, 16))
    both = np.stack([prompt(train, arm), prompt(train, "scan")], axis=1)
    targets = np.repeat(train[:, None, -1:], 2, axis=1)
    data = np.concatenate((both, targets), axis=2)
    for step in range(401):
        if step % 25 == 0:
            if observe:
                observe(step, p)
            yield [seed, arm, step, *assess(p, test, arm), *assess(p, test, "scan")[:2]]
        if step == 400:
            break
        batch = data[indices[step]].reshape(-1, 6)
        g = loss_and_grad(p, batch[:, :-1], batch[:, 1:], True)
        for k in p:
            p[k] -= 0.15 * g[k]


def main():
    train, test = build()
    with (ROOT / "metrics.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "seed arm step nll accuracy two_choice conflict_accuracy follows_photo masked_nll masked_accuracy".split()
        )
        for seed in range(10):
            for arm in ARMS:
                out.writerows(run(train, test, seed, arm))
            print("Completed seed", seed, flush=True)


if __name__ == "__main__":
    main()
