"""Training-only auxiliary supervision. Run python3 -m provenire.transfer."""
import csv
import numpy as np
from model import initialize, forward, softmax, loss_and_grad
from .experiment import build, ROOT, VOCAB, ID, ANSWERS

ARMS = ("shape", "control", "repeat")
WORDS = [f"profile{i}" for i in range(8)] + VOCAB[2:10] + [
    "origin?", "group?", *ANSWERS, "groupA", "groupB"
]
ORIGIN, GROUP, FIRST, LABEL = map(WORDS.index, ("origin?", "group?", ANSWERS[0], "groupA"))
FIELDS = ["loss", "accuracy", "answer_mass", "binary_loss", "aux_accuracy"]


def dataset(base, seed):
    rng = np.random.default_rng(4100 + seed)
    profiles = rng.permutation(8)
    control = np.concatenate([rng.permutation([0, 0, 1, 1]) for _ in range(2)])
    labels = {"shape": np.repeat([0, 1], 4), "control": control}
    groups = {a: LABEL + (y[np.argsort(profiles)] ^ (seed % 2)) for a, y in labels.items()}

    def expand(rows):
        # Reuse the measured geometry and history split. No photo fields enter the data.
        shape, depth, angle, truth = np.repeat(rows[:, [0, 1, 2, 5]], 4, axis=0).T
        code = profiles[4 * shape + np.tile(np.arange(4), len(rows))]
        return np.column_stack((code, depth + 6, angle + 6, np.full(len(code), ORIGIN),
                                truth - ID[ANSWERS[0]] + FIRST))

    return expand(base[0]), expand(base[1]), groups


def paired(rows, groups, arm):
    data = np.repeat(rows[:, None, :], 2, axis=1)
    if arm != "repeat":
        data[:, 1, 3] = GROUP
        data[:, 1, 4] = groups[arm][rows[:, 0]]
    return data


def evaluate(p, x, y, counts, groups, arm):
    # Same input occurs 16 times. Weight by exact counts for both origins.
    logits = forward(p, x)[0][:, -1]
    probs = softmax(logits)[:, FIRST:FIRST + 2]
    mass = probs.sum(1)
    loss = -(counts * np.log(probs)).sum() / y.size
    binary = loss + np.log(mass).mean()
    accuracy = (logits.argmax(1)[:, None] == y).mean()
    aux = None
    if arm != "repeat":
        q = x.copy()
        q[:, 3] = GROUP
        aux = (forward(p, q)[0][:, -1].argmax(1) == groups[arm][x[:, 0]]).mean()
    return loss, accuracy, mass.mean(), binary, aux


def run(base, seed):
    train, test, groups = dataset(base, seed)
    x, inv = np.unique(test[:, :4], axis=0, return_inverse=True)
    y = np.stack([test[inv.reshape(-1) == i, 4] for i in range(len(x))])
    counts = (y[:, :, None] == np.arange(FIRST, FIRST + 2)).sum(1)
    indices = np.random.default_rng(1000 + seed).integers(len(train), size=(300, 16))
    for arm in ARMS:
        data = paired(train, groups, arm)
        p = initialize(len(WORDS), 4, 32, seed)
        for step, idx in enumerate(indices, 1):
            batch = data[idx].reshape(-1, 5)
            grad = loss_and_grad(p, batch[:, :-1], batch[:, 1:], True)
            for k in p:
                p[k] -= 0.15 * grad[k]
            if step % 25 == 0:
                yield [seed, arm, step, *evaluate(p, x, y, counts, groups, arm)]


if __name__ == "__main__":
    base = build()
    rows = [row for seed in range(20, 40) for row in run(base, seed)]
    with (ROOT / "transfer.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["seed", "arm", "step", *FIELDS])
        for row in rows:
            out.writerow(row[:3] + ["" if v is None else f"{v:.10g}" for v in row[3:]])
