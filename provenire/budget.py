"""Run python3 -m provenire.budget from the repository root."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from model import initialize, loss_and_grad, forward, softmax
from .experiment import build, ROOT
from .transfer import ARMS, WORDS, FIRST, FIELDS, dataset, paired, evaluate

SEEDS = range(40, 64)
SIZES = (24, 48, 72, 96)
STEPS = (25, 75, 150, 225, 300)
COLUMNS = ["seed", "size", "arm", "step", *FIELDS, "train_loss", "count_loss"]


def draw(base, seed):
    pool, test, groups = dataset(base, seed)
    rng = np.random.default_rng(7200 + seed)
    _, inv = np.unique(pool[:, :3], axis=0, return_inverse=True)
    by_scan = np.argsort(inv.reshape(-1), kind="stable").reshape(96, 16)
    chosen = pool[by_scan[np.arange(96), rng.integers(16, size=96)]]
    ordered = np.stack([rng.permutation(chosen[chosen[:, 0] == i]) for i in range(8)])
    return ordered, test, groups


def schedule(seed, size):
    # Couple different budgets by sampling the same profile and quantile.
    rng = np.random.default_rng(9100 + seed)
    profile = rng.integers(8, size=(300, 16))
    rank = (rng.random((300, 16)) * (size // 8)).astype(int)
    return profile * (size // 8) + rank


def count_loss(train, test):
    counts = np.ones((8, 2))
    np.add.at(counts, (train[:, 0], train[:, 4] - FIRST), 1)
    prob = counts / counts.sum(1, keepdims=True)
    return -np.log(prob[test[:, 0], test[:, 4] - FIRST]).mean()


def run(seed):
    ordered, test, groups = draw(build(), seed)
    x, inv = np.unique(test[:, :4], axis=0, return_inverse=True)
    y = np.stack([test[inv.reshape(-1) == i, 4] for i in range(len(x))])
    counts = (y[:, :, None] == [FIRST, FIRST + 1]).sum(1)
    rows = []
    for size in SIZES:
        train = ordered[:, :size // 8].reshape(size, 5)
        baseline = count_loss(train, test)
        indices = schedule(seed, size)
        for arm in ARMS:
            data = paired(train, groups, arm)
            p = initialize(len(WORDS), 4, 32, seed)
            for step, idx in enumerate(indices, 1):
                batch = data[idx].reshape(-1, 5)
                grad = loss_and_grad(p, batch[:, :-1], batch[:, 1:], True)
                for k in p:
                    p[k] -= 0.15 * grad[k]
                if step in STEPS:
                    pred = softmax(forward(p, train[:, :4])[0][:, -1])
                    fit = -np.log(pred[np.arange(size), train[:, 4]]).mean()
                    scores = evaluate(p, x, y, counts, groups, arm)
                    rows.append([seed, size, arm, step, *scores, fit, baseline])
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as workers:
        results = []
        for seed, rows in zip(SEEDS, workers.map(run, SEEDS)):
            results.extend(rows)
            print("Completed", seed, flush=True)
    for size in SIZES:
        with (ROOT / f"budget_{size}.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(COLUMNS)
            for row in results:
                if row[1] == size:
                    writer.writerow(row[:4] + ["" if v is None else f"{v:.10g}" for v in row[4:]])
