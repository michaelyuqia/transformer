"""Train from scratch on a local Shakespeare excerpt. No network required."""

from pathlib import Path
import argparse
import csv
import numpy as np
from model import initialize, loss_and_grad, forward, softmax

# Fixed before splitting. Handles uppercase K even though it occurs only in validation.
VOCAB = "\n" + "".join(map(chr, range(32, 127)))
INDEX = {c: i for i, c in enumerate(VOCAB)}
ROOT = Path(__file__).resolve().parent
T, D, B = 48, 48, 12


def encode(text):
    return np.array([INDEX[c] for c in text], dtype=np.int64)


def corpus():
    raw = (ROOT / "data/shakespeare.txt").read_text(encoding="utf8")
    cut = int(0.9 * len(raw))
    return encode(raw[:cut]), encode(raw[cut:])


def windows(tokens, starts):
    rows = tokens[starts[:, None] + np.arange(T + 1)]
    return rows[:, :-1], rows[:, 1:]


def evaluate(p, tokens):
    # Disjoint target blocks. No random changes in evaluation from step to step.
    starts = np.arange(0, len(tokens) - T, T)
    return loss_and_grad(p, *windows(tokens, starts))[0]


def sample(p, prompt, length=180, seed=8):
    rng = np.random.default_rng(seed)
    history = encode(prompt).tolist()
    for _ in range(length):
        x = np.array([history[-T:]])
        scores = forward(p, x)[0][0, -1]
        history.append(rng.choice(len(VOCAB), p=softmax(scores / 0.85)))
    return "".join(VOCAB[i] for i in history)


def train(steps, seed, output):
    output.mkdir(parents=True, exist_ok=True)
    training, validation = corpus()
    probe = training[: len(validation)]
    p = initialize(len(VOCAB), T, D, seed)
    print(
        "Parameters",
        sum(w.size for w in p.values()),
        "train/validation",
        len(training),
        len(validation),
    )
    rng = np.random.default_rng(seed + 1)
    m = {k: np.zeros_like(w) for k, w in p.items()}
    v = {k: np.zeros_like(w) for k, w in p.items()}
    best = np.inf
    with (output / "loss.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            ["step", "train_probe_nll", "validation_nll", "validation_perplexity"]
        )
        for step in range(steps + 1):
            if step % 100 == 0 or step == steps:
                val = evaluate(p, validation)
                row = [
                    step,
                    round(evaluate(p, probe), 6),
                    round(val, 6),
                    round(float(np.exp(val)), 6),
                ]
                print(*row, flush=True)
                out.writerow(row)
                if val < best:
                    best = val
                    np.savez(output / "text_model.npz", **p)
            if step == steps:
                break
            starts = rng.integers(0, len(training) - T, size=B)
            grad = loss_and_grad(p, *windows(training, starts), backward=True)
            # Adam with bias correction. States are separate for each parameter.
            t = step + 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * grad[k]
                v[k] = 0.999 * v[k] + 0.001 * grad[k] ** 2
                p[k] -= (
                    0.003
                    * (m[k] / (1 - 0.9**t))
                    / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
                )
    with np.load(output / "text_model.npz") as weights:
        best_p = dict(weights)
    np.testing.assert_allclose(evaluate(best_p, validation), best)
    generated = sample(best_p, "First Citizen:\n")
    print(generated)
    (output / "sample.txt").write_text(generated + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    train(args.steps, args.seed, args.output)
