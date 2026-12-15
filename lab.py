"""Run python3 lab.py followed by batch, trace, train, or bench. Only NumPy required."""

import sys
import time
import numpy as np

from day1_tokens import train, ids, held_out, vocab as words, batch

test = ids[held_out]
T, V, D = ids.shape[1] - 1, len(words), 32
from model import initialize, softmax, forward as model_forward, loss_and_grad

p = initialize(V, T, D)


def inspect_batch():
    x, y = batch(train)
    print("Vocabulary", dict(enumerate(words)))
    print("Input and target shapes", x.shape, y.shape)
    print("Position   Input       Target")
    for t, (i, j) in enumerate(zip(x[0], y[0])):
        print(f"{t:>5}      {words[i]:<9} → {words[j]}")
    print("First input IDs ", x[0])
    print("First target IDs", y[0])
    print("First token vector + position vector, first four coordinates")
    print(
        p["E"][x[0, 0], :4], "+", p["P"][0, :4], "=", (p["E"][x[0, 0]] + p["P"][0])[:4]
    )


def forward(x, cache=None, trace=False):
    return model_forward(p, x, cache, trace)


def objective(data, backward=False, trace=False):
    x, y = batch(data)
    result = loss_and_grad(p, x, y, backward, trace)
    if backward:
        return result
    loss, prob = result
    return loss, (prob[:, 8].argmax(-1) == y[:, 8]).mean()


def checks():
    x, _ = batch(train)
    changed = x.copy()
    changed[:, 2] = np.roll(x[:, 2], 1)
    np.testing.assert_allclose(
        forward(x)[0][:, :2], forward(changed)[0][:, :2], atol=1e-12, rtol=0
    )
    g = objective(train, True)
    for name, w in p.items():
        idx = np.unravel_index(np.abs(g[name]).argmax(), w.shape)
        old, eps = w[idx], 1e-5
        w[idx] = old + eps
        plus = objective(train)[0]
        w[idx] = old - eps
        minus = objective(train)[0]
        w[idx] = old
        np.testing.assert_allclose(
            (plus - minus) / (2 * eps), g[name][idx], rtol=1e-4, atol=1e-7
        )
    print("Passed causal test and one numerical gradient check per matrix.")


def update(gradients, learning_rate=0.15):
    for name in p:
        p[name] -= learning_rate * gradients[name]


def fit(steps):
    checks()
    for step in range(steps + 1):
        if step in (0, 1, 50, 200, steps):
            print(
                f"{step:4}   train loss %.4f  answer %.1f%%"
                % (objective(train)[0], 100 * objective(train)[1]),
                " held-out loss %.4f  answer %.1f%%"
                % (objective(test)[0], 100 * objective(test)[1]),
            )
        if step == steps:
            break
        g = objective(train, True, trace=steps == 1)
        if steps == 1:
            print("Gradient norm for E", np.linalg.norm(g["E"]))
            print("E[violin,0] before SGD", p["E"][words.index("violin"), 0])
        update(g)
        if steps == 1:
            print("E[violin,0] after SGD", p["E"][words.index("violin"), 0])


def decode(prompt, cached):
    history = prompt
    cache = None
    outputs = []
    for i in range(T - prompt.shape[1] + 1):
        logits, kv, _ = forward(history if cache is None else history[:, -1:], cache)
        outputs.append(logits[:, -1])
        history = np.concatenate(
            (history, logits[:, -1].argmax(-1, keepdims=True)), axis=1
        )
        if cached:
            cache = kv
    return np.stack(outputs, axis=1), history


def bench():
    prompt = test[:, :3]
    a, seq = decode(prompt, False)
    b, other = decode(prompt, True)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(seq, other)
    print("Max logit difference", np.abs(a - b).max())
    for row in seq:
        print(" ".join(words[i] for i in row))
    times = [[], []]
    for _ in range(10):
        for mode in (False, True):
            decode(prompt, mode)
    for trial in range(9):
        for mode in (False, True) if trial % 2 == 0 else (True, False):
            start = time.perf_counter()
            for _ in range(100):
                decode(prompt, mode)
            times[mode].append((time.perf_counter() - start) * 10)
    full, cache = np.median(times, axis=1)
    print(
        f"Median ms per batch: full {full:.4f}, KV cache {cache:.4f}, speedup {full/cache:.2f}x"
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "batch"
    if mode == "batch":
        inspect_batch()
    elif mode == "trace":
        fit(1)
    elif mode in ("train", "bench"):
        fit(800)
        np.savez("model.npz", **p)
        print("Saved model.npz")
        if mode == "bench":
            bench()
    else:
        sys.exit("Choose batch, trace, train or bench")
