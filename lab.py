"""Run python3 lab.py followed by batch, trace, train, or bench. Only NumPy required."""

import sys
import time
import numpy as np

from day1_tokens import train, ids, held_out, vocab as words, batch

test = ids[held_out]
T, V, D = ids.shape[1] - 1, len(words), 32
rng = np.random.default_rng(7)


def init(a, b):
    return rng.normal(0, a**-0.5, (a, b))


p = dict(
    E=init(V, D),
    P=init(T, D),
    Q=init(D, D),
    K=init(D, D),
    V=init(D, D),
    W1=init(D, 2 * D),
    W2=init(2 * D, D),
    U=init(D, V),
)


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


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def tr(a):
    return a.swapaxes(-1, -2)


def linear_grad(a, dy):
    return a.reshape(-1, a.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def forward(x, cache=None, trace=False):
    # Cache holds only earlier positions. Offset matters for both positions and mask.
    start = 0 if cache is None else cache[0].shape[1]
    end = start + x.shape[1]
    assert end <= T
    h = p["E"][x] + p["P"][start:end]
    q, k, v = [h @ p[name] for name in "QKV"]
    if cache is not None:
        k, v = [np.concatenate((old, new), axis=1) for old, new in zip(cache, (k, v))]
    scores = q @ tr(k) / np.sqrt(D)
    future = np.arange(end)[None, :] > np.arange(start, end)[:, None]
    scores[:, future] = -np.inf
    a = softmax(scores)
    r = h + a @ v
    m = np.tanh(r @ p["W1"])
    z = r + m @ p["W2"]
    logits = z @ p["U"]
    if trace:
        for name, value in zip(
            ("embeddings", "queries", "attention", "MLP hidden", "logits"),
            (h, q, a, m, logits),
        ):
            print(name, value.shape)
        print("Attention at ? including masked future", a[0, 8].round(3))
    return logits, (k, v), (h, q, k, v, a, r, m, z)


def objective(data, backward=False, trace=False):
    x, y = batch(data)
    logits, _, saved = forward(x, trace=trace)
    prob = softmax(logits)
    correct = np.take_along_axis(prob, y[..., None], axis=-1)
    # Stable log-sum-exp avoids log(0) for very unlikely targets.
    shifted = logits - logits.max(axis=-1, keepdims=True)
    target = np.take_along_axis(shifted, y[..., None], axis=-1)
    loss = (np.log(np.exp(shifted).sum(axis=-1, keepdims=True)) - target).mean()
    accuracy = (prob[:, 8].argmax(-1) == y[:, 8]).mean()
    if trace:
        print("P(target after first ?)", correct[0, 8, 0], "mean loss", loss)
    if not backward:
        return loss, accuracy
    h, q, k, v, a, r, m, z = saved
    # Differentiate mean cross-entropy at every position.
    dl = (prob - np.eye(V)[y]) / y.size
    g = {"U": linear_grad(z, dl)}
    dz = dl @ p["U"].T
    g["W2"] = linear_grad(m, dz)
    dm_pre = (dz @ p["W2"].T) * (1 - m * m)
    g["W1"] = linear_grad(r, dm_pre)
    dr = dz + dm_pre @ p["W1"].T
    dv, da = tr(a) @ dr, dr @ tr(v)
    ds = a * (da - (da * a).sum(-1, keepdims=True))
    dq, dk = ds @ k / np.sqrt(D), tr(ds) @ q / np.sqrt(D)
    dh = dr.copy()
    for name, d in zip("QKV", (dq, dk, dv)):
        g[name] = linear_grad(h, d)
        dh += d @ p[name].T
    g["P"] = dh.sum(0)
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], x, dh)
    return g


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
