"""Causal self-attention and manual backpropagation. Arrays use batch, time, feature order."""

import numpy as np


def initialize(V, T, D, seed=7):
    rng = np.random.default_rng(seed)

    def init(a, b):
        return rng.normal(0, a**-0.5, (a, b))

    return dict(
        E=init(V, D),
        P=init(T, D),
        Q=init(D, D),
        K=init(D, D),
        V=init(D, D),
        W1=init(D, 2 * D),
        W2=init(2 * D, D),
        U=init(D, V),
    )


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def tr(a):
    return a.swapaxes(-1, -2)


def linear_grad(a, dy):
    return a.reshape(-1, a.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def forward(p, x, cache=None, trace=False):
    T, D = p["P"].shape
    # Cache holds only earlier positions. Offset matters for both positions and mask.
    start = 0 if cache is None else cache[0].shape[1]
    end = start + x.shape[1]
    if end > T:
        raise ValueError("Context length exceeded")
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


def loss_and_grad(p, x, y, backward=False, trace=False, *, weights=None):
    """Optional per-target weights keep the original denominator, including zeros."""
    D = p["E"].shape[1]
    logits, _, saved = forward(p, x, trace=trace)
    prob = softmax(logits)
    correct = np.take_along_axis(prob, y[..., None], axis=-1)
    # Stable log-sum-exp avoids log(0) for very unlikely targets.
    shifted = logits - logits.max(axis=-1, keepdims=True)
    target = np.take_along_axis(shifted, y[..., None], axis=-1)
    losses = np.log(np.exp(shifted).sum(axis=-1, keepdims=True)) - target
    if weights is not None:
        weights = np.asarray(weights)
        if weights.shape != y.shape:
            raise ValueError("Expected one weight per target")
        losses *= weights[..., None]
    loss = losses.mean()

    if trace:
        print("P(target after first ?)", correct[0, 8, 0], "mean loss", loss)
    if not backward:
        return loss, prob
    h, q, k, v, a, r, m, z = saved
    # Differentiate mean cross-entropy at every position.
    dl = prob.copy()
    np.put_along_axis(dl, y[..., None], correct - 1, axis=-1)
    if weights is not None:
        dl *= weights[..., None]
    dl /= y.size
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
    g["P"] = np.zeros_like(p["P"])
    g["P"][: x.shape[1]] = dh.sum(0)
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], x, dh)
    return g
