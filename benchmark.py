"""Compare full-prefix and cached greedy decoding on the same saved weights."""

import csv
import time
import numpy as np
from model import forward
from train_text import ROOT, T, VOCAB, corpus, windows


def bigram():
    train, valid = corpus()
    counts = np.full((len(VOCAB), len(VOCAB)), 0.1)
    np.add.at(counts, (train[:-1], train[1:]), 1)
    probs = counts / counts.sum(1, keepdims=True)
    x, y = windows(valid, np.arange(0, len(valid) - T, T))
    return -np.log(probs[x, y]).mean()


def decode(p, prompt, n, cached):
    history = prompt
    cache = None
    outputs = []
    for _ in range(n):
        inputs = history if cache is None else history[:, -1:]
        logits, kv, _ = forward(p, inputs, cache)
        outputs.append(logits[:, -1].copy())
        history = np.concatenate(
            (history, logits[:, -1].argmax(-1, keepdims=True)), axis=1
        )
        if cached:
            cache = kv
    return (
        history,
        np.stack(outputs, axis=1),
        sum(a.nbytes for a in cache) if cached else 0,
    )


def measure(p, prompt, n):
    ids, a, _ = decode(p, prompt, n, False)
    other, b, size = decode(p, prompt, n, True)
    np.testing.assert_array_equal(ids, other)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    for _ in range(5):
        for mode in (False, True):
            decode(p, prompt, n, mode)
    times = [[], []]
    repeats = 20
    for trial in range(9):
        for mode in (False, True) if trial % 2 == 0 else (True, False):
            start = time.perf_counter_ns()
            for _ in range(repeats):
                decode(p, prompt, n, mode)
            times[mode].append((time.perf_counter_ns() - start) / repeats / 1e6)
    full, cache = np.median(times, axis=1)
    tokens = n * len(prompt)
    return [
        len(prompt),
        prompt.shape[1],
        n,
        round(full, 5),
        round(cache, 5),
        round(full / cache, 3),
        round(tokens * 1000 / full),
        round(tokens * 1000 / cache),
        size,
        float(np.max(np.abs(a - b))),
    ]


if __name__ == "__main__":
    out = ROOT / "results"
    with np.load(out / "text_model.npz") as weights:
        p = dict(weights)
    print("Bigram validation NLL", bigram())
    valid = corpus()[1]
    with (out / "benchmark.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "batch prompt generated full_ms cache_ms speedup full_tok_s cache_tok_s final_kv_bytes max_abs_error".split()
        )
        for batch in (1, 4):
            for length in (4, 16, 32):
                prompt = np.stack(
                    [valid[i * 64 : i * 64 + length] for i in range(batch)]
                )
                row = measure(p, prompt, 16)
                print(*row, flush=True)
                writer.writerow(row)
