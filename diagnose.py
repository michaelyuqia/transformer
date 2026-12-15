"""Locate the gap between answer accuracy and all-token loss."""

import numpy as np
import lab


def report():
    x, y = lab.batch(lab.test)
    probs = lab.softmax(lab.forward(x)[0])
    losses = -np.log(np.take_along_axis(probs, y[..., None], axis=-1)).mean(axis=(0, 2))
    print("Held-out mean losses by position", losses.round(4))
    print("First color loss", losses[1], "answer color loss", losses[8])
    print("Fraction of total loss from first color", losses[1] / losses.sum())


for step in range(801):
    if step in (50, 200, 800):
        print("Step", step)
        report()
    if step < 800:
        gradients = lab.objective(lab.train, True)
        lab.update(gradients)
