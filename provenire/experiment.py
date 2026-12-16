"""Run from the repository root with python3 -m provenire.experiment."""

import csv
from pathlib import Path
import numpy as np
from model import initialize, loss_and_grad, forward, softmax

ROOT = Path(__file__).resolve().parent
FORMS = "bowl vase plate cup".split()
TECH = "coiling slab_building incising stamping".split()
FAMILIES = ["building", "marking"]
# Synthetic descriptors only. The rule is a convention for this test.
CUES = [
    "spiral_ridge rope_seam coil_join stacked_rolls",
    "panel_edge slab_joint flat_panel sheet_join",
    "cut_line carved_arc scratched_line etched_groove",
    "seal_imprint pressed_star repeated_stamp impressed_dot",
]
CUES = [word for group in CUES for word in group.split()]
WORDS = FORMS + CUES + TECH + FAMILIES + ["technique?", "family?"]
ID = {word: i for i, word in enumerate(WORDS)}
ARMS = ("aligned", "unrelated")


def dataset(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    train, held = [], []
    for i, cue in enumerate(CUES):
        technique, j = divmod(i, 4)
        family = technique // 2 if arm == "aligned" else j % 2
        for f, form in enumerate(FORMS):
            pair = [
                [ID[form], ID[cue], ID[q], ID[a]]
                for q, a in [
                    ("technique?", TECH[technique]),
                    ("family?", FAMILIES[family]),
                ]
            ]
            (held if f == (technique + j) % 4 else train).append(pair)
    return np.array(train), np.array(held)


def score(p, rows, choices):
    logits = forward(p, rows[:, :-1])[0][:, -1]
    prob = softmax(logits)
    ans = rows[:, -1]
    selected = prob[np.arange(len(rows)), ans]
    mass = prob[:, [ID[c] for c in choices]].sum(1)
    return (
        -np.log(selected).mean(),
        (prob.argmax(1) == ans).mean(),
        mass.mean(),
        -np.log(selected / mass).mean(),
    )


def schedule(seed):
    return np.random.default_rng(1000 + seed).integers(0, 48, size=(500, 12))


def run(seed, arm):
    train, held = dataset("aligned" if arm == "repeat" else arm.removesuffix("_flip"))
    if arm.endswith("_flip"):
        for split in (train, held):
            split[:, 1, -1] = sum(ID[w] for w in FAMILIES) - split[:, 1, -1]
    if arm == "repeat":
        train[:, 1] = train[:, 0]  # same target budget, no family question
    p = initialize(len(WORDS), 3, 32, seed)
    batches = schedule(seed)
    for step in range(501):
        if step % 25 == 0:
            loss, acc, mass, conditional = score(p, held[:, 0], TECH)
            train_loss, train_acc, *_ = score(p, train[:, 0], TECH)
            family_acc = (
                score(p, held[:, 1], FAMILIES)[1] if arm != "repeat" else float("nan")
            )
            yield [
                seed,
                arm,
                step,
                loss,
                acc,
                mass,
                conditional,
                train_loss,
                train_acc,
                family_acc,
            ]
        if step == 500:
            break
        rows = train[batches[step]].reshape(-1, 4)
        grads = loss_and_grad(p, rows[:, :-1], rows[:, 1:], True)
        for name in p:
            p[name] -= 0.15 * grads[name]


def save(filename, arms):
    with (ROOT / filename).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            "seed arm step nll accuracy technique_mass conditional_nll train_nll train_accuracy family_accuracy".split()
        )
        for seed in range(10):
            for arm in arms:
                writer.writerows(run(seed, arm))


if __name__ == "__main__":
    save("metrics.csv", ARMS)
    save("exploratory.csv", ["repeat"])
    save("swapped.csv", ["aligned_flip", "unrelated_flip"])
