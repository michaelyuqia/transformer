"""Synthetic hotel tickets. Run python3 -m provenire.experiment from the project root."""

from pathlib import Path
import csv
import numpy as np
from model import initialize, forward, loss_and_grad, softmax

ROOT = Path(__file__).resolve().parent / "hotel"
# Hotel policy for the exercise. Position within a row sets the unrelated control.
ISSUES = {
    "dirt": ["dirty", "grimy", "dusty", "greasy"],
    "stain": ["stained", "smudged", "marked", "spotted"],
    "damage": ["broken", "cracked", "chipped", "damaged"],
    "loose_fitting": ["loose", "wobbly", "unstable", "detached"],
}
TEAMS = ["housekeeping", "maintenance"]
FIXTURES = ["sink", "mirror", "bathtub", "shelf"]
VOCAB = (
    ["the", "is", "department?", "issue?"]
    + FIXTURES
    + TEAMS
    + list(ISSUES)
    + sum(ISSUES.values(), [])
)
ID = {word: i for i, word in enumerate(VOCAB)}
ARMS = ("useful", "unrelated", "routing_only")


def ticket(fixture, word, question, answer):
    return [ID[w] for w in ("the", fixture, "is", word, question, answer)]


def dataset(arm, split, reverse=False):
    """Split A=0, B=1. Tag vocabulary stays fixed when target IDs reverse."""
    if arm not in ARMS or split not in (0, 1):
        raise ValueError("Invalid condition")
    routes, tags, held = [], [], []
    labels = list(ISSUES)[::-1] if reverse else list(ISSUES)
    for group, words in enumerate(ISSUES.values()):
        for index, word in enumerate(words):
            routed = (index + group) % 2 == split
            tag = labels[index if arm == "unrelated" else group]
            for f, fixture in enumerate(FIXTURES):
                row = ticket(fixture, word, "department?", TEAMS[group // 2])
                if routed:
                    routes.append(row)
                if f < 2:
                    tags.append(ticket(fixture, word, "issue?", tag))
                elif not routed:
                    held.append(row)
    return tuple(np.array(rows) for rows in (routes, tags, held))


def metrics(p, rows):
    z = forward(p, rows[:, :-1])[0][:, -1]
    y = rows[:, -1]
    prob = softmax(z)[np.arange(len(y)), y]
    teams = np.array([ID[t] for t in TEAMS])
    choice = teams[z[:, teams].argmax(1)]
    return -np.log(prob).mean(), (z.argmax(1) == y).mean(), (choice == y).mean()


def run(seed, split, arm, reverse=False, observe=None):
    routes, tags, held = dataset(arm, split, reverse)
    p = initialize(len(VOCAB), 5, 32, seed)
    rng = np.random.default_rng(1000 + seed)
    schedule = rng.integers(0, 32, size=(400, 2, 8))
    for step in range(401):
        if step % 25 == 0:
            if observe is not None:
                observe(step, p)
            loss, acc, forced = metrics(p, held)
            tag_acc = metrics(p, tags)[1] if arm != "routing_only" else ""
            yield [
                seed,
                split,
                arm,
                int(reverse),
                step,
                loss,
                acc,
                forced,
                metrics(p, routes)[1],
                tag_acc,
            ]
        if step == 400:
            break
        a, b = schedule[step]
        secondary = routes[a] if arm == "routing_only" else tags[b]
        batch = np.concatenate([routes[a], secondary])
        g = loss_and_grad(p, batch[:, :-1], batch[:, 1:], True)
        for key in p:
            p[key] -= 0.15 * g[key]


def main():
    with (ROOT / "metrics.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "seed split arm reverse step nll accuracy two_choice routed_accuracy tag_accuracy".split()
        )
        for seed in range(10):
            for split in (0, 1):
                for arm in ARMS:
                    for flip in [False] if arm == "routing_only" else [False, True]:
                        out.writerows(run(seed, split, arm, flip))
            print("Finished seed", seed, flush=True)


if __name__ == "__main__":
    main()
