"""Hold the same PLY patch fixed and change only the linked observation."""

import numpy as np
from .geometry import ROOT, measure
from .experiment import ID, ANSWERS, build, run, forward, softmax, prompt


def intervention(p, rows):
    inputs = prompt(rows, "scan")

    def predictions(token):
        x = inputs.copy()
        x[:, 3] = ID[token]
        probs = softmax(forward(p, x)[0][:, -1])
        return probs[:, [ID[a] for a in ANSWERS]]

    return [predictions(t) for t in ("missing", "visible", "absent")]


def main():
    train, test = build()
    xyz = np.loadtxt(ROOT / "straight.ply", skiprows=8)
    shape, depth, angle = measure(xyz)
    key = [ID[shape], ID[f"{depth}mm"], ID[f"{angle}deg"]]
    sample = np.where((test[:, :3] == key).all(1))[0][0]
    print("Synthetic patch / 模拟点云", len(xyz), shape, depth, "mm", angle, "deg")
    scores = []

    def observe(step, p):
        if step == 400:
            scores.append(intervention(p, test))

    for seed in range(10):
        list(run(train, test, seed, "linked", observe))
    # Average probabilities across seeds for display only. Decisions below are per seed.
    scores = np.asarray(scores)
    for label, prob in zip(
        ["No record / 无记录", "Mark visible / 旧照可见", "Mark absent / 旧照未见"],
        scores.mean(axis=0)[:, sample],
    ):
        print(
            f"{label}  P(intentional / 有意设计) {prob[0]:.1%}  P(later / 后期出现) {prob[1]:.1%}"
        )
    choices = scores.argmax(-1)
    print(
        "Two-class prediction changed / 两种照片记录导致改判的比例",
        f"{(choices[:,1]!=choices[:,2]).mean():.2%}",
    )
    print("Simulated histories only. / 不能作为真实艺术品的鉴定依据。")


if __name__ == "__main__":
    main()
