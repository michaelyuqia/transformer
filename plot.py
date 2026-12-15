"""Optional figure refresh with Matplotlib."""

import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from benchmark import bigram
from train_text import ROOT

out = ROOT / "results"


def read(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


loss = read("loss.csv")
bench = read("benchmark.csv")
mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "transformer",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "text.color": "#21304a",
    }
)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
for ax in (a, b):
    ax.grid(axis="y", color="#e4eaf0")
    ax.set_axisbelow(True)
for key, label, color in [
    ("train_probe_nll", "Train probe", "#087f78"),
    ("validation_nll", "Validation", "#384eaa"),
]:
    a.plot(
        [int(r["step"]) for r in loss],
        [float(r[key]) for r in loss],
        color=color,
        label=label,
        lw=2,
    )
a.axhline(bigram(), ls="--", color="#a45221", label="Bigram validation")
a.set(
    title="Next-character prediction",
    xlabel="Adam updates",
    ylabel="Mean loss (nats / character)",
    xticks=[0, 500, 1000, 1500, 2000],
)
a.legend(frameon=False)
for batch, offset, color in [("1", -0.18, "#087f78"), ("4", 0.18, "#384eaa")]:
    rows = [r for r in bench if r["batch"] == batch]
    bars = b.bar(
        [i + offset for i in range(len(rows))],
        [float(r["speedup"]) for r in rows],
        width=0.34,
        color=color,
        label="Batch " + batch,
    )
    b.bar_label(bars, fmt="%.2fx", padding=3)
b.set(
    title="KV cache · 16 generated characters",
    xlabel="Prompt length (characters)",
    ylabel="Full-prefix time / cached time",
    ylim=(0, max(float(r["speedup"]) for r in bench) * 1.22),
)
b.set_xticks([0, 1, 2], ["4", "16", "32"])
b.legend(frameon=False)
fig.savefig(out / "run.svg", metadata={"Date": None})
