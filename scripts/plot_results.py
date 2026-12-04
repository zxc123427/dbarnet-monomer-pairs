"""Regenerate the paper repository figures from the released TSV tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#225780", "#cf6f39", "#478878", "#846799"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "font.size": 10})


def table(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(ROOT / "figures" / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def held_out():
    rows = [r for r in table("benchmark.tsv") if r["model"] == "M-Main"
            and r["seed"] == "ensemble" and r["scope"] == "all"]
    fig, ax = plt.subplots(figsize=(6.3, 3.6), layout="constrained")
    for i, (mode, label) in enumerate([("chem_only", "Chemistry only"),
                                       ("bio_assisted", "Biology assisted")]):
        values = [next(float(r["mae"]) for r in rows if r["mode"] == mode
                       and r["strategy"] == split) for split in ("split-1", "split-3")]
        bars = ax.bar([x + (i - .5) * .34 for x in (0, 1)], values,
                      width=.32, color=COLORS[i], label=label)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xticks=[0, 1], xticklabels=["Held-out pair (n = 221)", "Held-out study (n = 58)"],
           ylabel="Mean absolute error (log₂ response)", ylim=(0, 1.32))
    ax.legend(frameon=False, loc="upper left")
    save(fig, "held-out-performance")


def forecasts():
    rows = [r for r in table("higher_order_stability_summary.tsv") if r["mode"] == "bio_assisted"]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6), sharey=True, layout="constrained")
    for ax, cell in zip(axes, ("RAW264.7", "THP-1")):
        for size, color in zip(range(2, 6), COLORS):
            subset = sorted((r for r in rows if r["cell"] == cell and int(r["M"]) == size),
                            key=lambda r: float(r["dose_uM"]))
            ax.plot([float(r["dose_uM"]) for r in subset], [float(r["y_comb_pred"]) for r in subset],
                    marker="o", color=color, label=f"{size} members")
        ax.set(title=cell, xlabel="Dose per member (µM)", xticks=[1, 10, 25])
    axes[0].set_ylabel("Mean predicted log₂ response")
    axes[1].legend(frameon=False)
    save(fig, "combination-forecasts")


if __name__ == "__main__":
    held_out()
    forecasts()
