"""Rebuild the three DBARNet panels from the feasibility report (English labels)."""
import csv
import gzip
from collections import defaultdict
from statistics import fmean, stdev

import numpy as np
from plot_results import ROOT, plt, save, table

AXES = {"IL1B": "IL-1β", "NO_INOS": "NO/iNOS", "PGE2_COX2": "PGE₂/COX-2",
        "IL6": "IL-6", "NFKB": "NF-κB", "TNF": "TNF-α", "CHEMOKINE": "Chemokine"}
BLUES = ["#b9cbd8", "#84afc8", "#3890bd", "#104876"]
MODELS = ["B0", "B2", "M-Dense32", "M-Main"]
LABELS = ["Endpoint mean", "Deep Sets", "Dense bottleneck", "DBARNet"]


def benchmark():
    return {(r["model"], r["scope"]): r for r in table("benchmark.tsv")
            if (r["strategy"], r["mode"], r["seed"]) == ("split-1", "bio_assisted", "ensemble")}


def performance(metrics):
    scopes = ["axis_" + key for key in list(AXES)[:5]] + ["all"]
    names = list(AXES.values())[:5] + ["All"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    x = np.arange(len(scopes))
    for i, model in enumerate(MODELS):
        rows = [metrics[model, scope] for scope in scopes]
        values = [float(r["mae"] or "nan") for r in rows]
        rho = [float(r["response_spearman"] or "nan") for r in rows]
        bars = left.bar(x + (i - 1.5) * .2, values, .19, color=BLUES[i], label=LABELS[i])
        if model == "M-Main":
            left.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        right.scatter(rho, x, color=BLUES[i], s=45, edgecolor="white", zorder=3)
    left.set(xticks=x, xticklabels=names, ylabel="Mean absolute error (log₂ response)",
             title="A   Held-out prediction error", ylim=(0, 1.62))
    right.axvline(0, color="#a5b5c2", lw=1)
    right.set(yticks=x, yticklabels=names, xlabel="Spearman ρ", xlim=(-1.06, 1.06),
              title="B   Total-response rank correlation")
    right.invert_yaxis()
    right.grid(axis="y", color="#e5edf2")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    save(fig, "baseline-comparison")


def agreement(metrics):
    grouped = defaultdict(list)
    with gzip.open(ROOT / "results/oof_predictions.tsv.gz", "rt") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if (r["model"], r["strategy"], r["mode"]) == ("M-Main", "split-1", "bio_assisted"):
                grouped[r["observation"]].append(r)
    points = defaultdict(list)
    for rows in grouped.values():
        assert len(rows) == 3 and {r["seed"] for r in rows} == {"17", "43", "91"}
        assert len({(r["truth"], r["axis"]) for r in rows}) == 1
        points[rows[0]["axis"]].append((float(rows[0]["truth"]), fmean(float(r["prediction"]) for r in rows)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.1), layout="constrained")
    bounds = np.array([-5.35, 2.35])
    left.fill_between(bounds, bounds - .5, bounds + .5, color="#eaf3fa")
    left.plot(bounds, bounds, "--", color="#48769a", lw=1.3)
    cells = []
    order = ["PGE2_COX2", "NFKB", "IL1B", "NO_INOS", "IL6", "TNF", "CHEMOKINE"]
    for key, color in zip(order, ["#06477a", "#153e6c", "#408fbe", "#196ea4", "#248e98", "#75b2d3", "#9bb5c6"]):
        obs, pred = np.array(points[key]).T
        row = metrics["M-Main", "axis_" + key]
        assert len(obs) == int(row["n"]) and np.isclose(np.abs(obs - pred).mean(), float(row["mae"]))
        left.scatter(obs, pred, s=28, color=color, edgecolor="white", linewidth=.35, alpha=.84, label=AXES[key])
        cells.append([AXES[key], len(obs), f"{stdev(obs):.2f}", f"{float(row['mae']):.2f}",
                      f"{float(row['response_spearman']):.2f}"])
    left.set(xlim=bounds, ylim=bounds, aspect="equal", xlabel="Measured response (log₂ fold change)",
             ylabel="Predicted response (log₂ fold change)", title=f"A   Held-out pairs (n = {len(grouped)})")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=7, fontsize=9, frameon=False)
    right.axis("off")
    right.set_title("B   Performance by inflammatory axis")
    t = right.table(cellText=cells, colLabels=["Axis", "n", "Obs. SD", "MAE", "ρ"],
                    cellLoc="center", bbox=[0, .08, 1, .83], colWidths=[.30, .13, .23, .17, .17])
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#146596" if i == 0 else ["#ecf3f7", "#f7fafb"][i % 2])
        if i == 0:
            cell.get_text().set_color("white")
    save(fig, "prediction-agreement")


def combinations():
    groups = {"黄芩生地三元": "Huangqin–Shengdi triples", "当归×生地扩展": "Danggui–Shengdi (extended)",
              "黄芩内圈": "Within Huangqin", "黄芩×生地": "Huangqin–Shengdi",
              "骨碎补×金银花": "Gusuibu–Jinyinhua", "金银花×甘草": "Jinyinhua–Gancao",
              "当归×生地": "Danggui–Shengdi", "丹参×生地扩展": "Danshen–Shengdi (extended)",
              "丹参×生地": "Danshen–Shengdi"}
    cols = ["NO_INOS", "PGE2_COX2", "TNF", "IL1B", "IL6", "NFKB"]
    values = defaultdict(list)
    for r in table("herb_pair_head_to_head.tsv"):
        if r["mode"] == "bio_assisted":
            values[r["group"], r["axis"]].append(float(r["y_comb_pred"]))
    assert all(len(values[g, a]) == 6 for g in groups for a in cols)
    matrix = np.array([[fmean(values[g, a]) for a in cols] for g in groups])
    matrix = np.column_stack((matrix, matrix.mean(axis=1)))
    pairs = ["Z-Ligustilide + Catalpol", "Naringin + Luteolin", "Tanshinone IIA + Catalpol",
             "Naringenin + Luteolin", "trans-Ferulic acid + Catalpol", "Salvianolic acid B + Catalpol"]
    detail = defaultdict(list)
    for r in table("herb_pair_comparison_forecast.tsv"):
        if r["mode"] == "bio_assisted":
            detail[r["members"]].append(float(r["y_comb_pred"]))
    assert all(len(detail[p]) == 36 for p in pairs)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.55, 1]})
    left.imshow(matrix, cmap="Blues_r", aspect="auto", vmin=-2.55, vmax=-.25)
    left.set(yticks=range(len(groups)), yticklabels=groups.values(), xticks=range(7),
             xticklabels=[AXES[a] for a in cols] + ["Mean"], title="A   Compound groups by inflammatory axis")
    left.tick_params(axis="x", labelrotation=30)
    for (i, j), v in np.ndenumerate(matrix):
        left.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < -1.55 else "#102c41")
    means = [fmean(detail[p]) for p in pairs]
    bars = right.barh(pairs, means, color=BLUES[-1])
    right.invert_yaxis()
    right.set(xlim=(-1.55, 0), xlabel="Mean predicted log₂ response", title="B   Representative compound pairs")
    right.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    save(fig, "compound-response-matrix")


if __name__ == "__main__":
    scores = benchmark()
    performance(scores)
    agreement(scores)
    combinations()
