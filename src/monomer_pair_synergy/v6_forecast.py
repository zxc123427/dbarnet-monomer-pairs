"""Run the same contexts and doses through every eligible v6 Split-1 M-Main fold."""

import json
import math
from collections import Counter, defaultdict
from itertools import product
from statistics import mean, median, pstdev

import numpy as np
import torch

from . import v4_ranking as rk
from .audit import sha, write_table
from .public_audit import save
from .v4_training import _load
from .v6_audit import RUN, load_data

PAIR = "v6_herb_pair_comparison_forecast.tsv"
HEAD = "v6_herb_pair_head_to_head.tsv"
HIGH = "v6_higher_order_combo_forecast.tsv"
STABLE = "v6_higher_order_stability_summary.tsv"


def registry():
    combos = []

    def add(group, seq):
        combos.extend((group, tuple(names)) for names in seq)

    honeysuckle = ("Chlorogenic acid", "Luteolin")
    rehmannia = ("Catalpol", "Acteoside")
    add("骨碎补×金银花", product(("Naringin", "Naringenin"), honeysuckle))
    add("骨碎补×金银花参照", product(("Kaempferol",), honeysuckle))
    add(
        "丹参×生地",
        product(
            (
                "Salvianolic acid B",
                "Rosmarinic acid",
                "Protocatechuic acid",
                "Danshensu",
            ),
            rehmannia,
        ),
    )
    add("当归×生地", product(("trans-Ferulic acid",), rehmannia))
    for name, herb in [("Tanshinone IIA", "丹参"), ("Z-Ligustilide", "当归")]:
        add(herb + "×生地扩展", product((name,), rehmannia))
    add(
        "黄芩×生地",
        product(
            ("Baicalin", "Baicalein", "Wogonin", "Wogonoside", "Oroxylin A"), rehmannia
        ),
    )
    add("黄芩内圈", product(("Baicalein",), ("Wogonin", "Baicalin", "Oroxylin A")))
    add("黄芩生地三元", product(("Baicalein",), ("Baicalin", "Wogonin"), rehmannia))
    add("金银花×甘草", product(honeysuckle, ("Glycyrrhizin",)))
    b, c, h, n, s, f, g, r, l = (
        "Baicalein",
        "Catalpol",
        "Chlorogenic acid",
        "Naringenin",
        "Salvianolic acid B",
        "trans-Ferulic acid",
        "Glycyrrhizin",
        "Rosmarinic acid",
        "Luteolin",
    )
    add(
        "压力测试",
        [
            (b, c),
            (n, h),
            (s, c),
            (f, c),
            (b, c, h),
            (n, h, g),
            (s, c, b),
            (f, c, b),
            (r, c, l),
            (f, c, l),
            (b, c, h, g),
            (b, c, h, n),
            (b, c, h, s),
            (b, c, h, f),
            (b, c, h, n, s),
            (b, c, h, n, f),
            (b, c, h, g, r),
        ],
    )
    return combos


def attention(model, z):
    """Use the live interaction projections on an unpadded positive-dose batch."""
    dif = model.interaction.proj_diff_attn(z)
    a, b = torch.triu_indices(z.shape[1], z.shape[1], offset=1)
    w = ((dif[:, a] * dif[:, b]).sum(-1) * model.interaction.scale).softmax(1)
    top = w.sort(1, descending=True).values
    entropy = (
        -(w * w.clamp_min(1e-30).log()).sum(1) / math.log(w.shape[1])
        if w.shape[1] > 1
        else w[:, 0] * 0
    )
    return torch.stack([entropy, top[:, 0], top[:, :2].sum(1)], dim=1)


def table(output, name, rows):
    write_table(output / name, rows, tuple(rows[0]))


@torch.no_grad()
def forecast(output=RUN, data=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if data is None:
        data = load_data()
    roles = {r["name"].lower(): r for r in data.roles}
    lookup = {r["inchikey"]: r for r in roles.values() if r["inchikey"]}
    meta = defaultdict(list)
    grid = {}
    for group, names in registry():
        keys = tuple(roles[n.lower()]["inchikey"] for n in names)
        for dose in (1.0, 10.0, 25.0):
            t = rk.Treatment(
                group, tuple(sorted(keys)), (dose,) * len(keys), dose, "equal"
            )
            grid[t.id] = t
            meta[t.id].append((group, names, keys))
    grid = list(grid.values())
    keys = {k for t in grid for k in t.keys}
    members = {
        k: rk.Member(
            lookup[k]["seed_id"], k, 0.0, True, {"smiles": lookup[k]["smiles"]}
        )
        for k in keys
    }
    files = _load(RUN / "training_manifest.json")["files"]
    records = []
    for p in sorted((RUN / "shards").glob("*-split-1-*.json")):
        record = _load(p)
        model = record["models"][rk.MODEL]
        if model["status"] == "trained":
            records.append((rk.coerce_fold(record["fold"]), model["checkpoint"]))
    train_ids = {rid for fold, _ in records for rid in fold.train}
    contexts = {}
    for cell, label in [("RAW264.7", "raw264.7"), ("THP-1", "thp-1")]:
        ids = [
            rid
            for rid in train_ids
            if (
                rk._label(data.observations[rid].raw["condition"]["model"]) or ""
            ).startswith(label)
            and (
                rk._label(data.observations[rid].raw["condition"]["stimulus"]) or ""
            ).startswith("lps")
            and "+" not in str(data.observations[rid].raw["condition"]["stimulus"])
            and rk._match_time(data.observations[rid].raw["condition"]["time"])
            is not None
        ]
        contexts[cell] = rk.select_context(data, keys, ids)
    save(output / "forecast_contexts.json", {c: v[1] for c, v in contexts.items()})
    axis_counts = Counter(
        (o.keys[0], o.axis) for o in data.observations.values() if o.layer == "D2"
    )
    values = defaultdict(lambda: defaultdict(list))
    hits = defaultdict(set)
    for fold, path in records:
        if sha(RUN / path) != files[path]:
            raise ValueError(path)
        feat = rk._feature_sets(data, fold)["shared"]
        model = rk.load_checkpoint(
            RUN / path, feat, rk.MODEL, rk.TrainingConfig(), synthetic=False
        )
        chem = {k: feat._chem(m) for k, m in members.items()}
        for cell, (condition, _) in contexts.items():
            anchors = rk.fold_anchors(data, feat, keys, grid, condition)
            for k, by_dose in anchors.items():
                for d, by_axis in by_dose.items():
                    for ax, a in by_axis.items():
                        if a["match"] != "masked":
                            hits[cell, k, float(d), ax].update(
                                x["observation_id"] for x in a["sources"]
                            )
            for mode, m in product(rk.MODES, range(2, 6)):
                batch = [
                    t
                    for t in grid
                    if len(t.keys) == m
                    and (
                        mode == "bio_assisted"
                        or all(lookup[k]["family_gate1"] for k in t.keys)
                    )
                ]
                if not batch:
                    continue
                args = rk.model_inputs(
                    batch, chem, feat, condition, mode, anchors=anchors
                )
                out = model(**args, eval_mode=mode)
                stats = attention(model, out["z_dosed"]).numpy()
                for i, t in enumerate(batch):
                    for ax in rk.AXES:
                        j = rk.P9.index(ax)
                        point = [
                            out[k][i, j].item()
                            for k in ("y_comb", "y_add_pred", "delta_y_pred")
                        ]
                        values[cell, t.id, mode, ax][fold.seed].append(
                            [*point, *stats[i]]
                        )
    pairs, high = [], []
    for (cell, tid, mode, ax), by_seed in sorted(values.items()):
        if set(by_seed) != {17, 43, 91}:
            raise ValueError("incomplete seed ensemble")
        seeds = np.stack([np.mean(v, axis=0) for _, v in sorted(by_seed.items())])
        avg = seeds.mean(0)
        if not np.isfinite(seeds).all() or not np.allclose(
            avg[0] - avg[1], avg[2], atol=1e-6
        ):
            raise ValueError("invalid ensemble")
        t = next(t for t in grid if t.id == tid)
        for group, names, ordered in meta[tid]:
            counts = [axis_counts[k, ax] for k in ordered]
            matches = [
                len(hits[cell, k, t.nominal, ax]) if mode == "bio_assisted" else 0
                for k in ordered
            ]
            row = {
                "group": group,
                "members": " + ".join(names),
                "M": len(names),
                "cell": cell,
                "condition": json.dumps(contexts[cell][0], ensure_ascii=False),
                "dose_uM": t.nominal,
                "axis": ax,
                "mode": mode,
                "evidence_tier": "gate1_in_domain"
                if all(lookup[k]["family_gate1"] for k in ordered)
                else "bio_assisted_only",
                "extrapolation_tier": "exploratory_higher_order"
                if len(names) > 2
                else "binary_prediction",
                "y_comb_pred": avg[0],
                "additive_ref_pred": avg[1],
                "synergy_residual_pred": avg[2],
                "seed_std": pstdev(seeds[:, 0]),
                "residual_seed_std": pstdev(seeds[:, 2]),
                "seed_y_comb": json.dumps(seeds[:, 0].tolist()),
                "seed_residual": json.dumps(seeds[:, 2].tolist()),
                "d2_axis_counts": json.dumps(counts),
                "d2_input_hit_counts": json.dumps(matches),
                "fold_counts": json.dumps({s: len(v) for s, v in by_seed.items()}),
                "attention_normalized_entropy": avg[3],
                "attention_top1": avg[4],
                "attention_top2": avg[5],
            }
            (high if group == "压力测试" else pairs).append(row)
    table(output, PAIR, pairs)
    table(output, HIGH, high)
    aggregate(output, pairs, high)


def aggregate(output, pairs, high):
    for name, rows, fields in [
        (HEAD, pairs, ("group", "axis", "mode", "cell", "dose_uM")),
        (STABLE, high, ("M", "mode", "cell", "dose_uM")),
    ]:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[k] for k in fields)].append(row)
            if name == STABLE:
                groups[row["M"], row["mode"], "all", "pooled"].append(row)
        summary = []
        for key, items in sorted(
            groups.items(), key=lambda item: tuple(map(str, item[0]))
        ):
            result = dict(zip(fields, key), rows=len(items))
            for field in (
                "y_comb_pred",
                "additive_ref_pred",
                "synergy_residual_pred",
                "seed_std",
                "attention_normalized_entropy",
                "attention_top1",
                "attention_top2",
            ):
                result[field] = mean(r[field] for r in items)
            residual = [abs(r["synergy_residual_pred"]) for r in items]
            result.update(
                abs_residual_mean=mean(residual),
                abs_residual_median=median(residual),
                abs_residual_p95=np.quantile(residual, 0.95),
            )
            result["n_combinations"] = len({r["members"] for r in items})
            if name == HEAD:
                coverage = {}
                for r in items:
                    counts = json.loads(r["d2_axis_counts"])
                    hits = json.loads(r["d2_input_hit_counts"])
                    for member, count, hit in zip(
                        r["members"].split(" + "), counts, hits, strict=True
                    ):
                        coverage[member] = {
                            "d2_axis_count": count,
                            "selected_d2_count": hit,
                        }
                result["member_d2_coverage"] = coverage
                result["comparison_group"] = ""
                result["y_comb_minus_comparison"] = None
                opposing = {"丹参×生地": "当归×生地", "丹参×生地扩展": "当归×生地扩展"}
                if key[0] in opposing:
                    opposite = opposing[key[0]]
                    other = groups[(opposite, *key[1:])]
                    result["comparison_group"] = opposite
                    result["y_comb_minus_comparison"] = result["y_comb_pred"] - mean(
                        r["y_comb_pred"] for r in other
                    )
            else:
                result["extrapolation_tier"] = items[0]["extrapolation_tier"]
                result["min_y_comb"] = min(r["y_comb_pred"] for r in items)
                result["max_y_comb"] = max(r["y_comb_pred"] for r in items)
            summary.append(result)
        table(output, name, summary)
