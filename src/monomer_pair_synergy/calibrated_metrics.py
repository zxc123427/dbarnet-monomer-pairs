"""Matched resource-cluster comparisons for the calibrated OOF matrix."""

from collections import Counter, defaultdict
from statistics import fmean

import numpy as np

from .benchmark_metrics import PROTOCOL, _errors, signal_statistics
from .calibrated_training import MODELS


def _interval(groups, protocol, *, squared=False):
    """Resample whole resource clusters, weighting every resampled observation equally."""
    if len(groups) < 2:
        return None
    replicates = protocol["bootstrap_replicates"]
    if type(replicates) is not int or replicates < 1:
        raise ValueError("positive bootstrap replicate count required")
    counts = np.array([len(values) for values in groups])
    sums = np.array([sum(values) for values in groups])
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    batch = min(1000, max(1, 1_000_000 // len(groups)))
    samples = []
    for i in range(0, replicates, batch):
        indices = rng.integers(len(groups), size=(min(batch, replicates - i), len(groups)))
        means = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
        samples.extend(np.sqrt(means) if squared else means)
    return np.quantile(samples, [.025, .975]).tolist()


def _clusters(rows, cluster, value):
    groups = defaultdict(list)
    for row in rows:
        groups[row[cluster]].append(value(row))
    return [groups[key] for key in sorted(groups)]


def paired_delta(rows, model, baseline, cluster, protocol=PROTOCOL, *, exact=False):
    """Restrict both error series to identical OOF records before resampling."""
    paired = [row for row in rows if row["models"][model]["prediction"] is not None
              and (row["b1_scoring_reference"] if exact else row["models"][baseline]["prediction"]) is not None]
    groups = _clusters(paired, cluster, lambda row: (
        abs(row["models"][model]["prediction"] - row["truth"])
        - abs((row["b1_scoring_reference"] if exact else row["models"][baseline]["prediction"]) - row["truth"])))
    ci = _interval(groups, protocol)
    return {"n": len(paired), "clusters": len(groups),
            "delta_mae": fmean(value for group in groups for value in group) if paired else None,
            "ci95": ci, "ci_unavailable": None if ci else "fewer_than_two_clusters",
            "significantly_better": bool(ci and ci[1] < 0 and
                                         len(groups) >= protocol["minimum_independent_clusters"])}


def _absolute(rows, name, cluster, protocol):
    truth = [r["truth"] for r in rows]
    pred = [r["models"][name]["prediction"] for r in rows]
    by_resource = _clusters(rows, cluster, lambda r: abs(r["models"][name]["prediction"] - r["truth"]))
    mae = _interval(by_resource, protocol)
    rmse = _interval([[e**2 for e in group] for group in by_resource], protocol, squared=True)
    return _errors(truth, pred) | {"mae_ci95": mae, "rmse_ci95": rmse, "clusters": len(by_resource),
                                 "ci_unavailable": None if mae else "fewer_than_two_clusters"}


def summarize_oof(rows, protocol=PROTOCOL):
    groups, seen = defaultdict(list), set()
    for row in rows:
        key = tuple(row[k] for k in ("strategy", "seed", "mode"))
        identity = (*key, row["fold"], row["observation"])
        if identity in seen or set(row["models"]) != set(MODELS):
            raise ValueError("invalid calibrated OOF matrix")
        seen.add(identity)
        # JSON/TSV persists member keys as an array. Resource statistics use a hashable key.
        row = row | {"pair": tuple(row["pair"])}
        groups[(*key, "endpoint", row["endpoint"])].append(row)
        groups[(*key, "all", "")].append(row)
    report = []
    for (strategy, seed, mode, scope, endpoint), selected in sorted(groups.items()):
        cluster = "study_cluster" if strategy == "split-3" else "pair_cluster"
        exact = [r for r in selected if r["tier"] in {"A", "B"} and r["b1_scoring_reference"] is not None]
        residual_eligible = [r for r in exact if r["true_residual"] is not None]
        common = [r for r in selected if all(r["models"][name]["prediction"] is not None for name in MODELS)]
        # B1 is inherently unavailable for Tier-C and blinded routes. Keep both
        # all-model and prediction-only common coverage visible.
        common_predictive = [r for r in selected if all(
            r["models"][name]["prediction"] is not None for name in MODELS if name != "B1")]
        support = Counter(r["tier"] for r in selected)
        residual_ids = {(r["fold"], r["observation"]) for r in residual_eligible}
        signal_rows = [r if (r["fold"], r["observation"]) in residual_ids or r["true_residual"] is None
                       else r | {"true_residual": None} for r in selected]
        for name in MODELS:
            present = [r for r in selected if r["models"][name]["prediction"] is not None]
            predictive = common if name == "B1" else common_predictive
            signal = signal_statistics(signal_rows, name, protocol)
            signal = {k: v for k, v in signal.items() if not k.startswith("top_k")}
            comparisons = {base: paired_delta(selected, name, base, cluster, protocol)
                           for base in ("B0", "B2", "M-Main") if base != name}
            delta_b1 = paired_delta(exact, name, "B1", cluster, protocol, exact=True)
            report.append({
                "strategy": strategy, "seed": seed, "mode": mode, "scope": scope, "endpoint": endpoint,
                "model": name, "cluster_by": cluster, "n_all": len(selected), "n_common": len(common),
                "n_common_predictive": len(common_predictive), "tiers": dict(support),
                "n_exact": len(exact), "n_exact_residual": len(residual_eligible),
                "n_exact_with_b1_forward": sum(r["models"]["B1"]["prediction"] is not None for r in exact),
                "missing": dict(Counter(r["models"][name]["reason"] for r in selected
                                        if r["models"][name]["prediction"] is None)),
                "exact_unavailable": dict(Counter(
                    r.get("b1_forward_unavailable") or "no_exact_scoring_reference"
                    for r in selected if r["b1_scoring_reference"] is None)),
                "all": _absolute(present, name, cluster, protocol),
                "common": _absolute(common, name, cluster, protocol),
                "common_predictive": _absolute(predictive, name, cluster, protocol),
                "signal": signal, "paired": comparisons, "paired_b1_exact_ab": delta_b1,
            })
    return report


def qualification(summaries, protocol=PROTOCOL, *, formal_replay=()):
    """Select by the registered Split-1 comparison, with a separate release gate."""
    by_model = defaultdict(dict)
    for row in summaries:
        if row["strategy"] == "split-1" and row["mode"] == protocol["rank_mode"] and row["scope"] == "all":
            by_model[row["model"]][row["seed"]] = row
    gates = {}
    for name in ("M-Main", "M-Hybrid"):
        seed_rows = by_model[name]
        failures, collapse, hybrid_wins = {}, [], []
        for seed in protocol["seeds"]:
            row = seed_rows.get(seed)
            if row is None:
                failures[str(seed)] = ["missing_split_1_summary"]
                continue
            reasons = []
            for base in ("B0", "B2"):
                pair = row["paired"][base]
                if not row["n_all"] or pair["n"] != row["n_all"]:
                    reasons.append(f"{base}:incomplete_paired_coverage")
                elif pair["clusters"] < protocol["minimum_independent_clusters"]:
                    reasons.append(f"{base}:insufficient_independent_clusters")
                elif not pair["significantly_better"]:
                    reasons.append(f"{base}:ci_upper_not_below_zero")
            if reasons:
                failures[str(seed)] = reasons
            ratio = row["signal"]["var_ratio"]
            if ratio is None or ratio < protocol["variance_ratio_threshold"]:
                collapse.append(seed)
            hybrid = row["paired"].get("M-Main")
            if hybrid and hybrid["n"] == row["n_all"] and hybrid["significantly_better"]:
                hybrid_wins.append(seed)
        gates[name] = {"rank_eligible": not failures, "comparison_failures": failures,
                       "variance_failures": collapse, "independent_loading": name in formal_replay,
                       "release_eligible": not failures and not collapse and name in formal_replay,
                       "significantly_better_than_main_all_seeds": set(hybrid_wins) == set(protocol["seeds"])}
    main, hybrid = gates["M-Main"], gates["M-Hybrid"]
    winner = ("M-Hybrid" if hybrid["rank_eligible"] and
              (not main["rank_eligible"] or hybrid["significantly_better_than_main_all_seeds"])
              else "M-Main" if main["rank_eligible"] else None)
    return {"rank_eligible": winner is not None, "selected_model": winner, "by_model": gates,
            "release_eligible": bool(winner and gates[winner]["release_eligible"])}
