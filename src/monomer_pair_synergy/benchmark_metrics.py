"""Paired OOF statistics and frozen ranking/release criteria."""

from collections import defaultdict
from math import log2, sqrt
from statistics import fmean
import re
import unicodedata

import numpy as np
from scipy.stats import spearmanr

from .baselines import DOSE_BOUNDS_UM, MODELS


PROTOCOL = {
    "seeds": [17, 43, 91],
    "bootstrap_seed": 4611,
    "bootstrap_replicates": 10_000,
    "bootstrap_clusters": "resource-connected unordered pairs or resource-connected studies for Split-3",
    "residual_threshold": log2(1.25),
    "top_k": 5,
    "variance_ratio_threshold": 0.15,
    "minimum_independent_clusters": 3,
    "dose_bounds_uM": DOSE_BOUNDS_UM,
    "dose_bucket_policy": "left-closed; both member doses unordered; exact endpoint fallback",
    "strong_synergy": "normalized response log2FC residual <= -log2(1.25)",
    "residual_endpoint_directions": {"PGE2_COX2": "lower", "IL1B": "lower", "TNF": "lower", "IL6": "lower"},
    "rank_endpoints": ["PGE2", "IL1B", "TNF", "IL6"],
    "decision_tolerance": 1e-8,
    "release_residual_coverage": "complete comparison matrix and all eligible strong rows paired with B1",
    "rank_mode": "bio_assisted",
    "tie_policy": "average Spearman ranks; Top-K slots split fractionally among ties",
    "constant_or_zero_denominator": "null with recorded reason",
    "candidate_doses_uM": [1, 5, 20],
    "candidate_context": "3D gingival tissue with explicit stimulus/background/time",
    "nearest_neighbor_threshold": 0.35,
}


def _errors(truth, predictions):
    if not truth:
        return {"n": 0, "mae": None, "rmse": None}
    errors = [guess - actual for actual, guess in zip(truth, predictions, strict=True)]
    return {"n": len(errors), "mae": fmean(map(abs, errors)),
            "rmse": sqrt(fmean(value ** 2 for value in errors))}


def spearman(truth, predictions):
    if len(truth) < 2:
        return None, "fewer_than_two_rows"
    if len(set(truth)) < 2 or len(set(predictions)) < 2:
        return None, "constant_truth_or_prediction"
    return float(spearmanr(truth, predictions).statistic), None


def paired_delta(rows, baseline, *, field="prediction", truth="truth", cluster="pair",
                 replicates=10_000, seed=4611):
    """Paired cluster bootstrap. Repeated observations retain their within-cluster weights."""
    buckets = defaultdict(list)
    for row in rows:
        model = row["models"]["DBAR-Net"].get(field)
        comparator = row["models"][baseline].get(field)
        actual = row.get(truth)
        if model is not None and comparator is not None and actual is not None:
            buckets[row[cluster]].append(abs(model - actual) - abs(comparator - actual))
    groups = [buckets[key] for key in sorted(buckets)]
    result = {"n": sum(map(len, groups)), "clusters": len(groups), "cluster_by": cluster,
              "replicates": replicates, "bootstrap_seed": seed, "delta_mae": None, "ci95": None}
    if groups:
        result["delta_mae"] = fmean(value for group in groups for value in group)
    if len(groups) < 2:
        return result | {"ci_unavailable": "fewer_than_two_clusters"}
    if replicates < 1:
        raise ValueError("bootstrap requires positive replicates")
    counts = np.array(list(map(len, groups)))
    sums = np.array(list(map(sum, groups)))
    rng = np.random.default_rng(seed)
    batch_size = max(1, min(1000, 1_000_000 // len(groups)))
    samples = []
    for offset in range(0, replicates, batch_size):
        indices = rng.integers(len(groups), size=(min(batch_size, replicates - offset), len(groups)))
        samples.extend(sums[indices].sum(axis=1) / counts[indices].sum(axis=1))
    return result | {"ci95": np.quantile(samples, [.025, .975]).tolist()}


def _top_k(truth, predicted, k, threshold):
    positives = {key for key, value in truth.items() if value <= -threshold}
    if not positives:
        return None, 0, "no_strong_synergy_pairs"
    if k < 1:
        raise ValueError("top_k must be positive")
    cutoff = sorted(predicted.values())[min(k, len(predicted)) - 1]
    better = {key for key, value in predicted.items() if value < cutoff}
    tied = {key for key, value in predicted.items() if value == cutoff}
    slots = min(k, len(predicted)) - len(better)
    recall = (len(positives & better) + slots * len(positives & tied) / len(tied)) / len(positives)
    return recall, len(positives), None


def signal_statistics(rows, model, protocol=PROTOCOL):
    threshold = protocol["residual_threshold"]
    scored = [(r["truth"], r["models"][model]["prediction"]) for r in rows
              if r["models"][model]["prediction"] is not None]
    ratio, truth_sd, prediction_sd = None, None, None
    variance_reason = "fewer_than_two_predictions"
    if len(scored) >= 2:
        actual, guesses = np.asarray(scored).T
        truth_sd, prediction_sd = float(np.std(actual)), float(np.std(guesses))
        variance_reason = "constant_truth"
        if len(set(actual)) > 1 and truth_sd > 0:
            ratio = prediction_sd / truth_sd
            variance_reason = None
    eligible = [r for r in rows if r["true_residual"] is not None]
    strong = [r for r in eligible if abs(r["true_residual"]) >= threshold]
    paired = [r for r in strong if r["models"][model]["residual"] is not None]
    actual = [r["true_residual"] for r in paired]
    guesses = [r["models"][model]["residual"] for r in paired]
    rho, reason = spearman(actual, guesses)
    pairs = defaultdict(list)
    for r in eligible:
        pred = r["models"][model]["residual"]
        if pred is not None:
            pairs[r["pair"]].append((r["true_residual"], pred))
    direction = protocol["residual_endpoint_directions"].get(rows[0]["axis"]) if rows else None
    recall, positives, recall_reason = (
        _top_k({k: fmean(x[0] for x in values) for k, values in pairs.items()},
               {k: fmean(x[1] for x in values) for k, values in pairs.items()},
               protocol["top_k"], threshold) if direction == "lower"
        else (None, 0, "endpoint_inhibition_direction_not_frozen"))
    return {"scored": len(scored), "reference_eligible": len(eligible),
            "strong_observed": len(strong), "strong_with_predictions": len(paired),
            "strong_fraction_of_references": len(strong) / len(eligible) if eligible else None,
            "strong_prediction_coverage": len(paired) / len(strong) if strong else None,
            "spearman": rho, "spearman_unavailable": reason,
            "directional_accuracy": fmean(np.sign(actual) == np.sign(guesses)) if paired else None,
            "directional_accuracy_unavailable": None if paired else "no_strong_with_predictions",
            "top_k_pair_recall": recall, "top_k_eligible_pairs": len(pairs),
            "top_k_positive_pairs": positives, "top_k_unavailable": recall_reason,
            "var_ratio": ratio, "var_ratio_unavailable": variance_reason,
            "truth_sd": truth_sd, "prediction_sd": prediction_sd,
            "distinct_predictions": len({pred for _, pred in scored}),
            "collapse": ratio < protocol["variance_ratio_threshold"] if ratio is not None else None,
            "collapse_diagnostic": ("constant_predictions_with_variable_truth" if prediction_sd == 0 else
                                    "prediction_spread_below_frozen_variance_ratio")
            if ratio is not None and ratio < protocol["variance_ratio_threshold"] else None}


def summarize_oof(rows, protocol=PROTOCOL):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["strategy"], row["mode"], row["endpoint"]].append(row)
    summaries = []
    for (seed, strategy, mode, endpoint), selected in sorted(groups.items()):
        results = {}
        for model in MODELS:
            available = [r for r in selected if r["models"][model]["prediction"] is not None]
            absolute = defaultdict(list)
            inverse_missing = defaultdict(int)
            unavailable = defaultdict(int)
            for r in selected:
                item = r["models"][model]
                if item["prediction"] is None:
                    unavailable[item["reason"]] += 1
                elif item["original_prediction"] is None:
                    inverse_missing[item["inverse_reason"]] += 1
                else:
                    absolute[r["scale"]["unit"], r["scale"]["method"]].append((r["scale"]["original"], item["original_prediction"]))
            results[model] = {
                "normalized": _errors([r["truth"] for r in available],
                                      [r["models"][model]["prediction"] for r in available]),
                "original": [{"unit": unit, "method": method, **_errors(*zip(*vals))}
                             for (unit, method), vals in sorted(absolute.items())],
                "inverse_unavailable": dict(inverse_missing), "prediction_unavailable": dict(unavailable),
                "signal": signal_statistics(selected, model, protocol),
            }
        cluster = "study" if strategy == "split-3" else "pair"
        if f"{cluster}_cluster" in selected[0]:
            cluster = f"{cluster}_cluster"
        options = dict(cluster=cluster,
                       replicates=protocol["bootstrap_replicates"], seed=protocol["bootstrap_seed"])
        common = [r for r in selected if all(r["models"][name]["prediction"] is not None for name in MODELS)]
        matrix = {name: _errors([r["truth"] for r in common],
                                [r["models"][name]["prediction"] for r in common])
                  for name in MODELS}
        comparisons = {}
        for baseline in ("B0", "B1", "B2"):
            raw_units = sorted({(r["scale"]["unit"], r["scale"]["method"]) for r in selected})
            comp = {"normalized": paired_delta(selected, baseline, **options),
                    "original": [{"unit": unit, "method": method, **paired_delta(
                        [r for r in selected if (r["scale"]["unit"], r["scale"]["method"]) == (unit, method)],
                        baseline, field="original_prediction", truth="original_truth", **options)}
                        for unit, method in raw_units]}
            if baseline == "B1":
                strong = [r for r in selected if r["true_residual"] is not None
                          and abs(r["true_residual"]) >= protocol["residual_threshold"]]
                comp["strong_residual"] = paired_delta(
                    strong, baseline, field="residual", truth="true_residual", **options)
                comp["strong_residual"]["eligible"] = len(strong)
            comparisons[baseline] = comp
        summaries.append(dict(seed=seed, strategy=strategy, mode=mode, endpoint=endpoint,
                              n=len(selected), common_n=len(common),
                              folds=sorted({r["fold"] for r in selected}), models=results,
                              common_metrics=matrix, comparisons=comparisons))
    return summaries


def rank_endpoint(value):
    value = unicodedata.normalize("NFKC", value).casefold().replace("α", "alpha").replace("β", "beta")
    normalized = re.sub(r"[^a-z0-9]", "", value)
    return {"pge2": "PGE2", "prostaglandine2": "PGE2", "il1b": "IL1B", "il1beta": "IL1B",
            "interleukin1beta": "IL1B", "il6": "IL6", "interleukin6": "IL6", "tnf": "TNF",
            "tnfalpha": "TNF", "tumornecrosisfactoralpha": "TNF"}.get(normalized)


def decisions(summaries, *, independent_replay=False, protocol=PROTOCOL):
    """Require complete, seed-consistent coverage for all four exact ranking endpoints."""
    eps = protocol["decision_tolerance"]
    min_groups = protocol["minimum_independent_clusters"]
    index = {}
    conflicts = set()
    for summary in summaries:
        endpoint = rank_endpoint(summary["endpoint"])
        key = (summary["seed"], summary["strategy"], summary["mode"], endpoint)
        if endpoint is not None:
            if key in index:
                conflicts.add(key)
            index[key] = summary
    for key in conflicts:
        index.pop(key)
    seeds, endpoints = protocol["seeds"], protocol["rank_endpoints"]
    stable, interactions, split2, reasons = [], [], [], []
    for seed in seeds:
        for endpoint in endpoints:
            key = (seed, "split-1", protocol["rank_mode"], endpoint)
            summary = index.get(key)
            if not summary or len(summary["folds"]) < min_groups:
                reasons.append({"key": key, "reason": "missing_summary_or_insufficient_folds"})
                stable.append(False)
                interactions.append(False)
            else:
                comps = [summary["comparisons"][b]["normalized"] for b in ("B0", "B2")]
                stable.append(all(c["n"] == summary["n"] and c["clusters"] >= min_groups
                                  and c["ci95"] and c["ci95"][1] < -eps for c in comps))
                res = summary["comparisons"]["B1"]["strong_residual"]
                signal = summary["models"]["DBAR-Net"]["signal"]
                b1 = summary["models"]["B1"]["signal"]
                interactions.append(summary["common_n"] == summary["n"] and res["n"] == res["eligible"]
                                    and res["clusters"] >= min_groups and res["ci95"]
                                    and res["ci95"][1] <= eps and signal["collapse"] is False
                                    and signal["directional_accuracy"] is not None
                                    and signal["directional_accuracy"] >= b1["directional_accuracy"]
                                    and signal["top_k_pair_recall"] is not None
                                    and signal["top_k_pair_recall"] >= b1["top_k_pair_recall"])
            other = index.get((seed, "split-2", "member_blind", endpoint))
            cmp = other["comparisons"]["B2"]["normalized"] if other else None
            split2.append(bool(other and len(other["folds"]) >= min_groups and cmp["n"] == other["n"]
                               and cmp["clusters"] >= min_groups and cmp["ci95"] and cmp["ci95"][1] < -eps))

    def residual_gain(seed, endpoint):
        key = (seed, "split-1", protocol["rank_mode"], endpoint)
        s = index.get(key)
        if not s or len(s["folds"]) < min_groups:
            return False
        metric = s["models"]["DBAR-Net"]["signal"]
        residual = s["comparisons"]["B1"]["strong_residual"]
        if (s["common_n"] != s["n"] or
                residual["n"] != residual["eligible"] or
                residual["n"] != metric["strong_observed"] or
                residual["n"] != metric["strong_with_predictions"]):
            reasons.append({"key": key, "reason": "incomplete_release_residual_comparison",
                            "common_n": s["common_n"], "total_n": s["n"],
                            "paired_strong_n": residual["n"], "eligible_strong_n": residual["eligible"],
                            "observed_strong_n": metric["strong_observed"],
                            "predicted_strong_n": metric["strong_with_predictions"]})
            return False
        # B1 predicts a zero residual. Validate positive rank skill on paired, strong observations.
        return (residual["clusters"] >= min_groups and residual["ci95"] is not None
                and residual["ci95"][1] < -eps
                and metric["spearman"] is not None and metric["spearman"] > eps)

    consistency = bool(seeds and endpoints) and all(stable)
    residual_checks = [residual_gain(seed, endpoint) for seed in seeds for endpoint in endpoints]
    residual = bool(residual_checks) and all(residual_checks)
    return {"rank_eligible": consistency and all(interactions),
            "formal_model_eligible": consistency and (residual or all(split2)) and independent_replay,
            "split1_reproducible_superiority": consistency, "interaction_noninferiority": bool(interactions) and all(interactions),
            "split2_reproducible_superiority": bool(split2) and all(split2), "residual_reproducible_gain": residual,
            "independent_replay": independent_replay, "unavailable": reasons +
            [{"key": key, "reason": "ambiguous_exact_analyte_aliases"} for key in sorted(conflicts)]}
