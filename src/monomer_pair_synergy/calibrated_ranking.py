"""Conditional forecasts and interaction factors for the audited v2 comparison."""

import csv
from dataclasses import replace
from itertools import combinations, product
import json
from statistics import fmean

import numpy as np
import torch

from .benchmark_metrics import PROTOCOL
from .calibrated_training import _feature_sets, load_checkpoint
from .dataset import CONTEXT_FIELDS, P9, Member, _category, _hours, _json, _known, _sha
from .ranking import _documented_3d, _nearest, _single_panel
from .splits import Fold


ENDPOINTS = ("PGE2_COX2", "IL1B", "TNF", "IL6")
CORE_HERBS = ("生地黄", "金银花", "甘草")
CONFLUENCES = {
    "警报素—TLR4—NF-κB": ["ALARMIN", "NFKB"],
    "促炎细胞因子与炎症小体双门控": ["TNF", "IL1B", "IL6"],
    "中性粒细胞趋化募集": ["ALARMIN", "CHEMOKINE"],
    "核受体与抗氧化响应": ["OX_NRF2"],
    "花生四烯酸与氮氧化物放大": ["PGE2_COX2", "NO_INOS"],
}


def read_roster(path, expected_sha256):
    if path.resolve(strict=True) != path or _sha(path) != expected_sha256:
        raise ValueError("seed registry path or digest mismatch")
    with path.open(encoding="utf8", newline="") as handle:
        return {r["id"]: {"inchikey": r["inchikey"], "herbs": json.loads(r["current_herbs"]),
                          "identity_roles": json.loads(r["identity_roles"])}
                for r in csv.DictReader(handle, delimiter="\t")}


def _candidates(data, roster):
    result = {}
    for role in data.roles:
        entry = roster.get(role["seed_id"])
        key = role["inchikey"]
        if not (entry and key and entry["inchikey"] == key and entry["herbs"] and entry["identity_roles"]
                and role["smiles"] and (role["pair_eval_core"] or role["anchor_predict_core"])):
            continue
        member = Member(role["seed_id"], key, 0., True, {"smiles": role["smiles"]})
        evidence = {"seed_id": role["seed_id"], "inchikey": key, "name": role["name"],
                    "herbs": entry["herbs"], "identity_roles": entry["identity_roles"],
                    "roles": [name for name in ("pair_eval_core", "anchor_predict_core", "zero_d3_extrapolation")
                              if role[name]],
                    "own_point_ids": role["own_point_ids"],
                    "qualified_neighbor_ids": role["qualified_d1_neighbor_record_ids"],
                    "participating_d3_ids": role["participating_d3_row_ids"]}
        if key in result:
            raise ValueError("ambiguous calibrated candidate seed identity")
        result[key] = member, evidence
    return result


def _combinations(candidates):
    keys = sorted(candidates)
    for pair in combinations(keys, 2):
        yield pair, None
    groups = [[key for key in keys if herb in candidates[key][1]["herbs"]] for herb in CORE_HERBS]
    trio_roles = {}
    for selection in product(*groups):
        if len(set(selection)) == len(CORE_HERBS):
            members = tuple(sorted(selection))
            trio_roles.setdefault(members, []).append(dict(zip(CORE_HERBS, selection, strict=True)))
    yield from sorted(trio_roles.items())


def _context_key(condition):
    return tuple(_category(condition.get(field)) for field in (*CONTEXT_FIELDS, "species")) + (_hours(condition.get("time")),)


def _contexts(data):
    contexts = {}
    for rid in data.stage_ids("C"):
        row = data.observations[rid]
        condition = row.raw["condition"]
        scope = _context_key(condition)
        if row.axis not in ENDPOINTS or not all(_known(condition.get(f)) for f in (*CONTEXT_FIELDS, "species")) or scope[-1] is None:
            continue
        if scope not in contexts:
            fields = (*CONTEXT_FIELDS, "species", "time")
            contexts[scope] = ({f: condition[f] for f in fields}, {})
        contexts[scope][1].setdefault(row.axis, []).append(rid)
    return [(scope, condition, ids) for scope, (condition, ids) in sorted(contexts.items()) if set(ids) == set(ENDPOINTS)]


def _checked_models(data, records, name, output, config, synthetic):
    result = []
    for record in records:
        definition = record["fold"]
        if definition["strategy"] != "split-1":
            continue
        summary = record["models"].get(name, {})
        if summary.get("status") != "trained" or not summary["replay"]["bio_assisted"]["scored"]:
            continue
        fold = Fold(**definition)
        fit = _feature_sets(data, fold)["shared"]
        path = output / summary["checkpoint"]
        model = load_checkpoint(path, fit, name, config, synthetic=synthetic)
        result.append((fit, model, {"model": name, "seed": fold.seed, "fold": fold.id,
                                   "checkpoint": summary["checkpoint"], "checkpoint_sha256": _sha(path)}))
    return sorted(result, key=lambda item: (item[0].fold.seed, item[0].fold.id))


def _supported_context(features, support):
    fit_set = set(features.fit_ids)
    evidence = {axis: sorted(set(ids) & fit_set) for axis, ids in support.items()}
    return evidence if all(evidence.values()) else None


def _forecast(data, candidates, keys, doses, scope, condition, features, model):
    members = [replace(candidates[k][0], dose_uM=d) for k, d in zip(keys, doses, strict=True)]
    chemistry = [features._chem(m) for m in members]
    if any(x is None for x in chemistry):
        return None
    panel_ids = [rid for rid in features.fit_ids if _context_key(data.observations[rid].raw["condition"]) == scope]
    measured = [_single_panel(data.observations, panel_ids, member.key, member.dose_uM,
                              tuple(_category(condition.get(field)) for field in (*CONTEXT_FIELDS, "time")))
                for member in members]
    neighbors = [_nearest(member, features) for member in members]
    if any(x is None for x in neighbors):
        return None
    inputs = {"x_chem": torch.as_tensor(np.stack(chemistry)[None], dtype=torch.float32),
              "has_chem": torch.ones((1, len(keys)), dtype=torch.bool),
              "s_bio": torch.from_numpy(np.stack([value[0] for value in measured])[None]),
              "m_bio": torch.from_numpy(np.stack([value[1] for value in measured])[None]),
              "dose_uM": torch.tensor([doses], dtype=torch.float32),
              "valid_mask": torch.ones((1, len(keys)), dtype=torch.bool),
              "ctx_vec": torch.from_numpy(features.context_vector(condition)[None])}
    outputs = model(**inputs, eval_mode="bio_assisted")
    absolute, residual = outputs["y_comb"][0], outputs["delta_y_pred"][0]
    if not torch.isfinite(absolute).all() or not torch.isfinite(residual).all():
        raise ValueError("nonfinite candidate forecast")
    domain = [{"inchikey": key, "nearest_key": neighbor, "tanimoto": score,
               "measured_single_axes": [axis for axis, found in zip(P9, value[1], strict=True) if found]}
              for key, (score, neighbor), value in zip(keys, neighbors, measured, strict=True)]
    return absolute.tolist(), residual.tolist(), domain


@torch.no_grad()
def rank(data, evaluation, qualification, output, config, roster, master, *, protocol=PROTOCOL):
    """Return candidate-only results from the actual comparison-winning weights."""
    if data.training_permitted is not True:
        raise ValueError("calibrated training gate is closed")
    winner = qualification["selected_model"]
    if qualification["rank_eligible"] is not True or winner not in {"M-Main", "M-Hybrid"}:
        return {"status": "comparison_gate_not_met", "rows": [], "factors": []}
    synthetic = evaluation["synthetic"]
    models = _checked_models(data, evaluation["folds"], winner, output, config, synthetic)
    if not models:
        return {"status": "no_loaded_winning_split1_checkpoints", "rows": [], "factors": []}
    if set(fit.fold.seed for fit, _, _ in models) != set(protocol["seeds"]):
        return {"status": "winning_checkpoints_missing_registered_seed", "rows": [], "factors": []}

    main = models if winner == "M-Main" else _checked_models(
        data, evaluation["folds"], "M-Main", output, config, synthetic)
    factor_source, factors = None, []
    if main:
        _, model, factor_source = main[0]
        values = model.interaction_factors().tolist()
        if len(values) != 4 or any(len(row) != len(P9) for row in values):
            raise ValueError("expected 4 × 9 M-Main product projection")
        factors = [{"factor": i, **dict(zip(P9, row, strict=True))} for i, row in enumerate(values, 1)]

    confluence_projection = [
        {"factor": row["factor"], "largest_absolute_axis": max(P9, key=lambda axis: abs(row[axis])),
         "mean_absolute_coefficient_by_confluence":
             {name: fmean(abs(row[axis]) for axis in axes) for name, axes in CONFLUENCES.items()}}
        for row in factors
    ]
    candidates, rows, omitted = _candidates(data, roster), [], []
    for scope, condition, support in _contexts(data):
        fits = [(features, model, source, covered) for features, model, source in models
                if (covered := _supported_context(features, support))]
        if {source["seed"] for _, _, source, _ in fits} != set(protocol["seeds"]):
            omitted.append({"condition": condition, "reason": "not_supported_across_registered_seeds"})
            continue
        context_scope = "documented_3d_gingival" if _documented_3d(condition) else "observed_assay_context_only"
        for keys, herb_assignment in _combinations(candidates):
            for doses in product(protocol["candidate_doses_uM"], repeat=len(keys)):
                values = [_forecast(data, candidates, keys, doses, scope, condition, features, model)
                          for features, model, _, _ in fits]
                if any(value is None for value in values):
                    omitted.append({"condition": condition, "members": keys, "doses_uM": doses,
                                    "reason": "missing_structure_or_fold_neighbor"})
                    continue
                sources = [source | {"context_support_ids": covered, "member_domain": value[2]}
                           for (_, _, source, covered), value in zip(fits, values, strict=True)]
                minimum = min(member["tanimoto"] for source in sources for member in source["member_domain"])
                for axis in ENDPOINTS:
                    col = P9.index(axis)
                    rows.append({"members": keys, "evidence": [candidates[k][1] for k in keys],
                                 "core_trio_herb_assignments": herb_assignment, "doses_uM": doses,
                                 "condition": condition, "context_scope": context_scope, "endpoint": axis,
                                 "predicted_log2fc": fmean(item[0][col] for item in values),
                                 "predicted_residual_log2fc": fmean(item[1][col] for item in values),
                                 "min_member_nearest_tanimoto": minimum, "synthetic": synthetic,
                                 "low_confidence_extrapolation": minimum < protocol["nearest_neighbor_threshold"],
                                 "weights": sources})
    rows.sort(key=lambda r: (r["endpoint"], _json(r["condition"]), r["doses_uM"], len(r["members"]),
                             r["predicted_residual_log2fc"], r["predicted_log2fc"], r["members"]))
    return {"status": "candidate_predictions" if rows else "no_supported_candidate_contexts_or_combinations",
            "model": winner, "synthetic": synthetic, "rows": rows, "omitted": omitted,
            "factors": factors, "factor_source": factor_source, "network_master": master, "axis_order": P9,
            "network_confluences": CONFLUENCES, "factor_confluence_projection": confluence_projection,
            "interpretation": ("Projection coefficients describe a fitted interaction factor. Compare which P9 "
                               "axes carry weight in each factor with the five evidence-derived confluences. "
                               "Signed loadings alone do not establish pathway direction or mechanism.")}
