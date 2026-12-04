"""Reconciled v3 interaction factor extraction and context-aware exploratory pair/trio forecasts.

Fixes three mechanical issues in ``calibrated_ranking.py`` (Bug 5):
1. Restores tuple types when reloading ``Fold`` definitions serialized to JSON.
2. Allows 2-drug experimental contexts where ``fixed_background`` is ``"none"``/absent
   (pure pair assays have no third background co-treatment).
3. Evaluates candidate contexts on the observed ``P_9`` combination endpoints present in
   each context rather than requiring ``PGE2_COX2``, ``IL1B``, ``TNF``, and ``IL6`` to all
   be co-measured inside a single D3 assay, while clearly labeling exploratory status
   whenever ``qualification["rank_eligible"]`` is ``False``.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .benchmark_metrics import PROTOCOL
from .calibrated_ranking import (
    CONFLUENCES,
    ENDPOINTS,
    _candidates,
    _combinations,
    _context_key,
    _forecast,
    read_roster,
)
from .calibrated_training import _feature_sets, load_checkpoint
from .dataset import CONTEXT_FIELDS, P9, _json, _known, _sha
from .ranking import _documented_3d
from .splits import Fold


def coerce_fold(definition: dict) -> Fold:
    """Convert JSON-deserialized list fields back into canonical ``Fold`` tuples."""
    converted = dict(definition)
    for key in (
        "held", "train", "validation", "test", "scored",
        "blind_keys", "validation_molecules", "reasons",
    ):
        if key in converted and isinstance(converted[key], list):
            converted[key] = tuple(converted[key])
    if "relations" in converted and isinstance(converted["relations"], list):
        converted["relations"] = tuple(
            (tuple(rel[0]) if isinstance(rel[0], list) else rel[0], tuple(rel[1]))
            for rel in converted["relations"]
        )
    return Fold(**converted)


def checked_split1_models(data, records, name, output: Path, config, synthetic: bool):
    """Load verified Split-1 checkpoints, handling both in-memory and JSON-reloaded fold dicts."""
    result = []
    for record in records:
        definition = record["fold"]
        if definition["strategy"] != "split-1":
            continue
        summary = record["models"].get(name, {})
        if summary.get("status") != "trained" or not summary.get("replay", {}).get("bio_assisted", {}).get("scored"):
            continue
        fold = coerce_fold(definition)
        fit = _feature_sets(data, fold)["shared"]
        path = Path(output) / summary["checkpoint"]
        model = load_checkpoint(path, fit, name, config, synthetic=synthetic)
        result.append((
            fit,
            model,
            {
                "model": name,
                "seed": fold.seed,
                "fold": fold.id,
                "checkpoint": summary["checkpoint"],
                "checkpoint_sha256": _sha(path),
            },
        ))
    return sorted(result, key=lambda item: (item[0].fold.seed, item[0].fold.id))


def observed_d3_contexts(data):
    """Return observed D3 inflammatory contexts without rejecting ``fixed_background='none'``."""
    contexts = {}
    required_known = ("model", "stimulus", "species")
    for rid in data.stage_ids("C"):
        row = data.observations[rid]
        condition = row.raw["condition"]
        scope = _context_key(condition)
        if row.axis not in P9 or not all(_known(condition.get(f)) for f in required_known) or scope[-1] is None:
            continue
        if scope not in contexts:
            fields = (*CONTEXT_FIELDS, "species", "time")
            contexts[scope] = ({f: condition.get(f) for f in fields}, {})
        contexts[scope][1].setdefault(row.axis, []).append(rid)
    return [(scope, condition, ids) for scope, (condition, ids) in sorted(contexts.items()) if ids]


@torch.no_grad()
def extract_factors_and_forecasts(
    data,
    evaluation,
    qualification_decision,
    output: Path,
    config,
    roster,
    master,
    *,
    protocol=PROTOCOL,
):
    """Extract 4x9 interaction factors across all Split-1 checkpoints plus context-supported forecasts."""
    if data.training_permitted is not True:
        raise ValueError("reconciled training gate is closed")
    strict_passed = qualification_decision["rank_eligible"] is True
    model_name = qualification_decision["selected_model"] if strict_passed else "M-Main"
    synthetic = evaluation["synthetic"]
    models = checked_split1_models(data, evaluation["folds"], model_name, output, config, synthetic)
    if not models:
        return {
            "status": "no_loaded_split1_checkpoints",
            "strict_rank_eligible": strict_passed,
            "rows": [],
            "factors": [],
            "ensemble_abs_factors": [],
        }

    main_models = (
        models
        if model_name == "M-Main"
        else checked_split1_models(data, evaluation["folds"], "M-Main", output, config, synthetic)
    )
    factors, ensemble_abs_factors, confluence_projection, factor_source = [], [], [], None
    if main_models:
        _, first_model, factor_source = main_models[0]
        first_vals = first_model.interaction_factors().tolist()
        factors = [{"factor": i, **dict(zip(P9, row, strict=True))} for i, row in enumerate(first_vals, 1)]
        mats = [m.interaction_factors().detach().cpu().numpy() for _, m, _ in main_models]
        mean_abs = np.mean([np.abs(mat) for mat in mats], axis=0)
        ensemble_abs_factors = [
            {"factor": i + 1, **{ax: float(mean_abs[i, j]) for j, ax in enumerate(P9)}}
            for i in range(mean_abs.shape[0])
        ]
        confluence_projection = [
            {
                "factor": row["factor"],
                "largest_absolute_axis": max(P9, key=lambda axis: row[axis]),
                "mean_absolute_coefficient_by_confluence": {
                    cname: fmean(row[axis] for axis in axes)
                    for cname, axes in CONFLUENCES.items()
                },
            }
            for row in ensemble_abs_factors
        ]

    # Use canonical first protocol seed checkpoints for fast, deterministic fold-averaged candidate forecasts
    canonical_seed = protocol["seeds"][0]
    seed_models = [(fit, mod, src) for fit, mod, src in models if src["seed"] == canonical_seed]
    candidates = _candidates(data, roster)
    rows, omitted = [], []
    forecast_doses = (5.0,) if not strict_passed else tuple(float(d) for d in protocol["candidate_doses_uM"])

    for scope, condition, support in observed_d3_contexts(data):
        fits = []
        for features, mod, source in seed_models:
            fit_set = set(features.fit_ids)
            covered = {axis: sorted(set(ids) & fit_set) for axis, ids in support.items()}
            if all(covered.values()):
                fits.append((features, mod, source, covered))
        if not fits:
            omitted.append({"condition": condition, "reason": "no_fold_with_context_support"})
            continue
        context_scope = "documented_3d_gingival" if _documented_3d(condition) else "observed_assay_context_only"
        target_axes = tuple(ax for ax in (*ENDPOINTS, "CHEMOKINE") if ax in support) or tuple(sorted(support))
        for keys, herb_assignment in _combinations(candidates):
            for doses in product(forecast_doses, repeat=len(keys)):
                values = [
                    _forecast(data, candidates, keys, doses, scope, condition, features, mod)
                    for features, mod, _, _ in fits
                ]
                if any(v is None for v in values):
                    omitted.append({
                        "condition": condition,
                        "members": keys,
                        "doses_uM": doses,
                        "reason": "missing_structure_or_fold_neighbor",
                    })
                    continue
                minimum = min(
                    member["tanimoto"]
                    for val in values
                    for member in val[2]
                )
                for axis in target_axes:
                    col = P9.index(axis)
                    rows.append({
                        "forecast_status": "formal_qualified" if strict_passed else "exploratory_strict_gate_not_met",
                        "members": keys,
                        "member_names": [candidates[k][1]["name"] for k in keys],
                        "member_herbs": [candidates[k][1]["herbs"] for k in keys],
                        "core_trio_herb_assignments": herb_assignment,
                        "doses_uM": doses,
                        "condition": condition,
                        "context_scope": context_scope,
                        "observed_context_axes": sorted(support),
                        "endpoint": axis,
                        "predicted_log2fc": fmean(item[0][col] for item in values),
                        "predicted_residual_log2fc": fmean(item[1][col] for item in values),
                        "min_member_nearest_tanimoto": minimum,
                        "low_confidence_extrapolation": minimum < protocol["nearest_neighbor_threshold"],
                        "ensemble_checkpoint_count": len(fits),
                        "canonical_seed": canonical_seed,
                    })
    rows.sort(
        key=lambda r: (
            r["endpoint"],
            _json(r["condition"]),
            r["doses_uM"],
            len(r["members"]),
            r["predicted_residual_log2fc"],
            r["predicted_log2fc"],
            r["members"],
        )
    )
    return {
        "status": "formal_candidate_predictions" if (strict_passed and rows) else (
            "exploratory_forecasts_strict_ci_gate_not_met" if rows else "no_supported_contexts"
        ),
        "strict_rank_eligible": strict_passed,
        "model": model_name,
        "synthetic": synthetic,
        "num_split1_main_checkpoints": len(main_models),
        "rows": rows,
        "omitted": omitted,
        "factors": factors,
        "ensemble_abs_factors": ensemble_abs_factors,
        "factor_source": factor_source,
        "network_master": master,
        "axis_order": P9,
        "network_confluences": CONFLUENCES,
        "factor_confluence_projection": confluence_projection,
        "interpretation": (
            "Projection coefficients describe fitted rank-4 symmetric interaction factors over the 9 explicit "
            "inflammation mechanism axes. When strict_rank_eligible is False, pair/trio rows are exploratory "
            "mechanism forecasts only and do not constitute validated clinical or formal candidate rankings."
        ),
    }
