"""Rank only qualified, context-supported unmeasured oral-patch candidates."""

from collections import defaultdict
import csv
from dataclasses import replace
from itertools import combinations, product
import json
from statistics import fmean

import numpy as np
import torch

from .benchmark_metrics import PROTOCOL, rank_endpoint
from .dataset import CONTEXT_FIELDS, FoldFeatures, P9, _category, _fingerprints, _hours, _known, _json
from .splits import make_splits
from .tanimoto_kpca import tanimoto_kernel
from .training import load_checkpoint


RANK_AXES = {"PGE2": "PGE2_COX2", "IL1B": "IL1B", "TNF": "TNF", "IL6": "IL6"}


def _scope(condition):
    return tuple(_category(condition.get(field)) for field in (*CONTEXT_FIELDS, "time"))


def _documented_3d(condition):
    words = str(condition.get("model", "")).casefold()
    return (("gingiva" in words or "牙龈" in words) and any(token in words for token in ("3d", "3-d", "三维"))
            and all(_known(condition.get(field)) for field in CONTEXT_FIELDS)
            and _hours(condition.get("time")) is not None)


def _selected_contexts(observations, train_ids):
    contexts, support = {}, defaultdict(set)
    for rid in train_ids:
        row = observations[rid]
        condition = row.raw["condition"]
        endpoint = rank_endpoint(row.endpoint)
        if row.layer == "D3" and endpoint and _documented_3d(condition):
            scope = _scope(condition)
            contexts[scope] = {field: condition[field] for field in (*CONTEXT_FIELDS, "time")}
            support[scope].add(endpoint)
    return {scope: condition for scope, condition in contexts.items() if support[scope] == set(RANK_AXES)}


def _single_panel(observations, ids, candidate, dose, scope):
    groups = defaultdict(list)
    for rid in ids:
        row = observations[rid]
        if (row.layer == "D2" and not row.potency and row.keys == (candidate,) and row.members[0].dose_uM == dose
                and _scope(row.raw["condition"]) == scope):
            groups[row.axis].append(row.scale.value)
    bio = np.zeros(len(P9), np.float32)
    mask = np.zeros(len(P9), bool)
    for axis, values in groups.items():
        if len(set(values)) == 1:
            bio[P9.index(axis)] = values[0]
            mask[P9.index(axis)] = True
    return bio, mask


def _nearest(member, split_features):
    state = split_features.kpca.state_dict()
    bits = _fingerprints([member])
    similarities = tanimoto_kernel(bits, state["train_fingerprints"])[0]
    candidates = [(float(score), key) for score, key in zip(similarities, state["fit_keys"], strict=True)
                  if member.key != key]
    return min(candidates, key=lambda x: (-x[0], x[1])) if candidates else None


@torch.no_grad()
def rank_candidates(data, candidates, measured_pairs, split_models, decision):
    if not decision["rank_eligible"]:
        return [], {"status": "comparison_or_interaction_criterion_not_met"}
    pairs = [pair for pair in combinations(sorted(candidates), 2) if pair not in measured_pairs]
    if not pairs:
        return [], {"status": "no_documented_unmeasured_oral_patch_pairs"}
    if not split_models:
        return [], {"status": "no_trained_ranking_checkpoints"}
    contexts = [_selected_contexts(data.observations, features.fit_ids) for features, _ in split_models]
    shared = set.intersection(*(set(context) for context in contexts))
    if not shared:
        return [], {"status": "no_shared_observed_3d_gingival_context_for_all_four_analytes"}
    results, omitted = [], []
    for pair, scope in product(pairs, sorted(shared)):
        condition = contexts[0][scope]
        # A complete two-member grid uses ordered doses by molecular key.
        for doses in product(PROTOCOL["candidate_doses_uM"], repeat=2):
            forecasts, neighbor_records = [], []
            for features, model in split_models:
                members = [replace(candidates[key], dose_uM=dose) for key, dose in zip(pair, doses)]
                chem = [features._chem(member) for member in members]
                nearest = [_nearest(member, features) if features.kpca else None for member in members]
                b1, b2 = (_single_panel(data.observations, features.fit_ids, key, dose, scope)
                          for key, dose in zip(pair, doses))
                if any(item is None for item in chem + nearest) or not (b1[1].any() and b2[1].any()):
                    continue
                forward = model(x_chem=torch.as_tensor(np.stack(chem)[None], dtype=torch.float32),
                                has_chem=torch.ones((1, 2), dtype=torch.bool),
                                s_bio=torch.from_numpy(np.stack([b1[0], b2[0]])[None]),
                                m_bio=torch.from_numpy(np.stack([b1[1], b2[1]])[None]),
                                dose_uM=torch.tensor([doses], dtype=torch.float32),
                                valid_mask=torch.ones((1, 2), dtype=torch.bool),
                                ctx_vec=torch.from_numpy(features.context_vector(condition)[None]),
                                eval_mode="bio_assisted")
                for member, (value, neighbor) in zip(members, nearest):
                    neighbor_records.append({"member": member.key, "tanimoto": value, "nearest_key": neighbor,
                                             "seed": features.fold.seed, "fold": features.fold.id})
                forecasts.append({name: forward[name][0].tolist() for name in ("y_comb", "delta_y_pred")})
            if len(forecasts) != len(split_models):
                omitted.append({"pair": pair, "doses_uM": doses, "condition": condition, "support": len(forecasts)})
                continue
            nearest = min(item["tanimoto"] for item in neighbor_records)
            for endpoint, axis in RANK_AXES.items():
                col = P9.index(axis)
                prediction = fmean(x["y_comb"][col] for x in forecasts)
                residual = fmean(x["delta_y_pred"][col] for x in forecasts)
                results.append({"pair": pair, "doses_uM": doses, "condition": condition, "endpoint": endpoint,
                                "normalized_log2fc": prediction, "signed_fraction_inhibition": 1 - 2**prediction,
                                "predicted_residual": residual, "min_fold_member_nearest_tanimoto": nearest,
                                "low_confidence_extrapolation": nearest < PROTOCOL["nearest_neighbor_threshold"],
                                "nearest_by_seed_fold_member": neighbor_records, "ensemble_n": len(forecasts)})
    results.sort(key=lambda x: (x["endpoint"], _json(x["condition"]), x["doses_uM"], x["predicted_residual"],
                                x["normalized_log2fc"], x["pair"]))
    if omitted:
        return [], {"status": "incomplete_candidate_context_coverage", "supported_predictions": len(results),
                    "unavailable": omitted}
    return results, {"status": "ranked", "predictions": len(results), "unavailable": []}


def rank_from_audit(data, evaluation, audit, checkpoint_dir):
    decision = evaluation["decisions"]
    if not decision["rank_eligible"]:
        return rank_candidates(data, {}, set(), [], decision)
    manifest = json.loads((audit / "manifest.json").read_text())
    release_seeds = set()
    with (audit / "local/seeds.tsv").open(encoding="utf8") as raw:
        for row in csv.DictReader(raw, delimiter="\t"):
            if (row["inchikey"] in data.core_keys and json.loads(row["current_herbs"])
                    and "oral_verified_product" in json.loads(row["identity_roles"])):
                release_seeds.add(row["inchikey"])
    from .dataset import _sha
    candidates = {member.key: member for row in data.observations.values() for member in row.members
                  if member.key in release_seeds and member.chemical_allowed}
    if len(candidates) < 2:
        return [], {"status": "fewer_than_two_core_oral_patch_candidates", "candidate_keys": sorted(candidates),
                    "roster_sha256": _sha(audit / "local/seeds.tsv")}
    measured = {row.keys for row in data.observations.values() if len(row.keys) == 2}
    # Include documented pairs rejected by QC or currently excluded from the training pool.
    ledger_paths = [record["path"] for record in manifest["records"]["processed"]
                    if record["path"].endswith("_candidates.jsonl")]
    ledger_paths.append(str(audit / "local/candidates.jsonl"))
    for name in ledger_paths:
        with open(name, encoding="utf8") as source:
            for line in source:
                candidate = json.loads(line)
                keys = tuple(sorted(m.get("inchikey") or "" for m in candidate.get("members", [])))
                if len(keys) == 2 and set(keys) <= set(candidates):
                    measured.add(keys)

    plans = {seed: {fold.id: fold for fold in make_splits(data, seed=seed, strategies=("split-1",)).folds}
             for seed in PROTOCOL["seeds"]}
    models = []
    for record in evaluation["folds"]:
        definition = record["fold"]
        if definition["strategy"] != "split-1":
            continue
        best = record["models"].get("DBAR-Net", {})
        if best.get("status") != "trained":
            continue
        fold = plans[definition["seed"]][definition["id"]]
        features = FoldFeatures(data, fold)
        payload = torch.load(checkpoint_dir / best["checkpoint"], weights_only=True, map_location="cpu")
        models.append((features, load_checkpoint(payload)))
    return rank_candidates(data, candidates, measured, models, decision)
