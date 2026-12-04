"""Audited v2 curriculum, fold-local comparators and checkpoint replay."""

from collections import Counter
from dataclasses import asdict
import hashlib
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .baselines import ConcatenatedDeepSets, EndpointMean
from .benchmark_metrics import PROTOCOL
from .calibrated_dataset import CalibratedFoldFeatures
from .dataset import P9, _json
from .model import DBARConfig, DBARNet, masked_huber_loss
from .splits import _groups, make_splits
from .training import (MODES, REPLAY_ATOL, TrainingConfig, _batch, _chunks, _mode,
                       _stage_a_monitor, _weight_digest)

MODELS = ("B0", "B1", "B2", "M-Main", "M-Hybrid", "M-Dense32", "B3", "B4a", "B4b")
BOTTLENECKS = {"M-Main": "explicit_9", "M-Hybrid": "explicit_9_plus_3", "M-Dense32": "dense_32",
               "B3": "explicit_9", "B4a": "explicit_9", "B4b": "explicit_9"}


class CalibratedDeepSets(ConcatenatedDeepSets):
    """The same concatenation and sum pooling, with a named non-P9 readout."""

    def __init__(self, context_dim, aux_dim):
        super().__init__(context_dim)
        self.head = nn.Linear(32 + context_dim, len(P9) + aux_dim)

    def forward(self, **inputs):
        output = super().forward(**inputs)
        return {"y_comb": output[:, :len(P9)], "y_aux_omics": output[:, len(P9):]}


def make_model(features, name):
    if name == "B2":
        return CalibratedDeepSets(features.context_dim, max(1, features.aux_dim))
    return DBARNet(DBARConfig(chem_dim=features.chem_dim, ctx_dim=features.context_dim,
                             bottleneck_mode=BOTTLENECKS[name], use_interaction=name != "B4a",
                             use_additive_backbone=name != "B4b"),
                   aux_omics_dim=max(1, features.aux_dim))


def apply_potency_bounds(prediction, target, upper, lower):
    """Only violations of a one-sided pAct bound contribute to potency loss."""
    bound = target.to(prediction.dtype)
    return torch.where((upper & (prediction < bound)) | (lower & (prediction > bound)), bound, prediction)


def _stage_weights(name, stage, explicit):
    weights = {
        "A": {"single": 1., "potency": 1., "align": .5},
        "B": {"absolute": 1., "residual": 1.},
        "C": {"absolute": 1., "residual": 1., "single": .3, "potency": .3, "align": .5},
    }[stage]
    if name == "B2":
        return {"absolute": 1.}
    if name == "B4b":
        weights.pop("residual", None)
    if explicit:
        weights["cross_axis_l1"] = 1.
    return weights


def _masked_loss(model, prediction, targets):
    y, mask = targets
    if y.shape[-1] == 0:
        return prediction.reshape(-1)[:0].sum()
    delta = model.cfg.huber_delta if isinstance(model, DBARNet) else 1.
    return masked_huber_loss(prediction, y, mask, delta)


def _batch_terms(model, features, side, groups, mode, stage, weights):
    batch = features.batch(side, groups, mode=mode, single_alignment=stage == "A")
    inputs = batch.tensors()
    targets = features.supervision(side, groups)
    counts = Counter({name: int(mask.sum()) for name, (_, mask) in targets.items()})
    d2 = None
    if stage == "A" and side == "train":
        eligible = torch.as_tensor([layer == "D2" for layer in batch.layers])
        d2 = torch.where(targets["single"][1] & eligible[:, None])
    if stage == "A":
        valid = inputs["valid_mask"] & inputs["has_chem"]
        y, mask = targets["single"]
        targets["single"] = (y, mask & valid.any(-1, keepdim=True))
        counts["single"] = int(targets["single"][1].sum())
        counts["single_chemistry"] = counts["single"]
        forwarded = inputs | {"valid_mask": valid}
    else:
        forwarded = inputs
    if isinstance(model, CalibratedDeepSets):
        pred = model(**forwarded)
        losses = {channel: _masked_loss(model, pred[key], targets[channel])
                  for channel, key in (("combined", "y_comb"), ("aux", "y_aux_omics"))}
    else:
        pred = model(**forwarded, eval_mode=mode)
        counts["align"] = int((forwarded["valid_mask"] & inputs["has_chem"] & inputs["m_bio"].any(-1)).sum())
        supervision = {}
        if "single" in weights:
            supervision["single"] = targets["single"]
        if "potency" in weights:
            upper, lower = features.potency_censor_masks(side, groups)
            counts["potency_upper"], counts["potency_lower"] = int(upper.sum()), int(lower.sum())
            pred["potency_pred"] = apply_potency_bounds(
                pred["potency_pred"], targets["potency"][0], torch.from_numpy(upper), torch.from_numpy(lower))
            supervision["potency"] = targets["potency"]
        for weight, channels in (("absolute", ("combined", "aux")), ("residual", ("core_residual", "aux_residual"))):
            if weight in weights:
                supervision.update({name: targets[name] for name in channels if targets[name][0].shape[-1]})
        losses = model.losses(pred, **supervision)
        if d2 is not None and d2[0].numel():
            idx, axis = d2
            guess, other = model.bio_single_readout(inputs, idx, axis)
            truth = targets["single"][0][idx, axis]
            loss = _masked_loss(model, guess, (truth, torch.ones_like(truth, dtype=torch.bool)))
            n = idx.numel()
            prior = counts["single"]
            losses["single"] = (losses["single"] * prior + loss * n) / (prior + n)
            counts.update(single_biology=n, single_biology_with_other_axis=int(other.sum()))
            counts["single"] += n
        if model.cfg.explicit:
            counts["cross_axis_l1"] = 1
    if "residual" not in weights:
        counts["core_residual"] = counts["aux_residual"] = 0
    for term, (first, second) in (("absolute", ("combined", "aux")), ("residual", ("core_residual", "aux_residual"))):
        if term in weights:
            counts[term] = counts[first] + counts[second]
            losses[term] = (losses[first] * counts[first] + losses[second] * counts[second]) / max(counts[term], 1)
    return losses, counts


def _epoch(model, features, side, groups, mode, stage, weights, config, optimizer=None):
    totals, counts = Counter(), Counter()
    for chunk in _chunks(groups, config.batch_size):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        losses, n = _batch_terms(model, features, side, chunk, mode, stage, weights)
        total = sum(losses[name] * value for name, value in weights.items())
        if not torch.isfinite(total):
            raise ValueError("nonfinite calibrated training loss")
        if optimizer is not None:
            total.backward()
            optimizer.step()
        for name in weights:
            totals[name] += float(losses[name].detach()) * n[name]
        counts.update(n)
    channels = {name: totals[name] / max(counts[name], 1) for name in weights}
    return {"loss": sum(channels[name] * value for name, value in weights.items()),
            "channels": channels, "counts": dict(counts)}


def _curriculum(features, name):
    dataset = features.dataset
    singles = set(dataset.stage_ids("A"))
    core = set((*dataset.core_keys, *dataset.anchor_keys))
    anchors = {rid for rid in singles if dataset.observations[rid].keys[0] in core}
    combo_ids = set(dataset.stage_ids("C"))
    return {
        "A": (singles, singles),
        "B": (set(dataset.stage_ids("B")), set(dataset.stage_ids("B"))),
        "C": (combo_ids | (set() if name == "B2" else anchors if name == "B3" else singles), combo_ids),
    }


def _fit_stage(model, features, name, stage, ids, config, rng):
    mode = "chem_only" if stage == "A" else "bio_assisted" if name == "B2" else "train_dropout"
    valid_mode = "chem_only" if stage == "A" else "bio_assisted"
    weights = _stage_weights(name, stage, isinstance(model, DBARNet) and model.cfg.explicit)
    options = {"alignment": stage == "A"}
    train_ids = tuple(rid for rid in features.fold.train if rid in ids[0])
    val_ids = tuple(rid for rid in features.fold.validation if rid in ids[1])
    train, omitted_train = _batch(features, "train", train_ids, mode, include_d2_bio=stage == "A", **options)
    validation, omitted_val = _batch(features, "validation", val_ids, valid_mode, **options)
    rows = [features.dataset.observations[rid] for group in train for rid in group]
    report = {"stage": stage, "mode": mode, "validation_mode": valid_mode, "weights": weights,
              "train_ids": sorted(r.id for r in rows), "validation_ids": sorted(r for g in validation for r in g),
              "omitted_train": omitted_train, "omitted_validation": omitted_val, "history": []}
    reasons = []
    if not train:
        reasons.append("no_available_training_inputs")
    if not validation and stage != "B":
        reasons.append("no_available_independent_validation_inputs")
    elif not validation:
        report["validation_unavailable"] = "no_independent_D4_validation_panel"
    layers = {r.layer for r in rows}
    required = {"A": {"D1", "D2"}, "B": {"D4"}, "C": {"D3"}}[stage]
    reasons.extend(f"no_available_{layer}" for layer in sorted(required - layers))
    if stage == "C" and name != "B2" and not layers & {"D1", "D2"}:
        reasons.append("no_available_single_anchor")
    if stage == "B" and "residual" in weights and not any(r.residual_target is not None for r in rows):
        reasons.append("no_exact_D4_residual")
    if reasons:
        return report | {"status": "unavailable", "reasons": reasons}

    parameters = [{"params": list(model.parameters()), "lr": config.learning_rate, "name": "all"}]
    if stage == "B":
        chemistry = list(model.chem_encoder.parameters())
        chem_ids = {id(p) for p in chemistry}
        parameters = [
            {"params": chemistry, "lr": config.learning_rate * config.stage_b_chemical_factor, "name": "chemistry"},
            {"params": [p for p in model.parameters() if id(p) not in chem_ids],
             "lr": config.learning_rate, "name": "other"},
        ]
    decay = config.stage_c_weight_decay if stage == "C" else 0.
    optimizer = torch.optim.AdamW(parameters, weight_decay=decay)
    epochs = getattr(config, f"epochs_{stage.lower()}")
    initial = {key: val.detach().clone() for key, val in model.state_dict().items()}
    best_state, best_epoch, best_loss = None, 0, float("inf")
    for epoch in range(1, epochs + 1):
        ordered = [train[i] for i in rng.permutation(len(train))]
        model.train()
        record = {"epoch": epoch, "train": _epoch(model, features, "train", ordered, mode, stage, weights,
                                                   config, optimizer)}
        if validation:
            model.eval()
            with torch.no_grad():
                record["validation"] = _epoch(model, features, "validation", validation, valid_mode, stage,
                                               weights, config)
                if stage == "A":
                    record["p9_spearman"] = _stage_a_monitor(model, features, validation, config.batch_size)
            value = record["validation"]["loss"]
            if stage == "C" and value < best_loss:
                best_epoch, best_loss = epoch, value
                best_state = {key: val.detach().clone() for key, val in model.state_dict().items()}
        report["history"].append(record)
        if stage == "C" and epoch - best_epoch >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        report.update(best_epoch=best_epoch, best_validation_loss=best_loss)
    state = model.state_dict()
    return report | {"status": "trained", "weight_decay": decay, "initial_sha256": _weight_digest(initial),
                     "restored_sha256": _weight_digest(state),
                     "learning_rates": {group["name"]: group["lr"] for group in parameters},
                     "updated_parameters": [key for key, value in state.items() if not torch.equal(value, initial[key])]}


def train_fold(features, name, config):
    if features.dataset.training_permitted is not True:
        raise ValueError("calibrated training gate is closed")
    seed = int.from_bytes(hashlib.sha256(f"{features.fold.seed}/{features.fold.id}".encode()).digest()[:4], "big")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(features, name)
    logs = []
    for stage, ids in _curriculum(features, name).items():
        if stage != "C" and name in {"B2", "B3"}:
            logs.append({"stage": stage, "status": "excluded_by_baseline_design"})
        else:
            logs.append(_fit_stage(model, features, name, stage, ids, config, rng))
    ready = all(record["status"] != "unavailable" for record in logs)
    return (model.eval() if ready else None), {
        "status": "trained" if ready else "incomplete_curriculum", "stages": logs, "init_seed": seed,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "architecture": asdict(model.cfg) if isinstance(model, DBARNet) else
        {"morgan_bits": 2048, "member_widths": [64, 32], "aux_outputs": max(1, features.aux_dim)},
    }


@torch.no_grad()
def predict(model, features, ids, mode, config):
    groups, omitted = _batch(features, "test", ids, mode)
    results = {}
    for chunk in _chunks(groups, config.batch_size):
        inputs = features.batch("test", chunk, mode=_mode(mode)).tensors()
        output = model(**inputs) if isinstance(model, CalibratedDeepSets) else model(**inputs, eval_mode=_mode(mode))
        for i, group in enumerate(chunk):
            for rid in group:
                absolute, residual, col = features.combination_output(features.dataset.observations[rid])
                guess = float(output[absolute][i, col])
                delta = float(output[residual][i, col]) if residual in output and model.cfg.use_additive_backbone else None
                if not isfinite(guess) or (delta is not None and not isfinite(delta)):
                    raise ValueError("nonfinite calibrated prediction")
                results[rid] = (guess, delta)
    return results, omitted


def _checkpoint_metadata(features, name, config, synthetic):
    fold = features.fold
    model = make_model(features, name)
    return {"version": 2, "model": name, "seed": fold.seed, "fold": fold.id,
            "modes": list(MODES[fold.strategy]), "synthetic": synthetic, "training_config": asdict(config),
            "feature_state": features.state_dict(),
            "architecture": ({"morgan_bits": 2048, "member_widths": [64, 32]} if name == "B2" else asdict(model.cfg)),
            "aux_dim": max(1, features.aux_dim), "context_dim": features.context_dim}


def load_checkpoint(path, features, name, config, *, synthetic):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = _checkpoint_metadata(features, name, config, synthetic)
    if _json(payload["metadata"]) != _json(metadata):
        raise ValueError("checkpoint configuration, feature map or provenance mismatch")
    if _weight_digest(payload["state"]) != payload["state_sha256"]:
        raise ValueError("calibrated checkpoint tensor fingerprint mismatch")
    model = make_model(features, name)
    model.load_state_dict(payload["state"], strict=True)
    return model.eval()


def _assert_replay(live, restored):
    if live.keys() != restored.keys():
        raise ValueError("loaded checkpoint changed prediction coverage")
    for rid, values in live.items():
        for a, b in zip(values, restored[rid], strict=True):
            if (a is None) != (b is None) or (a is not None and abs(a - b) > REPLAY_ATOL):
                raise ValueError(f"loaded checkpoint prediction diverged: {rid}")


@torch.no_grad()
def _minimum_prediction(live, restored, features, mode, rid):
    if rid is None:
        return None
    tensors = features.batch("test", [rid], mode=_mode(mode)).tensors()
    if isinstance(live, CalibratedDeepSets):
        first, replay = live(**tensors), restored(**tensors)
        outputs = ["y_comb", "y_aux_omics"]
    else:
        first = live(**tensors, eval_mode=_mode(mode))
        replay = restored(**tensors, eval_mode=_mode(mode))
        outputs = ["y_comb", "delta_y_pred", "y_aux_omics", "delta_y_aux_pred"]
    for name in outputs:
        torch.testing.assert_close(first[name], replay[name], atol=REPLAY_ATOL, rtol=0)
    return {name: first[name][0].tolist() for name in outputs}


def _feature_sets(data, fold):
    train = set(fold.train)
    singles = set(data.stage_ids("A"))
    combos = set(data.stage_ids("C"))
    core = set((*data.core_keys, *data.anchor_keys))
    core_singles = {rid for rid in singles if data.observations[rid].keys[0] in core}
    return {
        "shared": CalibratedFoldFeatures(data, fold, fit_ids=sorted(train & (combos | singles | set(data.stage_ids("B"))))),
        "B2": CalibratedFoldFeatures(data, fold, chemistry="Morgan", fit_ids=sorted(train & combos)),
        "B3": CalibratedFoldFeatures(data, fold, fit_ids=sorted(train & (combos | core_singles))),
    }


def _fold_rows(data, fold, config, output, synthetic, previous):
    log = {"fold": fold.state_dict(), "models": {}, "features": {}}
    features = _feature_sets(data, fold) if fold.status == "ready" else {}
    log["features"] = {name: fit.state_dict() for name, fit in features.items()}
    combo_ids = set(data.stage_ids("C"))
    baseline = EndpointMean(data.observations[rid] for rid in fold.train if rid in combo_ids)
    fitted = {}
    eligible = tuple(rid for rid in fold.scored if rid not in fold.axis_unavailable)
    for name in MODELS[2:] if features else ():
        feat = features.get(name, features["shared"])
        path = output / "checkpoints" / f"{fold.seed}-{fold.id}-{name}.pt"
        if previous is None:
            model, report = train_fold(feat, name, config)
            if model is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                state = model.state_dict()
                torch.save({"metadata": _checkpoint_metadata(feat, name, config, synthetic),
                            "state": state, "state_sha256": _weight_digest(state)}, path)
                report["checkpoint"] = str(path.relative_to(output))
        else:
            report = dict(previous["models"][name])
            model = None
            if report["status"] == "trained" and report.get("checkpoint") == str(path.relative_to(output)):
                model = load_checkpoint(path, feat, name, config, synthetic=synthetic)
            elif report["status"] == "trained":
                raise ValueError("checkpoint path differs from canonical fold path")
        if model is not None:
            loaded = load_checkpoint(path, feat, name, config, synthetic=synthetic)
            fitted[name] = (feat, model, loaded)
            report["replay"] = {}
        log["models"][name] = report
    rows = []
    learned_interaction = {name for name, (_, model, _) in fitted.items()
                           if isinstance(model, DBARNet) and model.cfg.use_interaction
                           and model.cfg.use_additive_backbone}
    for mode in MODES[fold.strategy]:
        refs = features["shared"].scoring("test", fold.scored, mode=_mode(mode)) if features else {}
        predictions = {}
        for name, (feat, model, restored) in fitted.items():
            live, missed = predict(model, feat, eligible, mode, config)
            replay, _ = predict(restored, feat, eligible, mode, config)
            _assert_replay(live, replay)
            predictions[name] = live, missed
            first = next(iter(live), None)
            log["models"][name]["replay"][mode] = {
                "scored": len(live), "observation": first,
                "minimum_prediction": _minimum_prediction(model, restored, feat, mode, first)}
        for rid in fold.scored:
            row = data.observations[rid]
            ref = refs.get(rid, {}).get("reference")
            failure = (fold.axis_unavailable.get(rid) if features else
                       "ineligible_fold:" + ",".join(fold.reasons))
            models = {}
            for name in MODELS:
                delta = None
                if failure:
                    guess, reason = None, failure
                elif name == "B0":
                    guess, reason = baseline.predict(row)
                elif name == "B1":
                    reason = ref.b1_unavailable
                    guess = ref.b1 if reason is None else None
                elif name in predictions:
                    live, missing = predictions[name]
                    guess, delta = live.get(rid, (None, None))
                    reason = missing.get(rid, {}).get("reason")
                else:
                    guess, reason = None, "incomplete_curriculum"
                # The head can produce an offset even with delta_z disabled (B4a).
                # Score that ablation against the same measured additive reference as B0/B2.
                residual = delta if name in learned_interaction else None
                residual_basis = "model_interaction_and_readout_difference" if residual is not None else None
                if residual is None and guess is not None and row.b1_target is not None:
                    residual = guess - row.b1_target
                    residual_basis = "prediction_minus_scoring_reference"
                models[name] = {"prediction": guess, "reason": reason if guess is None else None,
                                "residual": residual, "residual_basis": residual_basis,
                                "model_readout_residual": delta}
            bliss_reason = failure or (ref.bliss_unavailable if ref else row.reference_reasons["bliss"])
            bliss = ref.bliss if ref and bliss_reason is None else None
            bliss_policy = None if bliss is None else (
                "includes_log2_dose_interpolation" if any(r.tier == "interpolated_dose" for r in row.references)
                else "all_members_exact_dose"
            )
            rows.append({"observation": rid, "fold": fold.id, "seed": fold.seed, "strategy": fold.strategy,
                         "mode": mode, "study": row.study, "pair": row.keys, "endpoint": row.endpoint,
                         "axis": row.axis, "condition": row.raw["condition"], "tier": row.raw["tier"],
                         "original_key": row.original_key, "source": row.raw["source"], "truth": row.scale.value,
                         "true_residual": row.residual_target, "b1_scoring_reference": row.b1_target,
                         "b1_forward_unavailable": row.reference_reasons["b1"] if ref is None else ref.b1_unavailable,
                         "bliss_fraction": bliss, "bliss_unavailable": bliss_reason,
                         "bliss_reference_policy": bliss_policy,
                         "reference_links": [asdict(link) for link in row.references], "models": models})
    return rows, log


def evaluate(data, output, *, config=TrainingConfig(), protocol=PROTOCOL, synthetic, previous=None):
    """The fixture and verified production entry use the same folds and fit kernel."""
    if data.training_permitted is not True:
        raise ValueError("calibrated training gate is closed")
    if not synthetic and data.versions.get("audit_verification") != "source_replay_verified":
        raise ValueError("production requires a source-replayed audit")
    if synthetic and data.versions.get("audit_verification"):
        raise ValueError("verified real inputs cannot enter engineering fixture output")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(output)
    historic = {(r["fold"]["seed"], r["fold"]["id"]): r for r in previous} if previous is not None else {}
    rows, folds, coverage = [], [], {}
    for seed in protocol["seeds"]:
        plan = make_splits(data, seed=seed)
        coverage[str(seed)] = {"unavailable": plan.unavailable, "study_support": plan.study_support}
        for fold in plan.folds:
            old = historic.pop((seed, fold.id)) if previous is not None else None
            fold_rows, report = _fold_rows(data, fold, config, output, synthetic, old)
            rows.extend(fold_rows)
            folds.append(report)
    if historic:
        raise ValueError("recorded fold is absent from the audited split plan")
    clusters = {}
    for label, options in (("pair_cluster", {"by_pair": True}), ("study_cluster", {"by_study": True})):
        groups, _ = _groups(tuple(data.observations.values()), **options)
        clusters[label] = {rid: group[0] for group in groups for rid in group}
    for row in rows:
        row.update({label: by_id[row["observation"]] for label, by_id in clusters.items()})
    return {"oof": rows, "folds": folds, "coverage": coverage, "synthetic": synthetic}
