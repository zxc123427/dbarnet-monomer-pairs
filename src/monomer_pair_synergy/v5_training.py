"""Fold-local study-balanced training on the frozen calibrated model architecture."""
from collections import Counter
from dataclasses import asdict
from math import sqrt
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .baselines import EndpointMean
from .model import DBARNet
from .calibrated_training import (
    MODELS, CalibratedDeepSets, make_model, _stage_weights, _curriculum, _masked_loss,
    apply_potency_bounds, predict, load_checkpoint, _checkpoint_metadata,
    _assert_replay, _minimum_prediction, _feature_sets,
)
from .training import MODES, _batch, _chunks, _mode, _weight_digest, _stage_a_monitor


def study_weights(rows):
    counts = Counter((row.layer, row.study) for row in rows)
    mean = sum(counts.values()) / max(len(counts), 1)
    return {key: min(4., max(.25, mean / sqrt(n))) for key, n in counts.items()}


def weighted_huber(pred, truth, mask, weights, delta):
    weights = weights.expand_as(truth)[mask]
    errors = F.huber_loss(pred[mask].to(truth.dtype), truth[mask], reduction="none", delta=delta)
    return (errors * weights).sum() / weights.sum().clamp_min(1e-12)


def _batch_terms(model, features, side, groups, mode, stage, weights, balance=None):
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
    panel_weights = None
    if balance:
        observations = features.dataset.observations
        keys = [(observations[g[0]].layer, observations[g[0]].study) for g in groups]
        panel_weights = torch.tensor([balance[key] for key in keys], dtype=torch.float64)[:, None]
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
        if panel_weights is not None and "single" in supervision:
            losses["single"] = weighted_huber(pred["y_comb"], *targets["single"], panel_weights, model.cfg.huber_delta)
        if d2 is not None and d2[0].numel():
            idx, axis = d2
            guess, other = model.bio_single_readout(inputs, idx, axis)
            truth = targets["single"][0][idx, axis]
            loss = _masked_loss(model, guess, (truth, torch.ones_like(truth, dtype=torch.bool)))
            if panel_weights is not None:
                loss = weighted_huber(guess, truth, torch.ones_like(truth, dtype=torch.bool),
                                      panel_weights[idx, 0], model.cfg.huber_delta)
            n = idx.numel()
            prior = counts["single"]
            losses["single"] = (losses["single"] * prior + loss * n) / (prior + n)
            counts.update(single_biology=n, single_biology_with_other_axis=int(other.sum()))
            counts["single"] += n
        if model.cfg.explicit:
            counts["cross_axis_l1"] = 1
    if panel_weights is not None and "absolute" in weights:
        delta = model.cfg.huber_delta if isinstance(model, DBARNet) else 1.
        for channel, output in (("combined", "y_comb"), ("aux", "y_aux_omics")):
            if counts[channel]:
                losses[channel] = weighted_huber(pred[output], *targets[channel], panel_weights, delta)
    if "residual" not in weights:
        counts["core_residual"] = counts["aux_residual"] = 0
    for term, (first, second) in (("absolute", ("combined", "aux")), ("residual", ("core_residual", "aux_residual"))):
        if term in weights:
            counts[term] = counts[first] + counts[second]
            losses[term] = (losses[first] * counts[first] + losses[second] * counts[second]) / max(counts[term], 1)
    return losses, counts


def _epoch(model, features, side, groups, mode, stage, weights, config, optimizer=None, balance=None):
    totals, counts = Counter(), Counter()
    for chunk in _chunks(groups, config.batch_size):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        losses, n = _batch_terms(model, features, side, chunk, mode, stage, weights, balance)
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


def _fit_stage(model, features, name, stage, ids, config, rng):
    mode = "chem_only" if stage == "A" else "bio_assisted" if name == "B2" else "train_dropout"
    valid_mode = "chem_only" if stage == "A" else "bio_assisted"
    weights = _stage_weights(name, stage, isinstance(model, DBARNet) and model.cfg.explicit)
    if stage == "C" and name != "B2":
        weights.update(single=.10, potency=.10)
    options = {"alignment": stage == "A"}
    train_ids = tuple(rid for rid in features.fold.train if rid in ids[0])
    val_ids = tuple(rid for rid in features.fold.validation if rid in ids[1])
    train, omitted_train = _batch(features, "train", train_ids, mode, include_d2_bio=stage == "A", **options)
    validation, omitted_val = _batch(features, "validation", val_ids, valid_mode, **options)
    rows = [features.dataset.observations[rid] for group in train for rid in group]
    balance = study_weights(rows) if stage in {"A", "C"} else None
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
    if stage == "C":
        context = [param for key, param in model.named_parameters()
                   if ".background." in key or ".slope." in key]
        if context:
            selected = {id(p) for p in context}
            parameters = [{"params": context, "lr": 2 * config.learning_rate, "name": "context"},
                          {"params": [p for p in model.parameters() if id(p) not in selected],
                           "lr": config.learning_rate, "name": "other"}]
    decay = config.stage_c_weight_decay if stage == "C" else 0.
    optimizer = torch.optim.AdamW(parameters, weight_decay=decay)
    epochs = getattr(config, f"epochs_{stage.lower()}")
    initial = {key: val.detach().clone() for key, val in model.state_dict().items()}
    best_state, best_epoch, best_loss = None, 0, float("inf")
    for epoch in range(1, epochs + 1):
        ordered = [train[i] for i in rng.permutation(len(train))]
        model.train()
        record = {"epoch": epoch, "train": _epoch(model, features, "train", ordered, mode, stage, weights,
                                                   config, optimizer, balance)}
        if validation:
            model.eval()
            with torch.no_grad():
                record["validation"] = _epoch(model, features, "validation", validation, valid_mode, stage,
                                               weights, config)
                if stage == "A":
                    record["p9_spearman"] = _stage_a_monitor(model, features, validation, config.batch_size)
            value = record["validation"]["loss"]
            if stage == "C" and epoch >= 15 and value < best_loss:
                best_epoch, best_loss = epoch, value
                best_state = {key: val.detach().clone() for key, val in model.state_dict().items()}
        report["history"].append(record)
        if stage == "C" and epoch >= 15 and epoch - best_epoch >= config.patience:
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


