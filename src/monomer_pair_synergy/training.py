"""Fold-local DBAR curriculum and matched baseline evaluation."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
import hashlib
from statistics import fmean

import numpy as np
import torch

from .baselines import MODELS, ConcatenatedDeepSets, EndpointMean
from .benchmark_metrics import PROTOCOL, decisions, spearman, summarize_oof
from .dataset import FoldFeatures, P9
from .model import DBARConfig, DBARNet, masked_huber_loss
from .splits import _groups, make_splits


MODES = {"split-1": ("chem_only", "bio_assisted"), "split-2": ("member_blind",),
         "split-3": ("chem_only", "bio_assisted")}
REPLAY_ATOL = 1e-7


@dataclass(frozen=True)
class TrainingConfig:
    epochs_a: int = 150
    epochs_b: int = 100
    epochs_c: int = 120
    patience: int = 20
    batch_size: int = 128
    learning_rate: float = 0.001
    stage_b_chemical_factor: float = 0.1
    stage_c_weight_decay: float = 0.001

    def __post_init__(self):
        if min(self.epochs_a, self.epochs_b, self.epochs_c, self.patience, self.batch_size) < 1:
            raise ValueError("epochs, patience and batch size must be positive")


def _weight_digest(state):
    result = hashlib.sha256()
    for key, parameter in sorted(state.items()):
        result.update(key.encode())
        result.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def _ids(features, side, layers):
    return tuple(rid for rid in getattr(features.fold, side)
                 if features.dataset.observations[rid].layer in layers)


def _mode(mode):
    return "bio_assisted" if mode == "member_blind" else mode


def _loss(model, prediction, supervision, weights):
    if isinstance(model, ConcatenatedDeepSets):
        return {"combined": masked_huber_loss(prediction, *supervision["combined"])}
    return model.losses(prediction, **{key: value for key, value in supervision.items() if key in weights})


def _forward(model, tensors, mode):
    if isinstance(model, ConcatenatedDeepSets):
        return model(**tensors)
    return model(**tensors, eval_mode=_mode(mode))


def _batch(features, side, ids, mode, *, alignment=False, include_d2_bio=False):
    groups = features.panel_groups(side, ids)
    batch = features.batch(side, groups, mode=_mode(mode), single_alignment=alignment)
    missing = dict(batch.unavailable)
    if features.chemistry == "Morgan":
        invalid = batch.inputs["valid_mask"] & ~batch.inputs["has_chem"]
        for group, keys, masks in zip(batch.ids, batch.members, invalid, strict=True):
            if masks.any():
                missing[group] = {"reason": "required_morgan_fingerprint_unavailable",
                                  "members": tuple(key for key, mask in zip(keys, masks) if mask)}
    if include_d2_bio:
        missing = {group: failure for group, failure in missing.items()
                   if features.dataset.observations[group[0]].layer != "D2"}
    eligible = [group for group in groups if group not in missing]
    return eligible, {rid: reason for group, reason in missing.items() for rid in group}


def _chunks(items, size):
    iterator = iter(items)
    while chunk := tuple(islice(iterator, size)):
        yield chunk


def _bio_single_readout(model, tensors, rows, axes):
    """Withhold the supervised axis from each requested D2 readout."""
    values = tensors["s_bio"][rows]
    observed = tensors["m_bio"][rows].clone()
    indices = torch.arange(len(rows), device=rows.device)
    observed[indices, 0, axes] = False
    retained = observed[:, 0].any(dim=-1)
    latent, _ = model.bio_encoder(values.masked_fill(~observed, 0), observed)
    dosed = model.dose_modulator(latent, tensors["dose_uM"][rows], tensors["valid_mask"][rows])
    output = model.panel_head(torch.cat((dosed[:, 0], tensors["ctx_vec"][rows]), dim=-1))
    return output[indices, axes], retained


def _loss_batches(model, features, side, groups, mode, config, stage, weights, optimizer=None):
    totals = {name: 0. for name in weights}
    stage_a_train = stage == "A" and side == "train"
    counts = {name: 0 for name in ("single", "potency", "combined", "aux", "core_residual", "aux_residual", "align")}
    if stage_a_train:
        counts.update(bio_single=0, bio_single_with_other_axis=0)
    for groups_batch in _chunks(groups, config.batch_size):
        batch = features.batch(side, groups_batch, mode=_mode(mode), single_alignment=stage == "A")
        tensors = batch.tensors()
        supervision = features.supervision(side, groups_batch)
        chemistry_inputs = tensors
        if stage_a_train:
            targets, single_mask = supervision["single"]
            is_d2 = torch.as_tensor([layer == "D2" for layer in batch.layers], device=single_mask.device)
            bio_rows, bio_axes = torch.where(single_mask & is_d2[:, None])
            chemistry_valid = tensors["valid_mask"] & tensors["has_chem"]
            chemistry_inputs = tensors | {"valid_mask": chemistry_valid}
            supervision["single"] = targets, single_mask & chemistry_valid.any(dim=-1, keepdim=True)
        observed = {name: int(mask.sum()) for name, (_, mask) in supervision.items()}
        observed["align"] = int((chemistry_inputs["valid_mask"] & tensors["has_chem"] &
                                 tensors["m_bio"].any(dim=-1)).sum())
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        prediction = _forward(model, chemistry_inputs, mode)
        if "potency" in weights:
            # Inactive labels constrain potency from above. Exact IC50 observations are two-sided.
            censored = torch.zeros_like(supervision["potency"][1])
            for i, group in enumerate(groups_batch):
                for rid in group:
                    row = features.dataset.observations[rid]
                    if row.potency and row.scale.censored:
                        censored[i, 0, P9.index(row.axis)] = True
            potency = prediction["potency_pred"]
            bound = supervision["potency"][0].to(potency.dtype)
            prediction["potency_pred"] = torch.where(censored & (potency < bound), bound, potency)
        losses = _loss(model, prediction, supervision, weights)
        if stage_a_train and bio_rows.numel():
            bio_guess, other_axis = _bio_single_readout(model, tensors, bio_rows, bio_axes)
            bio_targets = targets[bio_rows, bio_axes]
            bio_loss = masked_huber_loss(bio_guess, bio_targets, torch.ones_like(bio_targets, dtype=torch.bool),
                                         delta=model.cfg.huber_delta)
            bio_n = bio_rows.numel()
            chem_n = observed["single"]
            losses["single"] = (chem_n * losses["single"] + bio_n * bio_loss) / (chem_n + bio_n)
            observed["single"] += bio_n
            observed["bio_single"] = bio_n
            observed["bio_single_with_other_axis"] = int(other_axis.sum())
        for name, count in observed.items():
            counts[name] += count
        total = sum(losses[name] * factor for name, factor in weights.items())
        if not torch.isfinite(total):
            raise ValueError("nonfinite fold training or validation loss")
        if optimizer is not None:
            total.backward()
            optimizer.step()
        for name in weights:
            totals[name] += float(losses[name].detach()) * observed[name]
    channels = {name: totals[name] / counts[name] if counts[name] else 0. for name in weights}
    return {"loss": sum(channels[name] * factor for name, factor in weights.items()),
            "channels": channels, "counts": counts}


@torch.no_grad()
def _stage_a_monitor(model, features, groups, batch_size):
    by_axis = {key: {axis: ([], [], []) for axis in P9} for key in ("single", "potency")}
    for chunk in _chunks(groups, batch_size):
        batch = features.batch("validation", chunk, mode="chem_only", single_alignment=True)
        pred = _forward(model, batch.tensors(), "chem_only")
        target = features.supervision("validation", chunk)
        for channel, value in (("single", pred["y_comb"]), ("potency", pred["potency_pred"][:, 0])):
            truth, mask = target[channel]
            if channel == "potency":
                truth, mask = truth[:, 0], mask[:, 0]
            for col, axis in enumerate(P9):
                found = mask[:, col].clone()
                if channel == "potency":
                    for i, group in enumerate(chunk):
                        if any(features.dataset.observations[rid].potency and
                               features.dataset.observations[rid].scale.censored and
                               features.dataset.observations[rid].axis == axis for rid in group):
                            found[i] = False
                actual, predicted, keys = by_axis[channel][axis]
                actual.extend(truth[found, col].tolist())
                predicted.extend(value[found, col].tolist())
                keys.extend(member[0] for member, present in zip(batch.members, found.tolist()) if present)
    result = {}
    for channel, slots in by_axis.items():
        result[channel] = {}
        for axis, (truth, pred, keys) in slots.items():
            rho, reason = spearman(truth, pred)
            molecules = sorted(set(keys))
            molecule_truth = [fmean(t for t, member in zip(truth, keys) if member == key) for key in molecules]
            molecule_pred = [fmean(t for t, member in zip(pred, keys) if member == key) for key in molecules]
            molecule_rho, molecule_reason = spearman(molecule_truth, molecule_pred)
            result[channel][axis] = {"rho": rho, "reason": reason, "n": len(truth),
                                     "molecule_rho": molecule_rho, "molecule_reason": molecule_reason,
                                     "validation_molecules": molecules}
    return result


def _fit_stage(model, features, stage, train_ids, validation_ids, config, *, model_name, rng):
    specs = {
        "A": ("chem_only", config.epochs_a, {"single": 1, "potency": 1, "align": .5}),
        "B": ("train_dropout", config.epochs_b, {"aux": 1, "aux_residual": 1}),
        "C": ("train_dropout", config.epochs_c, {"single": .3, "potency": .3, "align": .5,
                                              "combined": 1, "core_residual": 1}),
    }
    mode, epochs, weights = specs[stage]
    if model_name == "B2":
        weights = {"combined": 1}
    elif model_name == "B4b":
        weights = {key: value for key, value in weights.items() if not key.endswith("_residual")}
    validation_mode = "chem_only" if stage == "A" else "bio_assisted"
    train, omitted_train = _batch(features, "train", train_ids, mode, alignment=stage == "A",
                                  include_d2_bio=stage == "A")
    validation, omitted_validation = _batch(features, "validation", validation_ids, validation_mode,
                                            alignment=stage == "A")
    train_rows = [features.dataset.observations[rid] for group in train for rid in group]
    valid_rows = [features.dataset.observations[rid] for group in validation for rid in group]
    report = {"stage": stage, "train_ids": sorted(row.id for row in train_rows),
              "validation_ids": sorted(row.id for row in valid_rows), "omitted_train": omitted_train,
              "omitted_validation": omitted_validation, "weights": weights, "history": []}
    if stage == "A":
        report["single_supervision"] = {
            "chemistry": "D1/D2 with structure",
            "biology": "train D2 only; omit target axis value and mask; all-missing trains the prior",
            "weighting": "equal per measured route-target",
            "validation": "chem_only",
        }
    reasons = []
    if not train:
        reasons.append("no_available_training_inputs")
    if stage == "A":
        for layer in ("D1", "D2"):
            if not any(row.layer == layer for row in train_rows):
                reasons.append(f"no_{layer}_for_stage_a")
        if not validation:
            reasons.append("no_available_heldout_single_molecule_validation")
    if stage == "B" and "aux_residual" in weights and not any(row.references for row in train_rows):
        reasons.append("no_D4_aux_residual_supervision")
    if stage == "C":
        if not any(row.layer == "D3" for row in train_rows):
            reasons.append("no_D3_for_stage_c")
        if not any(row.layer == "D3" for row in valid_rows):
            reasons.append("no_available_training_side_D3_validation")
        if model_name != "B2" and not any(row.layer in ("D1", "D2") for row in train_rows):
            reasons.append("no_single_drug_anchors_for_stage_c")
    if reasons:
        return report | {"status": "unavailable", "reasons": reasons}

    if stage == "B":
        chemical = list(model.chem_encoder.parameters())
        chemical_ids = {id(param) for param in chemical}
        params = [{"params": chemical, "lr": config.learning_rate * config.stage_b_chemical_factor,
                   "group": "chemical"},
                  {"params": [p for p in model.parameters() if id(p) not in chemical_ids],
                   "lr": config.learning_rate, "group": "other"}]
    else:
        params = [{"params": list(model.parameters()), "lr": config.learning_rate, "group": "all"}]
    weight_decay = config.stage_c_weight_decay if stage == "C" else 0
    optimizer = torch.optim.AdamW(params, weight_decay=weight_decay)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    initial_sha = _weight_digest(before)
    best, best_epoch, best_loss = None, None, float("inf")
    for epoch in range(1, epochs + 1):
        train_epoch = [train[index] for index in rng.permutation(len(train))]
        model.train()
        train_stats = _loss_batches(model, features, "train", train_epoch, mode, config, stage, weights, optimizer)
        record = {"epoch": epoch, "train": train_stats}
        if validation:
            model.eval()
            with torch.no_grad():
                validation_stats = _loss_batches(model, features, "validation", validation,
                                                 validation_mode, config, stage, weights)
            record["validation"] = validation_stats
            if stage == "A":
                record["p9_spearman"] = _stage_a_monitor(model, features, validation, config.batch_size)
            if stage == "C" and validation_stats["loss"] < best_loss:
                best_loss, best_epoch = validation_stats["loss"], epoch
                best = deepcopy(model.state_dict())
                record["best_checkpoint_sha256"] = _weight_digest(best)
        report["history"].append(record)
        if stage == "C" and epoch - best_epoch >= config.patience:
            break
    report.update(status="trained", initial_sha256=initial_sha, final_epoch_sha256=_weight_digest(model.state_dict()),
                  lr={group["group"]: group["lr"] for group in params}, weight_decay=weight_decay)
    if best is not None:
        model.load_state_dict(best)
        report.update(best_epoch=best_epoch, best_validation_loss=best_loss)
    state = model.state_dict()
    return report | {"restored_sha256": _weight_digest(state),
                     "updated_parameters": [key for key, value in state.items() if not torch.equal(value, before[key])]}


def train_fold(features, model_name, config):
    """Fit a comparator using only the verified train and validation partitions."""
    if model_name not in MODELS[2:]:
        raise ValueError("only B2, B3, B4a, B4b and DBAR-Net are trainable")
    seed = int.from_bytes(hashlib.sha256(f"{features.fold.seed}/{features.fold.id}".encode()).digest()[:4], "big")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (ConcatenatedDeepSets(features.context_dim) if model_name == "B2" else DBARNet(
        DBARConfig(chem_dim=features.chem_dim, ctx_dim=features.context_dim,
                   use_interaction=model_name != "B4a", use_additive_backbone=model_name != "B4b"),
        aux_omics_dim=max(1, features.aux_dim)))
    training = []
    for stage, layers, val_layers in (
        ("A", {"D1", "D2"}, {"D1", "D2"}),
        ("B", {"D4"}, set()),
        ("C", set() if model_name == "B2" else {"D2"}, {"D3"}),
    ):
        if stage != "C" and model_name in {"B2", "B3"}:
            training.append({"stage": stage, "status": "excluded_by_baseline_design"})
            continue
        if stage == "C":
            layers = {"D3"} | layers | ({"D1"} if model_name not in {"B2", "B3"} else set())
        fit = _fit_stage(model, features, stage, _ids(features, "train", layers),
                         _ids(features, "validation", val_layers), config, model_name=model_name, rng=rng)
        training.append(fit)
    ready = all(report["status"] != "unavailable" for report in training)
    return (model.eval() if ready else None), {"config": model_name, "seed": seed, "stages": training,
                                               "status": "trained" if ready else "incomplete_curriculum"}


def checkpoint_payload(model, model_name, features):
    return {"model_name": model_name, "context_dim": features.context_dim, "feature_state": features.state_dict(),
            "aux_dim": None if model_name == "B2" else model.aux_omics_head.out_features,
            "config": None if model_name == "B2" else asdict(model.cfg),
            "state_dict": model.state_dict(), "state_sha256": _weight_digest(model.state_dict())}


def load_checkpoint(payload):
    model = (ConcatenatedDeepSets(payload["context_dim"]) if payload["model_name"] == "B2"
             else DBARNet(DBARConfig(**payload["config"]), aux_omics_dim=payload["aux_dim"]))
    if _weight_digest(payload["state_dict"]) != payload["state_sha256"]:
        raise ValueError("checkpoint tensor fingerprint mismatch")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval()


@torch.no_grad()
def predict(model, features, ids, mode, config):
    predictions = {}
    groups, unavailable = _batch(features, "test", ids, mode)
    for chunk in _chunks(groups, config.batch_size):
        tensors = features.batch("test", chunk, mode=_mode(mode)).tensors()
        output = _forward(model, tensors, mode)
        absolute = output if isinstance(model, ConcatenatedDeepSets) else output["y_comb"]
        residual = None if isinstance(model, ConcatenatedDeepSets) else output["delta_y_pred"]
        for i, group in enumerate(chunk):
            for rid in group:
                axis = P9.index(features.dataset.observations[rid].axis)
                predictions[rid] = (float(absolute[i, axis]), float(residual[i, axis]) if residual is not None else None)
    return predictions, unavailable


def _prediction(guess, reason, row, reference, *, model_residual=None):
    original = row.scale.inverse(guess)
    residual = guess - reference.additive if guess is not None and reference.additive is not None else None
    return {"prediction": guess, "original_prediction": original, "reason": reason if guess is None else None,
            "inverse_reason": (row.scale.inverse_reason or "nonfinite_inverse") if guess is not None
            and original is None else None, "residual": model_residual if model_residual is not None else residual,
            "scoring_reference_residual": residual, "model_internal_residual": model_residual}


def _replay_check(path, live, features, fold, config, mode, ids):
    model = load_checkpoint(torch.load(path, weights_only=True, map_location="cpu"))
    restored, _ = predict(model, features, ids, mode, config)
    if restored.keys() != live.keys() or any(
            not np.allclose([v for v in pred if v is not None],
                            [v for v in restored[rid] if v is not None], atol=REPLAY_ATOL, rtol=0)
            for rid, pred in live.items()):
        raise ValueError(f"checkpoint replay differs for {fold.id}/{mode}")
    return {"mode": mode, "rows": len(restored), "atol": REPLAY_ATOL}


def evaluate_fold(dataset, fold, config, checkpoint_dir, *, chemistry="C1", frozen_vectors=None):
    """Run all configurations on one immutable fold and keep unavailable rows in the matrix."""
    rows, audit = [], {"fold": fold.state_dict(), "models": {}}
    eligible = tuple(rid for rid in fold.scored if rid not in fold.axis_unavailable)
    features = {}
    c2_unavailable = False
    models = {}
    checkpoints = {}
    if fold.status == "ready":
        # Use the same fitted state for each ablation, with raw Morgan specific to B2.
        features["C"] = FoldFeatures(dataset, fold, chemistry=chemistry, frozen_vectors=frozen_vectors)
        d3 = _ids(features["C"], "train", {"D3"})
        d23 = _ids(features["C"], "train", {"D2", "D3"})
        features["B2"] = FoldFeatures(dataset, fold, chemistry="Morgan", fit_ids=d3)
        features["B3"] = FoldFeatures(dataset, fold, chemistry=chemistry, frozen_vectors=frozen_vectors, fit_ids=d23)
        audit["feature_state"] = {k: v.state_dict() for k, v in features.items()}
        if chemistry == "C2":
            c2 = {side: features["C"].comparison_status(side) for side in ("train", "validation", "test")}
            audit["c2_coverage"] = c2
            c2_unavailable = not all(s["eligible"] for s in c2.values())
        if c2_unavailable:
            audit["status"] = "c2_frozen_vector_coverage_incomplete"
        for name in () if c2_unavailable else MODELS[2:]:
            fitted = features.get(name, features["C"])
            model, record = train_fold(fitted, name, config)
            if model is not None:
                models[name] = model
                path = checkpoint_dir / f"{fold.seed}-{fold.id}-{chemistry}-{name}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint_payload(model, name, fitted), path)
                checkpoints[name] = path
                record["checkpoint"] = path.name
                record["replay"] = []
            audit["models"][name] = record
    baseline = EndpointMean([dataset.observations[rid] for rid in fold.train
                             if dataset.observations[rid].layer == "D3"])
    for mode in MODES[fold.strategy]:
        reference_scores = features["C"].scoring("test", fold.scored, mode=_mode(mode)) if features else {}
        predictions = {}
        for name, model in models.items():
            fitted = features.get(name, features["C"])
            live, omitted = predict(model, fitted, eligible, mode, config)
            predictions[name] = live, omitted
            audit["models"][name]["replay"].append(_replay_check(
                checkpoints[name], live, fitted, fold, config, mode, eligible))
        for rid in fold.scored:
            row = dataset.observations[rid]
            reference = reference_scores.get(rid, {}).get("reference")
            failure = fold.axis_unavailable.get(rid)
            if not features:
                failure = "ineligible_fold:" + ",".join(fold.reasons)
            qref = asdict(reference) if reference is not None else None
            bounded_bliss = (reference.bliss if reference and row.scale.method == "inhibition_percent"
                             and all(ref.tier == "exact_dose" for ref in row.references) else None)
            if qref is not None:
                qref["bliss"] = bounded_bliss
            payload = {"observation": rid, "original_key": row.original_key, "fold": fold.id,
                       "strategy": fold.strategy, "seed": fold.seed, "mode": mode, "study": row.study,
                       "pair": row.keys, "condition": row.raw["condition"], "endpoint": row.endpoint,
                       "axis": row.axis, "scale": asdict(row.scale), "original_truth": row.scale.original,
                       "truth": row.scale.value, "true_residual": qref["residual"] if qref else None,
                       "reference": qref, "reference_links": [asdict(ref) for ref in row.references],
                       "b1_bliss_fraction": (bounded_bliss if reference and reference.b1_unavailable is None
                                             else None),
                       "blind_members": fold.blind_keys, "chemistry": chemistry, "models": {}}
            for name in MODELS:
                internal = None
                if failure:
                    guess, reason = None, failure
                elif name == "B0":
                    guess, reason = baseline.predict(row)
                    payload["b0_rule"] = reason
                elif name == "B1":
                    guess, reason = reference.b1, reference.b1_unavailable
                elif name not in models:
                    guess, reason = None, ("c2_frozen_vector_coverage_incomplete" if c2_unavailable
                                           else "incomplete_curriculum")
                else:
                    live, omitted = predictions[name]
                    guess, internal = live.get(rid, (None, None))
                    reason = omitted.get(rid, {}).get("reason", "prediction_unavailable")
                payload["models"][name] = (_prediction(guess, reason, row, reference, model_residual=internal)
                                            if reference else {"prediction": None, "reason": reason,
                                                              "original_prediction": None, "residual": None})
            rows.append(payload)
    return rows, audit


def evaluate(dataset, checkpoint_dir, *, config=TrainingConfig(), protocol=PROTOCOL,
             chemistry="C1", frozen_vectors=None, strategies=None):
    """Run the engineering/real shared kernel. Production calls through verified audit I/O."""
    if not dataset.training_permitted:
        raise ValueError("training not permitted by audited dataset")
    all_rows, folds, coverage = [], [], {}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in protocol["seeds"]:
        plan = make_splits(dataset, seed=seed, **({} if strategies is None else {"strategies": strategies}))
        coverage[seed] = {"unavailable": plan.unavailable, "study_support": plan.study_support}
        for fold in plan.folds:
            rows, record = evaluate_fold(dataset, fold, config, Path(checkpoint_dir), chemistry=chemistry,
                                         frozen_vectors=frozen_vectors)
            folds.append(record)
            all_rows.extend(rows)
    def clusters(**grouping):
        groups, _ = _groups(tuple(dataset.observations.values()), **grouping)
        return {rid: group[0] for group in groups for rid in group}

    pair_clusters = clusters(by_pair=True)
    study_clusters = clusters(by_study=True)
    for row in all_rows:
        rid = row["observation"]
        row.update(pair_cluster=pair_clusters[rid], study_cluster=study_clusters[rid])
    metrics = summarize_oof(all_rows, protocol)
    decision = decisions(metrics, protocol=protocol)
    return {"oof": all_rows, "folds": folds, "coverage": coverage, "metrics": metrics, "decisions": decision}
