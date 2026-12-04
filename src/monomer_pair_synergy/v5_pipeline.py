"""Run deterministic study-calibrated folds and serialize the frozen OOF format."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
import os
from pathlib import Path
import torch
from . import v5_training as training
from .training import TrainingConfig, MODES
from .dataset import _json
from .v4_training import (_save, _protocol, _plan, _clusters, _collect, _files,
                          THREAD_ENV, OOF_COLUMNS)
from .v4_audit import load_v4_audit
from .audit import sha

V4 = "20261127T230029-776a05"

def _write_fold(data, stage, clusters, fold):
    rows, report = training._fold_rows(data, fold, TrainingConfig(), stage, False, None)
    expected = {(mode, rid) for mode in MODES[fold.strategy] for rid in fold.scored}
    if len(rows) != len(expected) or {(r["mode"], r["observation"]) for r in rows} != expected:
        raise ValueError(f"unexpected OOF row coverage: {fold.id}")
    prefix = stage / "shards" / f"{fold.seed}-{fold.id}"
    counts = {}
    comparator_modes = {name: {} for name in training.MODELS[:2]}
    with prefix.with_suffix(".tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OOF_COLUMNS, delimiter="\t", lineterminator="\n")
        for row in rows:
            rid = row["observation"]
            values = {label: index[rid] for label, index in clusters.items()}
            models = row.pop("models")
            if tuple(models) != training.MODELS:
                raise ValueError(f"unexpected OOF model roster: {fold.id}")
            tier_c = row["tier"] == "C"
            if tier_c and (row["b1_scoring_reference"] is not None or row["true_residual"] is not None
                           or models["B1"]["prediction"] is not None):
                raise ValueError(f"Tier-C reference leaked into OOF: {rid}")
            counts.setdefault(row["mode"], Counter()).update({
                "rows": 1, "exact_reference": row["b1_scoring_reference"] is not None,
                "true_residual": row["true_residual"] is not None,
                "b1_forward": models["B1"]["prediction"] is not None,
            })
            for name, result in models.items():
                if name in comparator_modes:
                    comparator_modes[name].setdefault(row["mode"], Counter()).update(
                        (result["reason"] or "computed",))
                line = {**row, **values, "model": name, **result}
                writer.writerow({key: _json(value) if isinstance(value, (tuple, list, dict)) else value
                                 for key, value in line.items()})
    for name, modes in comparator_modes.items():
        report["models"][name] = {
            "status": "computed" if any(mode["computed"] for mode in modes.values()) else "unavailable",
            "outcomes_by_mode": modes,
            "reasons": fold.reasons if fold.status != "ready" else (),
        }
    for name in training.MODELS[2:]:
        if name not in report["models"]:
            report["models"][name] = {"status": "unavailable", "reasons": fold.reasons, "stages": []}
    _save(prefix.with_suffix(".json"), report)
    return prefix, counts


_WORKER = None


def _init_worker(data, stage, clusters):
    global _WORKER
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _WORKER = data, stage, clusters


def _fit_worker(fold):
    return _write_fold(*_WORKER, fold)



def run_stage(root, run, stage, workers):
    if stage == "v4.1":
        data = load_v4_audit(root, V4)
        output = run / "v4_1_reweighted"
    else:
        from .v5_audit import load_v5
        data = load_v5(root, run)
        output = run / "v5_full"
    output.mkdir(parents=True, exist_ok=True)
    (output / "shards").mkdir(exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    folds, coverage = _plan(data)
    protocol = _protocol() | {"stage": stage, "study_balance": "clip(mean(N)/sqrt(N),0.25,4); weighted batch mean",
                              "stage_c_aux_weight": .1, "context_lr_multiplier": 2., "min_epochs_c": 15}
    _save(output / "protocol.json", protocol)
    os.environ.update(dict.fromkeys(THREAD_ENV, "1"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(data, output, _clusters(data))) as pool:
        _collect(output, folds, coverage, pool.map(_fit_worker, folds))
    _save(output / "split_scope.json", coverage)
    _save(output / "training_manifest.json", {"stage": stage, "audit": data.versions, "files": _files(output),
          "code": {p.name:sha(p) for p in (Path(__file__), Path(training.__file__))}})
