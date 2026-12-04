"""Run the frozen nine-model curriculum on the verified v4 audit."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from fcntl import flock, LOCK_EX
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
from tempfile import mkdtemp

import numpy
import scipy
import torch
from rdkit import rdBase

from . import calibrated_training as training
from . import v4_audit
from .audit import sha
from .benchmark_metrics import PROTOCOL
from .dataset import _json
from .splits import _groups, make_splits, verify_fold
from .training import MODES, TrainingConfig

MANIFEST = "training_manifest.json"
TABLES = ("fold_training.json", "split_scope.json", "oof_predictions.tsv", "protocol.json")
OOF_COLUMNS = (
    "observation", "fold", "strategy", "seed", "mode", "model", "study", "pair", "endpoint",
    "axis", "condition", "tier", "original_key", "source", "truth", "true_residual",
    "b1_scoring_reference", "b1_forward_unavailable", "bliss_fraction", "bliss_unavailable",
    "bliss_reference_policy", "reference_links", "pair_cluster", "study_cluster", "prediction",
    "reason", "residual", "residual_basis", "model_readout_residual",
)
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, value):
    path.write_text(_json(value) + "\n", encoding="utf-8")


def _protocol():
    return {
        "config": asdict(TrainingConfig()), "models": list(training.MODELS), "protocol": PROTOCOL,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "rdkit": rdBase.rdkitVersion,
        },
        "synthetic": False,
    }


def _provenance(root, data, protocol):
    if not data.training_permitted or data.versions.get("audit_verification") != "source_replay_verified":
        raise ValueError("production training requires an open, source-replayed v4 audit")
    baseline = root / "runs" / v4_audit.BASELINE / "modeling" / "v3"
    manifest = baseline / "artifact_manifest.json"
    receipts = _load(manifest)
    protocol_path = baseline / "protocol.json"
    status_path = baseline / "training_status_v3.json"
    for path in (protocol_path, status_path):
        if sha(path) != receipts[path.name]:
            raise ValueError(f"frozen v3 model receipt mismatch: {path.name}")
    frozen = _load(protocol_path)
    for key in ("config", "models", "protocol", "synthetic"):
        if _json(protocol[key]) != _json(frozen[key]):
            raise ValueError(f"production training differs from frozen v3 {key}")
    code = _load(status_path)["versions"]["code"]
    for name, digest in code.items():
        if sha(root / name) != digest:
            raise ValueError(f"frozen v3 training code differs: {name}")
    path = Path(__file__).resolve().relative_to(root)
    return {
        "schema": "monomer_pair_training_v4",
        "run_id": data.versions["run_id"],
        "audit": data.versions,
        "baseline_modeling": {str(p.relative_to(root)): sha(p) for p in (manifest, protocol_path, status_path)},
        "code": dict(code, **{str(path): sha(root / path)}),
        "determinism": {"device": "cpu", "torch_num_threads": 1, "torch_deterministic_algorithms": True,
                        "worker_thread_environment": dict.fromkeys(THREAD_ENV, "1")},
    }


def _plan(data):
    coverage = {}
    folds = []
    combo_ids = set(data.stage_ids("C"))
    for seed in PROTOCOL["seeds"]:
        plan = make_splits(data, seed=seed)
        scored = Counter()
        for fold in plan.folds:
            verify_fold(data, fold)
            if fold.strategy == "split-1":
                scored.update(fold.scored)
            if fold.strategy == "split-2" and (
                set(fold.held) != set(fold.blind_keys)
                or any(set(data.observations[rid].keys) & set(fold.held)
                       for rid in (*fold.train, *fold.validation))
            ):
                raise ValueError(f"holdout structures crossed fold partitions: {fold.id}")
        if set(scored) != combo_ids or any(count != 1 for count in scored.values()):
            raise ValueError(f"Split-1 score rows differ from the audited combination inventory: {seed}")
        coverage[str(seed)] = {
            "unavailable": plan.unavailable, "study_support": plan.study_support,
            "fold_status": dict(Counter(fold.status for fold in plan.folds)),
            "strategies": dict(Counter(fold.strategy for fold in plan.folds)),
            "pair_eval_core": data.core_keys, "anchor_predict_core": data.anchor_keys,
            "audited_denominators": {name: len(ids) for name, ids in data.denominators.items()},
            "split_1_scored_once": len(scored),
        }
        folds.extend(plan.folds)
    return folds, coverage


def _clusters(data):
    clusters = {}
    for label, option in (("pair_cluster", "by_pair"), ("study_cluster", "by_study")):
        groups, _ = _groups(tuple(data.observations.values()), **{option: True})
        clusters[label] = {rid: group[0] for group in groups for rid in group}
    return clusters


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


def _collect(stage, folds, coverage, outputs):
    with (stage / "fold_training.json").open("wb") as reports, (stage / "oof_predictions.tsv").open("wb") as oof:
        reports.write(b"[")
        oof.write(("\t".join(OOF_COLUMNS) + "\n").encode("utf-8"))
        for index, (fold, (prefix, counts)) in enumerate(zip(folds, outputs, strict=True)):
            if index:
                reports.write(b",")
            with prefix.with_suffix(".json").open("rb") as report, prefix.with_suffix(".tsv").open("rb") as shard:
                shutil.copyfileobj(report, reports)
                shutil.copyfileobj(shard, oof)
            by_strategy = coverage[str(fold.seed)].setdefault("oof", {}).setdefault(fold.strategy, {})
            for mode, items in counts.items():
                by_strategy.setdefault(mode, Counter()).update(items)
            print(f"fold {index + 1}/{len(folds)} seed={fold.seed} {fold.id} {fold.status}", flush=True)
        reports.write(b"]\n")


def _files(directory):
    paths = [directory / name for name in TABLES]
    checkpoints = directory / "checkpoints"
    if checkpoints.is_symlink() or not checkpoints.is_dir():
        raise ValueError("v4 checkpoints directory is absent or unsafe")
    paths.extend(sorted(checkpoints.iterdir()))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("v4 training artifact paths must be regular files")
    return {str(path.relative_to(directory)): sha(path) for path in paths}


def verify_training(directory, *, provenance=None):
    """Read-only stage check that allows downstream metrics and release files beside training outputs."""
    directory = Path(directory)
    path = directory / MANIFEST
    recorded = _load(path)
    if directory.is_symlink() or path.is_symlink() or recorded.get("schema") != "monomer_pair_training_v4":
        raise ValueError("unexpected v4 training manifest")
    if provenance is not None and any(recorded.get(key) != value for key, value in provenance.items()):
        raise ValueError("existing v4 training artifacts have different source provenance")
    if _files(directory) != recorded["files"]:
        raise ValueError("v4 training artifact fingerprint mismatch")
    return recorded


def run_training(root, run_id, *, workers=8):
    """Fit once and atomically install the complete training phase in the chosen run."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    root = Path(root).resolve(strict=True)
    run = v4_audit._run_directory(root, run_id)
    data = v4_audit.load_v4_audit(root, run_id)
    protocol = _protocol()
    provenance = _provenance(root, data, protocol)
    modeling = run / "modeling"
    if modeling.is_symlink():
        raise ValueError("v4 modeling directory must be an actual directory")
    output = modeling / "v4"
    with (run / ".v4-training.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if output.exists() or output.is_symlink():
            existing = verify_training(output, provenance=provenance)
            if _json(_load(output / "protocol.json")) != _json(protocol):
                raise ValueError("existing v4 training environment differs from this invocation")
            return existing
        folds, coverage = _plan(data)
        clusters = _clusters(data)
        logs = run / "logs"
        logs.mkdir(exist_ok=True)
        stage = Path(mkdtemp(prefix="v4-training-stage-", dir=logs))
        (stage / "shards").mkdir()
        (stage / "checkpoints").mkdir()
        _save(stage / "split_scope.json", coverage)
        _save(stage / "protocol.json", protocol)
        launcher = root / "scripts/train_monomer_pair_model_v4.py"
        print(f"Training {len(folds)} scheduled folds with {workers} workers in {stage}", flush=True)
        try:
            os.environ.update(dict.fromkeys(THREAD_ENV, "1"))
            if workers == 1:
                _init_worker(data, stage, clusters)
                _collect(stage, folds, coverage, map(_fit_worker, folds))
            else:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_init_worker, initargs=(data, stage, clusters)) as pool:
                    _collect(stage, folds, coverage, pool.map(_fit_worker, folds))
            _save(stage / "split_scope.json", coverage)
            if provenance != _provenance(root, data, protocol):
                raise ValueError("v4 training source code or baseline changed during fitting")
            audit = run / "audit"
            if sha(audit / v4_audit.MANIFEST) != data.versions["audit_manifest_sha256"]:
                raise ValueError("v4 audit manifest changed during fitting")
            v4_audit.checked_manifest(audit)
            result = {**provenance, "workers": workers, "launcher_sha256": sha(launcher),
                      "planned_folds": len(folds), "ready_folds": sum(fold.status == "ready" for fold in folds),
                      "files": _files(stage)}
            _save(stage / MANIFEST, result)
            shutil.rmtree(stage / "shards")
            modeling.mkdir(exist_ok=True)
            os.replace(stage, output)
        except BaseException as error:
            _save(stage / "failure.json", {"type": type(error).__name__, "reason": str(error)})
            raise
    return result
