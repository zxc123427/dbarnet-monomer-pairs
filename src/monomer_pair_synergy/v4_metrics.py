"""Compare the frozen v3 benchmark with v4 using only receipted OOF predictions."""

from collections import Counter, defaultdict
import csv
from fcntl import LOCK_EX, flock
import json
from math import isclose, isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import v4_audit, v4_training
from .audit import sha
from .benchmark_metrics import PROTOCOL, spearman
from .calibrated_metrics import qualification, summarize_oof
from .dataset import _json
from .training import MODES


KEY = ("strategy", "seed", "mode", "scope", "endpoint", "model")
GROUP = KEY[:3]
ROW_ID = ("fold", "observation")
SHARED = (*GROUP, *ROW_ID, "endpoint", "axis", "pair", "tier", "pair_cluster", "study_cluster",
          "truth", "true_residual", "b1_scoring_reference", "b1_forward_unavailable")
MODEL = ("prediction", "reason", "residual", "residual_basis")
FLOAT = {"truth", "true_residual", "b1_scoring_reference", "prediction", "residual"}
V3_FILES = ("benchmark_comparison.tsv", "eligibility.json", "oof_predictions.tsv", "protocol.json",
            "split_scope.json")
RESULTS = ("benchmark_comparison.tsv", "eligibility.json", "oof_predictions.tsv", "protocol.json")
CANDIDATE = "candidate_publication.json"
COLUMNS = (*KEY, "v3_unavailable", "v4_unavailable", "v3", "v4", "v4_minus_v3")
SCOPES = ("all", "common", "common_predictive")
MODELS = v4_training.training.MODELS
SEMANTICS = {
    "benchmark_key": KEY,
    "comparison": "Same original endpoint label, strategy, mode, seed, model and statistic definition. "
                  "Version-native estimates can use different observations and folds. "
                  "v4_minus_v3 is descriptive and has no paired cross-version CI.",
    "pairs": "Each [fold, observation] joins to that version's OOF under the benchmark strategy, "
             "seed and mode. Residual lists preserve OOF order. See the OOF condition, original_key, "
             "reference_links and residual_basis for condition and reference provenance.",
    "all": "Available predictions within the row group. All scored rows remain in n_all.",
    "common": "Rows with predictions from all nine models.",
    "common_predictive": "Rows with predictions from all eight non-B1 models. B1 uses common instead.",
    "variance_ratio": "Population prediction standard deviation divided by population truth standard deviation "
                      "on the corresponding error denominator.",
    "cluster_bootstrap": "Whole resource-connected clusters, with equal weight per resampled observation. "
                         "Split-1/2 use pair_cluster and Split-3 uses study_cluster.",
    "residual_eligibility": "Tier A/B with measured compatible scoring reference and true_residual. "
                            "Tier B can include the admitted bracketed dose interpolation. "
                            "Measured scoring references are read for evaluation even when blinded B1 forward is absent.",
    "residual_running": "Use OOF residual with its original residual_basis, including the B4a fallback.",
    "residual_unified": "prediction minus b1_scoring_reference on eligible rows with a prediction.",
    "residual_strong": "Eligible rows with abs(true_residual) >= protocol.residual_threshold.",
    "residual_common": "Both residual Spearman statistics recomputed on the intersection of their valid OOF rows.",
    "missing": "An absent version row is JSON null (empty TSV cell) with an explicit reason. "
               "Metric nulls on present records carry within-record reasons.",
}


def _key(row, columns=KEY):
    return tuple(row[column] for column in columns)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, data):
    path.write_text(_json(data) + "\n", encoding="utf-8")


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def _number(value):
    if value == "":
        return None
    value = float(value)
    if not isfinite(value):
        raise ValueError("nonfinite OOF number")
    return value


def read_oof(path, protocol=PROTOCOL):
    """Restore the nine-model matrix and validate the offline scoring masks."""
    matrix = {}
    for raw in _rows(Path(path)):
        shared = {k: _number(raw[k]) if k in FLOAT else raw[k] or None for k in SHARED}
        shared["seed"] = int(shared["seed"])
        shared["pair"] = tuple(json.loads(shared["pair"]))
        rid = _key(shared, (*GROUP, *ROW_ID))
        entry = matrix.setdefault(rid, shared | {"models": {}})
        model = raw["model"]
        if any(entry[k] != shared[k] for k in SHARED) or model in entry["models"]:
            raise ValueError(f"inconsistent or repeated OOF row: {rid} {model}")
        entry["models"][model] = {k: _number(raw[k]) if k in FLOAT else raw[k] or None for k in MODEL}

    for row in matrix.values():
        mode, strategy = row["mode"], row["strategy"]
        if (set(row["models"]) != set(MODELS) or row["seed"] not in protocol["seeds"]
                or mode not in MODES.get(strategy, ()) or not row["endpoint"] or row["truth"] is None
                or not row["pair_cluster"] or not row["study_cluster"] or not all(_key(row, ROW_ID))):
            raise ValueError(f"invalid OOF record: {_key(row, ROW_ID)}")
        truth = row["true_residual"]
        reference = row["b1_scoring_reference"]
        forward = row["models"]["B1"]["prediction"]
        expected_scoring = row["tier"] in {"A", "B"}
        if (row["tier"] not in {"A", "B", "C"} or (truth is not None) != expected_scoring
                or (reference is not None) != expected_scoring
                or (expected_scoring and not isclose(row["truth"] - reference, truth,
                                                     rel_tol=0, abs_tol=protocol["decision_tolerance"]))
                or (forward is not None and (mode != "bio_assisted" or not expected_scoring))):
            raise ValueError(f"invalid OOF scoring mask: {_key(row, ROW_ID)}")
        for result in row["models"].values():
            if (result["residual"] is None) != (result["residual_basis"] is None):
                raise ValueError(f"invalid OOF residual basis: {_key(row, ROW_ID)}")
    if not matrix:
        raise ValueError(f"empty OOF matrix: {path}")
    return list(matrix.values())


def _correlation(pairs):
    rho, reason = spearman([row["true_residual"] for row, _ in pairs], [value for _, value in pairs])
    return {
        "spearman": rho,
        "unavailable": reason if pairs else "no_paired_rows",
        "n": len(pairs),
        "paired_rows": [_key(row, ROW_ID) for row, _ in pairs],
    }


def residual_statistics(rows, model, threshold):
    """Report exact A/B and strong subsets for each denominator and their intersection."""
    exact = [r for r in rows if r["tier"] in {"A", "B"} and r["b1_scoring_reference"] is not None
             and r["true_residual"] is not None]
    result = {}
    for scope, eligible in (("all_exact_ab", exact),
                            ("strong_exact_ab", [r for r in exact if abs(r["true_residual"]) >= threshold])):
        running, unified, common_running, common_unified = [], [], [], []
        basis, running_missing, unified_missing = Counter(), Counter(), Counter()
        for row in eligible:
            output = row["models"][model]
            residual, prediction = output["residual"], output["prediction"]
            if residual is not None:
                running.append((row, residual))
                basis[output["residual_basis"]] += 1
            else:
                running_missing[output["reason"] or "running_residual_unavailable"] += 1
            if prediction is not None:
                difference = prediction - row["b1_scoring_reference"]
                unified.append((row, difference))
                if residual is not None:
                    common_running.append((row, residual))
                    common_unified.append((row, difference))
            else:
                unified_missing[output["reason"] or "prediction_unavailable"] += 1
        result[scope] = {
            "n_eligible": len(eligible),
            "running": _correlation(running) | {"basis_counts": dict(basis), "missing": dict(running_missing)},
            "unified": _correlation(unified) | {"missing": dict(unified_missing)},
            "same_paired_rows": len(running) == len(unified) == len(common_running),
            "common": {"running": _correlation(common_running), "unified": _correlation(common_unified)},
        }
    return result


def _variance(rows, name, protocol):
    scored = [(r["truth"], r["models"][name]["prediction"]) for r in rows]
    if len(scored) < 2:
        return {"var_ratio": None, "var_ratio_unavailable": "fewer_than_two_predictions"}
    truth, prediction = np.asarray(scored).T
    truth_sd, prediction_sd = float(np.std(truth)), float(np.std(prediction))
    ratio = prediction_sd / truth_sd if len(set(truth)) > 1 and truth_sd > 0 else None
    return {"var_ratio": ratio, "var_ratio_unavailable": "constant_truth" if ratio is None else None,
            "truth_sd": truth_sd, "prediction_sd": prediction_sd,
            "collapse": ratio < protocol["variance_ratio_threshold"] if ratio is not None else None}


def _extended(rows, summaries, protocol, *, historical=None):
    groups = defaultdict(list)
    for row in rows:
        group = _key(row, GROUP)
        groups[(*group, "all", "")].append(row)
        groups[(*group, "endpoint", row["endpoint"])].append(row)
    result = {}
    for group, selected in groups.items():
        common = [r for r in selected if all(r["models"][m]["prediction"] is not None for m in MODELS)]
        predictive = [r for r in selected if all(r["models"][m]["prediction"] is not None
                                                 for m in MODELS if m != "B1")]
        for name in MODELS:
            key = (*group, name)
            report = (historical if historical is not None else summaries)[key]
            present = [r for r in selected if r["models"][name]["prediction"] is not None]
            partitions = (present, common, common if name == "B1" else predictive)
            residuals = residual_statistics(selected, name, protocol["residual_threshold"])
            strong = residuals["strong_exact_ab"]["running"]
            if strong["n"] != report["signal"]["strong_with_predictions"] or not _equivalent(
                strong["spearman"], report["signal"]["spearman"], protocol["decision_tolerance"]
            ):
                raise ValueError(f"running strong residual differs from benchmark definition: {key}")
            result[key] = report | {"residuals": residuals}
            for scope, subset in zip(SCOPES, partitions, strict=True):
                result[key][scope] = report[scope] | _variance(subset, name, protocol)
    return result


def _equivalent(actual, recorded, tolerance):
    if isinstance(recorded, dict):
        return isinstance(actual, dict) and actual.keys() == recorded.keys() and all(
            _equivalent(actual[k], recorded[k], tolerance) for k in recorded)
    if isinstance(recorded, list):
        return isinstance(actual, list) and len(actual) == len(recorded) and all(
            _equivalent(a, b, tolerance) for a, b in zip(actual, recorded))
    if type(recorded) is float:
        return type(actual) is float and isclose(actual, recorded, rel_tol=0, abs_tol=tolerance)
    return type(actual) is type(recorded) and actual == recorded


def _frozen_table(path, recomputed, protocol):
    recorded = {}
    for row in _rows(path):
        raw = {k: (value if k in {*KEY, "cluster_by"} and k != "seed" else json.loads(value))
               for k, value in row.items()}
        key = _key(raw)
        if key in recorded or not _equivalent(recomputed.get(key), raw, protocol["decision_tolerance"]):
            raise ValueError(f"frozen v3 metric mismatch: {key}")
        recorded[key] = raw
    if recorded.keys() != recomputed.keys():
        raise ValueError("frozen v3 metric key coverage mismatch")
    return recorded


def _difference(v3, v4):
    fields = (*SCOPES, "residuals")
    values = {scope: {} for scope in fields}
    for scope in SCOPES:
        for metric in ("mae", "rmse", "var_ratio"):
            before, after = v3[scope][metric], v4[scope][metric]
            if before is not None and after is not None:
                values[scope][metric] = after - before
    for scope in ("all_exact_ab", "strong_exact_ab"):
        for definition in ("running", "unified"):
            before, after = (v["residuals"][scope][definition]["spearman"] for v in (v3, v4))
            if before is not None and after is not None:
                values["residuals"][f"{scope}.{definition}.spearman"] = after - before
    return values


def _expected_keys(coverage, seeds):
    keys = set()
    for seed in seeds:
        endpoints = coverage[str(seed)]["study_support"]
        for strategy, modes in MODES.items():
            for mode in modes:
                for model in MODELS:
                    keys.add((strategy, seed, mode, "all", "", model))
                    if strategy in coverage[str(seed)]["unavailable"]:
                        keys.update((strategy, seed, mode, "endpoint", ep, model) for ep in endpoints)
    return keys


def _reason(key, coverage):
    strategy, seed, _, scope, _, _ = key
    return coverage[str(seed)]["unavailable"].get(strategy) or (
        "no_oof_for_original_endpoint" if scope == "endpoint" else "no_oof_for_strategy_mode")


def _compare(v3, v4, coverage3, coverage4, protocol):
    expected = _expected_keys(coverage3, protocol["seeds"]) | _expected_keys(coverage4, protocol["seeds"])
    for key in sorted(v3.keys() | v4.keys() | expected):
        before, after = v3.get(key), v4.get(key)
        yield dict(zip(KEY, key, strict=True)) | {
            "v3_unavailable": None if before else _reason(key, coverage3),
            "v4_unavailable": None if after else _reason(key, coverage4),
            "v3": before, "v4": after,
            "v4_minus_v3": _difference(before, after) if before and after else None,
        }


def _verified_inputs(root, run, output):
    baseline = root / "runs" / v4_audit.BASELINE / "modeling" / "v3"
    training_manifest = output / v4_training.MANIFEST
    receipts = v4_training.verify_training(output)
    if receipts["run_id"] != run.name:
        raise ValueError("v4 training manifest belongs to a different run")
    audit = run / "audit" / v4_audit.MANIFEST
    if sha(audit) != receipts["audit"]["audit_manifest_sha256"]:
        raise ValueError("v4 training audit manifest fingerprint mismatch")
    v3_manifest = baseline / "artifact_manifest.json"
    if sha(v3_manifest) != receipts["baseline_modeling"][str(v3_manifest.relative_to(root))]:
        raise ValueError("frozen v3 artifact manifest fingerprint mismatch")
    historical = _load(v3_manifest)
    for name in V3_FILES:
        path = baseline / name
        if path.is_symlink() or sha(path) != historical[name]:
            raise ValueError(f"frozen v3 artifact fingerprint mismatch: {name}")
    for name, digest in receipts["code"].items():
        if sha(root / name) != digest:
            raise ValueError(f"training source fingerprint mismatch: {name}")

    inputs = {
        v3_manifest: sha(v3_manifest), training_manifest: sha(training_manifest),
        audit: receipts["audit"]["audit_manifest_sha256"],
        **{baseline / name: historical[name] for name in V3_FILES},
        **{output / name: receipts["files"][name] for name in v4_training.TABLES},
    }
    return baseline, receipts, inputs


def _assert_unchanged(paths):
    for path, digest in paths.items():
        if sha(path) != digest:
            raise ValueError(f"evaluation input changed while in use: {path}")


def _fingerprints(paths):
    return [{"path": str(path), "sha256": digest} for path, digest in sorted(paths.items())]


def _candidate(root, run, stage, output, receipts, inputs, evaluation_code, coverage, rows):
    workflows = root / ".agent-workflow/coding/runs" / run.name / "tasks"
    testing = workflows / "B002-T002" / "tester"
    model_dir = root / "models/monomer-pair-explicit9-v4"
    result_dir = root / "results/黄芩生地合入显式通路瓶颈实训"
    seed = PROTOCOL["seeds"][0]
    checkpoint_names = sorted(name for name in receipts["files"]
                              if name.startswith(f"checkpoints/{seed}-split-1-") and name.endswith("-M-Main.pt"))
    all_archivable_folds = {r["fold"] for r in rows if r["strategy"] == "split-1" and r["seed"] == seed}
    archive_folds = {Path(name).stem.removeprefix(f"{seed}-").removesuffix("-M-Main")
                     for name in checkpoint_names}
    planned = coverage[str(seed)]["strategies"]["split-1"]
    if not archive_folds or not archive_folds <= all_archivable_folds or len(all_archivable_folds) != planned:
        raise ValueError("canonical Split-1 M-Main checkpoint scope differs from training coverage")
    code = {root / name: digest for name, digest in receipts["code"].items()}
    code.update(evaluation_code)
    base = {
        "source_run": run.name,
        "source_manifests": _fingerprints({path: digest for path, digest in inputs.items()
                                           if path.name.endswith("manifest.json")
                                           or path.name == v4_audit.MANIFEST}),
        "input_fingerprints": _fingerprints(inputs),
        "code_fingerprints": _fingerprints(code),
        "acceptance_report": None,
        "acceptance_report_directory": str(testing),
        "upstream_acceptance_report": str(workflows / "B002-T001/tester/attempt-0.md"),
        "publication_state": "candidate_ready_for_selection",
    }
    entries = []
    for name in RESULTS:
        staged = stage / name
        source = output / name
        entries.append(base | {
            "source_file": str(source), "sha256": sha(staged if staged.exists() else source),
            "proposed_result": str(result_dir / name),
            "use": ("python3.12 -B scripts/train_monomer_pair_model_v4.py verify-metrics "
                    f"--run runs/{run.name}; read the published TSV as tab-separated UTF-8 and JSON as UTF-8"),
        })
    for name in checkpoint_names:
        entries.append(base | {
            "source_file": str(output / name), "sha256": receipts["files"][name],
            "proposed_model": str(model_dir / name),
            "use": ("v4_audit.load_v4_audit(root, run_id), splits.make_splits(data, seed=17), "
                    "calibrated_training._feature_sets(...) and calibrated_training.load_checkpoint(...) "
                    "with the matching fold, TrainingConfig() and M-Main"),
        })
    return {
        "schema": "monomer_pair_modeling_candidates_v4",
        "source_run": run.name, "acceptance_report": None, "acceptance_report_directory": str(testing),
        "publication_state": "candidate_ready_for_selection", "entries": entries,
        "scope": {
            "planned_cv_folds": receipts["planned_folds"], "ready_cv_folds": receipts["ready_folds"],
            "unavailable_cv_folds": receipts["planned_folds"] - receipts["ready_folds"],
            "fitted_cv_checkpoints": sum(name.startswith("checkpoints/") for name in receipts["files"]),
            "unavailable_folds": {s: item["fold_status"].get("unavailable", 0)
                                  for s, item in coverage.items()},
            "unavailable_strategies": {s: item["unavailable"] for s, item in coverage.items()},
            "archive": {"strategy": "split-1", "seed": seed, "model": "M-Main", "checkpoints": len(checkpoint_names),
                        "planned_folds": planned,
                        "unavailable_fold_ids": sorted(all_archivable_folds - archive_folds),
                        "kind": "out_of_fold_checkpoints"},
            "full_data_deployment_model": False,
        },
        "retention": "Keep complete CV fits, fold scope and training logs, OOF, manifests and evaluations "
                     "in the source run. Retain unsuccessful and unpublished evidence pending separate authorization.",
    }


def evaluate_saved(root, run_id, *, verify_only=False):
    """Recompute from signed OOFs without fitting or loading checkpoint tensors."""
    root = Path(root).resolve(strict=True)
    run = v4_audit._run_directory(root, run_id)
    output = run / "modeling/v4"
    if output.resolve(strict=True) != output:
        raise ValueError("v4 modeling path escapes its run")
    if verify_only:
        return _evaluate(root, run, output, verify_only=True)
    with (run / ".v4-metrics.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        return _evaluate(root, run, output, verify_only=False)


def _evaluate(root, run, output, *, verify_only):
    baseline, receipts, inputs = _verified_inputs(root, run, output)
    evaluator = Path(__file__).resolve()
    code = {evaluator: sha(evaluator)}
    frozen, active = (_load(d / "protocol.json") for d in (baseline, output))
    for field in ("protocol", "config", "models", "synthetic"):
        if frozen[field] != active[field]:
            raise ValueError(f"incompatible v3/v4 evaluation field: {field}")
    protocol = active["protocol"]
    if _json(protocol) != _json(PROTOCOL) or active["synthetic"]:
        raise ValueError("metrics require the frozen production protocol")
    previous, current = (read_oof(d / "oof_predictions.tsv", protocol) for d in (baseline, output))
    metrics3, metrics4 = ({_key(row): row for row in summarize_oof(rows, protocol)}
                          for rows in (previous, current))
    historical = _frozen_table(baseline / "benchmark_comparison.tsv", metrics3, protocol)
    gates3 = qualification(metrics3.values(), protocol)
    if gates3 != _load(baseline / "eligibility.json"):
        raise ValueError("v3 gate replay differs from frozen eligibility")
    coverage3, coverage4 = (_load(d / "split_scope.json") for d in (baseline, output))
    extended3 = _extended(previous, metrics3, protocol, historical=historical)
    extended4 = _extended(current, metrics4, protocol)
    gates4 = qualification(metrics4.values(), protocol)
    eligibility = gates4 | {
        "schema": "monomer_pair_benchmark_eligibility_v4",
        "gate_protocol": {k: protocol[k] for k in ("seeds", "rank_mode", "minimum_independent_clusters",
                                                  "variance_ratio_threshold")},
        "gate_definition": "Split-1 rank mode, every seed, complete paired coverage against B0 and B2, "
                           "minimum independent clusters and paired delta MAE CI upper bound strictly below zero.",
        "benchmark_protocol_addendum": SEMANTICS,
        "frozen_v3_eligibility": gates3,
        "version_checks": {"v3_frozen_metrics_recomputed": len(historical), "v3_frozen_eligibility_recomputed": True,
                           "v4_metrics_recomputed": len(metrics4)},
        "archive_status": "candidate_pending_independent_loading_and_publication",
    }
    with TemporaryDirectory(prefix="v4-metrics-", dir=run / "logs") as scratch:
        stage = Path(scratch)
        table = "benchmark_comparison.tsv"
        with (stage / table).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for row in _compare(extended3, extended4, coverage3, coverage4, protocol):
                writer.writerow({k: _json(v) if isinstance(v, dict) else v for k, v in row.items()})
        _write_json(stage / "eligibility.json", eligibility)
        candidate = _candidate(root, run, stage, output, receipts, inputs, code, coverage4, current)
        _write_json(stage / CANDIDATE, candidate)
        _assert_unchanged(inputs | code)
        names = (table, "eligibility.json", CANDIDATE)
        targets = {output / name: sha(stage / name) for name in names}
        for path, digest in targets.items():
            if path.is_symlink() or ((path.exists() or verify_only) and (
                not path.is_file() or sha(path) != digest
            )):
                raise ValueError(f"saved metrics differ from exact OOF replay: {path.name}")
        if not verify_only:
            for path in targets:
                if not path.exists():
                    os.replace(stage / path.name, path)
    return {
        "run_id": run.name, "v3_native_metric_keys": len(historical), "v4_native_metric_keys": len(metrics4),
        "rank_eligible": gates4["rank_eligible"], "m_main_rank_eligible": gates4["by_model"]["M-Main"]["rank_eligible"],
        "candidate_entries": len(candidate["entries"]), "files": _fingerprints(targets),
    }
