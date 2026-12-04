"""Select and verify the v4 release without altering signed run artifacts."""

from contextlib import ExitStack
import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import torch

from . import calibrated_training as training, v4_audit, v4_metrics, v4_ranking, v4_training
from .audit import dump, sha
from .v4_verification import training_state, verify_coverage

RESULTS = Path("results/黄芩生地合入显式通路瓶颈实训")
MODELS = Path("models/monomer-pair-explicit9-v4")
REPORTS = {"B001-T001": 1, "B002-T001": 0, "B002-T002": 0, "B003-T001": 1}
SEED = 17
ENTRY = "scripts/publish_monomer_pair_v4.py"
EXPLORATORY = "exploratory_mechanism_forecast"
USE = f"python3.12 -B {ENTRY} verify"


def _canonical(path, base):
    if not path.is_relative_to(base) or path.resolve() != path:
        raise ValueError(f"unsafe release path: {path}")


def _hash(path, base):
    _canonical(path, base)
    if not path.is_file():
        raise ValueError(f"expected regular release input: {path}")
    return sha(path)


def _ref(path, root):
    return {"path": str(path.relative_to(root)), "sha256": _hash(path, root)}


def _report(root, run, task, path):
    tasks = root / ".agent-workflow/coding/runs" / run.name / "tasks"
    folder = tasks / task / "tester"
    if path.parent != folder or not path.name.startswith("attempt-") or path.suffix != ".md":
        raise ValueError(f"expected independent {task} tester report: {path}")
    reference = _ref(path, root)
    head = path.read_text(encoding="utf-8").split("\n\n", 1)[0]
    fields = dict(line.split(": ", 1) for line in head.splitlines() if ": " in line)
    if ((fields.get("run_id"), fields.get("task_id"), fields.get("verdict")) != (run.name, task, "PASS")
            or path.stem != f"attempt-{fields.get('attempt')}"
            or fields.get("attention_required") == "true"):
        raise ValueError(f"expected independent PASS for {task}: {path}")
    return reference


def _entry(run, incoming, outgoing, digest, version, report, use):
    return {"source_run": f"runs/{run.name}", "source_file": str(incoming.relative_to(run)),
            "source_sha256": digest, "published_file": str(outgoing), "published_sha256": digest,
            "versions": version, "acceptance_report": report, "use": use}


def _inventory(root, run, output, receipts, records, acceptance):
    tasks = root / ".agent-workflow/coding/runs" / run.name / "tasks"
    reports = {task: _report(root, run, task, tasks / task / "tester" / f"attempt-{attempt}.md")
               for task, attempt in REPORTS.items()}
    if acceptance is not None:
        reports["B003-T002"] = _report(root, run, "B003-T002", acceptance)
    audit_dir = run / "audit"
    audit_manifest = audit_dir / v4_audit.MANIFEST
    model_candidates = output / v4_metrics.CANDIDATE
    rank_manifest = output / v4_ranking.MANIFEST
    audit = v4_audit.checked_manifest(audit_dir)
    metrics = v4_training._load(model_candidates)
    ranking = v4_training._load(rank_manifest)
    ranking_scope = v4_training._load(output / "ranking_scope.json")
    eligibility = v4_training._load(output / "eligibility.json")
    status = ranking_scope["status"]
    rank_eligible = eligibility["by_model"]["M-Main"]["rank_eligible"]
    if status != ranking["forecast_status"] or rank_eligible is not False or status != EXPLORATORY:
        raise ValueError("release forecast label disagrees with the expected exploratory gate")
    if any(row["forecast_status"] != status for row in v4_metrics._rows(output / "huangqin_shengdi_forecast.tsv")):
        raise ValueError("forecast row status differs from the eligibility record")

    model_digests = {item["source_file"]: item["sha256"] for item in metrics["entries"]}
    ranking_digests = ranking["files"]
    ranking_inputs = ranking["input_fingerprints"]
    for item in [*ranking_inputs, *ranking["code_fingerprints"]]:
        path = Path(item["path"])
        if path.resolve() != path or sha(path) != item["sha256"]:
            raise ValueError(f"ranking source fingerprint mismatch: {path}")
    if not any(item["path"] == str(model_candidates) for item in ranking_inputs):
        raise ValueError("ranking inputs omit the modeling candidate receipt")

    version_files = {
        "audit": _ref(audit_manifest, root), "training": _ref(output / v4_training.MANIFEST, root),
        "metrics": _ref(model_candidates, root), "ranking": _ref(rank_manifest, root),
        "publisher": _ref(root / ENTRY, root),
        "publisher_module": _ref(Path(__file__), root),
        "verification_module": _ref(root / "src/monomer_pair_synergy/v4_verification.py", root),
    }
    version_groups = {
        "audit": {"receipt": version_files["audit"], "code_field": "code", "input_field": "inputs"},
        "training": {"receipt": version_files["training"], "code_field": "code",
                     "input_fields": ["audit", "baseline_modeling"]},
        "evaluation": {"receipt": version_files["metrics"], "code_field": "entries[].code_fingerprints",
                       "input_field": "entries[].input_fingerprints"},
        "forecast": {"receipt": version_files["ranking"], "code_field": "code_fingerprints",
                     "input_field": "input_fingerprints"},
    }
    files = {RESULTS: {}, MODELS: {}}
    entries = []

    def select(tree, source, name, digest, version, task, use):
        if _hash(source, run) != digest:
            raise ValueError(f"selection fingerprint mismatch: {source}")
        files[tree][name] = source
        entry = _entry(run, source, tree / name, digest, version, reports[task], use)
        entries.append(entry)
        return entry

    for name in v4_audit.PUBLICATION:
        select(RESULTS, audit_dir / name, name, audit["outputs"][name], "audit", "B001-T001", "Read as UTF-8.")
    for name in v4_metrics.RESULTS:
        source = output / name
        select(RESULTS, source, name, model_digests[str(source)], "evaluation", "B002-T002", "Read as UTF-8.")
    for name in v4_ranking.RESULTS:
        select(RESULTS, output / name, name, ranking_digests[name], "forecast", "B003-T001", "Read as UTF-8.")

    checkpoints, unavailable = [], []
    for record in records:
        fold = record["fold"]
        if fold["seed"] != SEED or fold["strategy"] != "split-1":
            continue
        if fold["status"] != "ready":
            unavailable.append({"fold": fold["id"], "held": fold["held"], "reasons": fold["reasons"]})
            continue
        model = record["models"]["M-Main"]
        name = f"checkpoints/{SEED}-{fold['id']}-M-Main.pt"
        source = output / name
        if model["checkpoint"] != name or model_digests[str(source)] != receipts["files"][name]:
            raise ValueError(f"checkpoint selection differs from training and evaluation receipts: {source}")
        entry = select(MODELS, source, name, receipts["files"][name], "training", "B002-T002", USE)
        entry.update(fold=fold["id"], held=fold["held"], seed=SEED, parameter_count=model["parameter_count"])
        checkpoints.append(entry)
    candidate_archive = {Path(name).name for name in model_digests if name.endswith(".pt")}
    if (len(entries) - len(checkpoints) != 10 or len(checkpoints) != 24 or len(unavailable) != 2
            or candidate_archive != {Path(e["published_file"]).name for e in checkpoints}):
        raise ValueError("release selection differs from 10 results, 24 archives and two unavailable folds")

    missing = "\n".join(f"- {row['fold']} ({', '.join(row['reasons'])})" for row in unavailable)
    readme = f"""# 显式九通路瓶颈 v4 折权重

运行 `{run.name}` 的 seed 17、Split-1、M-Main 共 24 个已拟合折权重。该目录归档交叉验证权重，适用于留出预测和交互因子复算。M-Main 严格排序门禁为 false，配伍预测标记为 `{status}`。

计划中未生成检查点的折

{missing}

在工作树根目录运行 `{USE} --run runs/{run.name}`。入口从本归档目录逐一真实加载并复算折内留出前向，依赖签名审计及训练记录。其余种子、消融及训练证据见来源运行。
""".encode("utf-8")
    files[MODELS]["README.md"] = readme
    common = {"source_run": f"runs/{run.name}", "versions": version_groups,
              "version_receipts": version_files, "acceptance_reports": reports,
              "state": "published" if acceptance else "rehearsal",
              "strict_rank_eligible": rank_eligible, "forecast_status": status,
              "retention": "Keep the complete signed source run, frozen inputs, unselected candidates and failure evidence."}
    model_manifest = common | {
        "schema": "monomer_pair_model_release_v4", "model": "M-Main", "seed": SEED,
        "strategy": "split-1", "archive_kind": "out_of_fold_checkpoints",
        "full_data_deployment_model": False, "unavailable_folds": unavailable,
        "result_manifest": str(RESULTS / "release_manifest.json"), "checkpoints": checkpoints,
        "readme": {"published_file": str(MODELS / "README.md"), "published_sha256": _digest(readme), "use": USE},
    }
    model_bytes = _encode(model_manifest)
    files[MODELS]["model_manifest.json"] = model_bytes
    files[RESULTS]["release_manifest.json"] = _encode(common | {
        "schema": "monomer_pair_result_release_v4", "results": [e for e in entries if e not in checkpoints],
        "model_manifest": {"published_file": str(MODELS / "model_manifest.json"), "published_sha256": _digest(model_bytes),
                           "use": USE},
    })
    return files, checkpoints, common


def _digest(blob):
    return hashlib.sha256(blob).hexdigest()


def _encode(value):
    return (dump(value) + "\n").encode("utf-8")


def _expected(files, run):
    return {name: _hash(blob, run) if isinstance(blob, Path) else _digest(blob)
            for name, blob in files.items()}


def _check_tree(tree, expected):
    _canonical(tree, tree.parent)
    if not tree.is_dir():
        raise ValueError(f"release directory missing: {tree}")
    expected_dirs = {str(parent) for name in expected for parent in Path(name).parents if parent != Path(".")}
    actual = {}
    dirs = set()
    for path in tree.rglob("*"):
        _canonical(path, tree)
        name = str(path.relative_to(tree))
        if path.is_dir():
            dirs.add(name)
        elif name in expected:
            actual[name] = _hash(path, tree)
        else:
            raise ValueError(f"unexpected release file: {path}")
    if expected_dirs != dirs or expected != actual:
        missing = sorted(expected.keys() - actual.keys())
        changed = sorted(name for name in expected.keys() & actual.keys() if expected[name] != actual[name])
        raise ValueError(f"release inventory or digest differs: {tree}; missing={missing}, changed={changed}")


def _rename_exclusive(source, target):
    """Install a whole tree without replacing any existing target on Darwin or Linux."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        call = libc.renamex_np
        call.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        args = (os.fsencode(source), os.fsencode(target), 4)
    elif sys.platform == "linux":
        call = libc.renameat2
        call.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        args = (-100, os.fsencode(source), -100, os.fsencode(target), 1)
    else:
        raise ValueError("exclusive directory installation requires macOS or Linux")
    call.restype = ctypes.c_int
    if call(*args):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), target)


def _stage(tree, files):
    for name, content in files.items():
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Path):
            shutil.copyfile(content, path)
        else:
            path.write_bytes(content)


@torch.no_grad()
def _forward(data, output, folds, records, model_tree, checkpoints):
    mode = "bio_assisted"
    config = training.TrainingConfig()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    oof = {(r["fold"], r["observation"]): r["models"]["M-Main"]
           for r in v4_metrics.read_oof(output / "oof_predictions.tsv")
           if r["seed"] == SEED and r["strategy"] == "split-1" and r["mode"] == mode}
    fold_records = {f.id: (f, r["models"]["M-Main"])
                    for f, r in zip(folds, records, strict=True) if f.seed == SEED and f.strategy == "split-1"}
    checks = []
    for entry in checkpoints:
        fold, record = fold_records[entry["fold"]]
        checkpoint = model_tree / Path(entry["published_file"]).relative_to(MODELS)
        features = training._feature_sets(data, fold)["shared"]
        model = training.load_checkpoint(checkpoint, features, "M-Main", config, synthetic=False)
        sample = record["replay"][mode]
        rid = sample["observation"]
        raw = training._minimum_prediction(model, model, features, mode, rid)
        for name, value in sample["minimum_prediction"].items():
            torch.testing.assert_close(torch.tensor(raw[name]), torch.tensor(value), atol=training.REPLAY_ATOL, rtol=0)
        eligible = [r for r in fold.scored if r not in fold.axis_unavailable]
        predictions, _ = training.predict(model, features, eligible, mode, config)
        prediction, residual = predictions[rid]
        expected = oof[fold.id, rid]
        if expected["residual_basis"] != "model_interaction_and_readout_difference":
            raise ValueError(f"unexpected M-Main OOF residual basis: {checkpoint}")
        errors = [abs(actual - expected[key]) for actual, key in
                  ((prediction, "prediction"), (residual, "residual"))]
        if not all(math.isfinite(error) and error <= training.REPLAY_ATOL for error in errors):
            raise ValueError(f"published checkpoint forward differs from OOF: {checkpoint}")
        checks.append({"checkpoint": str(checkpoint), "fold": fold.id, "observation": rid,
                       "prediction": prediction, "expected_oof_prediction": expected["prediction"],
                       "residual": residual, "maximum_oof_error": max(errors), "atol": training.REPLAY_ATOL})
    return checks


def release(root, run, destination, *, publish=False, acceptance=None):
    _canonical(destination, destination)
    formal = destination == root
    if formal and not publish and acceptance is None:
        manifest = destination / RESULTS / "release_manifest.json"
        _hash(manifest, destination)
        recorded = v4_training._load(manifest)["acceptance_reports"]["B003-T002"]
        acceptance = root / recorded["path"]
    if formal != (acceptance is not None):
        raise ValueError("formal publication and verification require --acceptance with an independent PASS report")
    for relative in (RESULTS, MODELS):
        _canonical(destination / relative, destination)
    data, output, receipts, folds, records, saved = training_state(root, run)
    coverage = verify_coverage(data, run, output, folds, saved)
    files, checkpoints, common = _inventory(root, run, output, receipts, records, acceptance)
    expected = {tree: _expected(items, run) for tree, items in files.items()}

    with ExitStack() as stack:
        trees, pending = {}, {}
        for relative, items in files.items():
            tree = destination / relative
            if publish and not tree.exists():
                tree.parent.mkdir(parents=True, exist_ok=True)
                _canonical(tree.parent, destination)
                temporary = stack.enter_context(TemporaryDirectory(prefix=".v4-publish-", dir=tree.parent))
                stage = Path(temporary).resolve() / tree.name
                _stage(stage, items)
                pending[relative] = (stage, tree)
                trees[relative] = stage
            else:
                trees[relative] = tree
            _check_tree(trees[relative], expected[relative])
        checks = _forward(data, output, folds, records, trees[MODELS], checkpoints)
        for relative, (stage, tree) in pending.items():
            try:
                _rename_exclusive(stage, tree)
            except FileExistsError:
                _check_tree(tree, expected[relative])
        for relative in files:
            _check_tree(destination / relative, expected[relative])
        for item in checks:
            checkpoint = Path(item["checkpoint"]).name
            item["checkpoint"] = str(destination / MODELS / "checkpoints" / checkpoint)

    return {"run_id": run.name, "state": common["state"], "action": "publish" if publish else "verify",
            "coverage": coverage, "strict_rank_eligible": common["strict_rank_eligible"],
            "forecast_status": common["forecast_status"], "checkpoint_forwards": checks,
            "output_sha256": {str(tree / name): digest for tree, items in expected.items()
                              for name, digest in items.items()}}
