"""v6 validation, longitudinal benchmarking and selective release."""

import csv
import hashlib
import re
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from . import v4_training as io
from . import v5_benchmark as bench
from .audit import sha, write_table
from .benchmark_metrics import PROTOCOL
from .calibrated_metrics import _interval
from .public_audit import save
from .training import MODES
from .v4_metrics import MODELS, qualification, read_oof, summarize_oof
from .v5_1_ablation import paired_intervals
from .v5_verification import replay_models
from .v6_audit import PREV, PROC, RECIPE, ROOT, RUN, load_data, source_rows
from .v6_forecast import HEAD, HIGH, PAIR, STABLE, registry
from .v6_training import check_partition

RESULTS = ROOT / "results/骨碎补丹参当归合入与v6统一对比实训"
MODELS_DIR = ROOT / "models/monomer-pair-explicit9-v6"
AUDIT = ("audit_summary_v6.tsv", "layer_summary_v6.tsv", "gate_decision_v6.json")
TABLES = (
    "benchmark_comparison_v6.tsv",
    "oof_predictions.tsv",
    "eligibility.json",
    PAIR,
    HEAD,
    HIGH,
    STABLE,
    "protocol.json",
)


def read_table(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ensemble(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["observation"]].append(r)
    output = []
    for rid, rs in groups.items():
        if {r["seed"] for r in rs} != {17, 43, 91} or len(rs) != 3:
            raise ValueError("seed panel " + rid)
        item = rs[0].copy()
        item["models"] = {}
        for name in MODELS:
            item["models"][name] = {}
            for key in ("prediction", "residual"):
                x = [r["models"][name][key] for r in rs]
                item["models"][name][key] = mean(x) if None not in x else None
        output.append(item)
    return output


def summarize(items, model):
    metrics = bench.summarize(items, model)
    strong = [
        r
        for r in items
        if r["true_residual"] is not None
        and abs(r["true_residual"]) >= 0.30
        and r["models"][model]["prediction"] is not None
    ]
    for label in ("running", "unified"):
        pairs = []
        for r in strong:
            estimate = (
                r["models"][model]["residual"]
                if label == "running"
                else r["models"][model]["prediction"] - r["b1_scoring_reference"]
            )
            if estimate is not None:
                pairs.append((r["true_residual"], estimate))
        metrics["strong_n_" + label] = len(pairs)
        metrics["strong_direction_accuracy_" + label] = (
            mean(v * p > 0 for v, p in pairs) if pairs else None
        )
        metrics["strong_residual_spearman_" + label] = (
            bench.rho(*zip(*pairs)) if pairs else None
        )
    return metrics


def metrics():
    from .v4_audit import BASELINE
    from .v5_audit import V4

    rows = []
    paths = {
        "v3": ROOT / "runs" / BASELINE / "modeling/v3",
        "v4": ROOT / "runs" / V4 / "modeling/v4",
        "v4.1": PREV / "v4_1_reweighted",
        "v5": PREV / "v5_full",
        "v6": RUN,
    }
    common = {}
    guards = {}
    for version, path in paths.items():
        panel = read_oof(path / "oof_predictions.tsv")
        if version == "v3":
            old = {
                r["observation"]
                for r in panel
                if r["strategy"] == "split-1"
                and r["seed"] == 17
                and r["mode"] == "bio_assisted"
                and r["models"]["M-Main"]["prediction"] is not None
            }
            if len(old) != 132:
                raise ValueError("legacy denominator")
        if version == "v6":
            save(RUN / "eligibility.json", qualification(summarize_oof(panel)))
        groups = defaultdict(list)
        for r in panel:
            groups[r["strategy"], r["mode"], r["seed"]].append(r)
            if r["strategy"] != "split-2":
                groups[r["strategy"], r["mode"], "ensemble"].append(r)
        if not any(split == "split-3" for split, _, _ in groups):
            missing = io._load(path / "split_scope.json")["17"]["unavailable"][
                "split-3"
            ]
            for mode in MODES["split-3"]:
                for seed in (17, 43, 91, "ensemble"):
                    for name in MODELS:
                        rows.append(
                            dict(
                                version=version,
                                strategy="split-3",
                                mode=mode,
                                seed=seed,
                                model=name,
                                scope="all",
                                unavailable_reason=missing,
                                **summarize([], name),
                            )
                        )
        for (split, mode, seed), subset in groups.items():
            if seed == "ensemble":
                subset = ensemble(subset)
            scopes = defaultdict(list)
            for r in subset:
                axis = r["axis"]
                scopes["all"].append(r)
                scopes["axis_" + str(axis)].append(r)
                if r["observation"] in old:
                    scopes["legacy132"].append(r)
                    if axis in ("CHEMOKINE", "IL6"):
                        scopes["PBMC_" + axis].append(r)
                if split == "split-3":
                    study = study_by_id(path).get(r["observation"])
                    scopes["study_" + study + "_" + str(axis)].append(r)
            for scope, items in scopes.items():
                for model in MODELS:
                    rows.append(
                        dict(
                            version=version,
                            strategy=split,
                            seed=seed,
                            mode=mode,
                            scope=scope,
                            model=model,
                            **summarize(items, model),
                        )
                    )
            if mode != "bio_assisted" or split not in ("split-1", "split-3"):
                continue
            if version == "v5" and seed == "ensemble":
                common[split] = {r["observation"]: r for r in subset}
            if version != "v6":
                continue
            items = []
            for r in subset:
                mm = r["models"]["M-Main"]
                if mm["prediction"] is None:
                    continue
                item = {**r, **mm}
                for b in ("B0", "B2"):
                    item[b] = r["models"][b]["prediction"]
                    item[b + "_residual"] = r["models"][b]["residual"]
                items.append(item)
            for b in ("B0", "B2"):
                guard = paired_intervals(items, b, split)
                for summary in reversed(rows):
                    if (
                        summary["version"],
                        summary["strategy"],
                        summary["seed"],
                        summary["mode"],
                        summary["scope"],
                        summary["model"],
                    ) == ("v6", split, seed, mode, "all", "M-Main"):
                        summary["vs_" + b] = guard
                        break
            if seed == "ensemble":
                cluster = "study_cluster" if split == "split-3" else "pair_cluster"
                diffs = defaultdict(list)
                for r in items:
                    prev = common[split].get(r["observation"])
                    if prev and prev["models"]["M-Main"]["prediction"] is not None:
                        diffs[r[cluster]].append(
                            abs(r["truth"] - r["prediction"])
                            - abs(r["truth"] - prev["models"]["M-Main"]["prediction"])
                        )
                ci = _interval(list(diffs.values()), PROTOCOL)
                guards[split] = {
                    "common_n": sum(map(len, diffs.values())),
                    "clusters": len(diffs),
                    "delta_mae": mean(x for v in diffs.values() for x in v),
                    "ci95": ci,
                    "significant_mae_increase": bool(ci and ci[0] > 0),
                }
    save(RUN / "regression_guards.json", guards)
    write_table(
        RUN / TABLES[0],
        rows,
        tuple(dict.fromkeys([*rows[0], "unavailable_reason", "vs_B0", "vs_B2"])),
    )


@lru_cache(maxsize=5)
def study_by_id(path):
    with (path / "oof_predictions.tsv").open() as f:
        return {r["observation"]: r["study"] for r in csv.DictReader(f, delimiter="\t")}


def verify_grid(data):
    roles = {r["name"].lower(): r for r in data.roles}
    expected = set()
    for group, names in registry():
        modes = (
            ("bio_assisted", "chem_only")
            if all(roles[n.lower()]["family_gate1"] for n in names)
            else ("bio_assisted",)
        )
        for mode in modes:
            for dose in (1.0, 10.0, 25.0):
                for cell in ("RAW264.7", "THP-1"):
                    for axis in ("PGE2_COX2", "NO_INOS", "TNF", "IL6", "IL1B", "NFKB"):
                        expected.add((group, " + ".join(names), mode, dose, cell, axis))
    actual = set()
    for filename in (PAIR, HIGH):
        for r in read_table(RUN / filename):
            key = (
                r["group"],
                r["members"],
                r["mode"],
                float(r["dose_uM"]),
                r["cell"],
                r["axis"],
            )
            if key in actual:
                raise ValueError("duplicate prediction")
            actual.add(key)
            vals = [
                float(r[k])
                for k in (
                    "y_comb_pred",
                    "additive_ref_pred",
                    "synergy_residual_pred",
                    "seed_std",
                    "attention_normalized_entropy",
                    "attention_top1",
                    "attention_top2",
                )
            ]
            if (
                not np.isfinite(vals).all()
                or abs(vals[0] - vals[1] - vals[2]) > 1e-6
                or vals[3] < 0
                or any(v < -1e-6 or v > 1 + 1e-6 for v in vals[4:])
                or vals[5] > vals[6] + 1e-6
                or (
                    int(r["M"]) >= 3
                    and r["extrapolation_tier"] != "exploratory_higher_order"
                )
            ):
                raise ValueError(key)
    if actual != expected:
        raise ValueError("forecast grid mismatch")
    return len(expected)


def verify(*, replay_forecast=True):
    import json

    from .v6_audit import replay_increment

    source_rows()
    replay_increment()
    for name, digest in io._load(RUN / "frozen_release_sha256.json").items():
        if sha(ROOT / name) != digest:
            raise ValueError("frozen output changed: " + name)
    data = load_data()
    manifest = io._load(RUN / "training_manifest.json")
    if manifest["files"] != io._files(RUN) or manifest["audit"] != data.versions:
        raise ValueError("training manifest")
    folds, _ = io._plan(data)
    panel = read_oof(RUN / "oof_predictions.tsv")
    actual = {(r["seed"], r["fold"], r["mode"], r["observation"]) for r in panel}
    expected = {
        (f.seed, f.id, m, i) for f in folds for m in MODES[f.strategy] for i in f.scored
    }
    if actual != expected:
        raise ValueError("OOF inventory")
    archive = []
    combined = hashlib.sha256(b"[")
    for f in folds:
        check_partition(f, data.decision["measurement_inventory"]["reused"])
        shard = (RUN / "shards" / f"{f.seed}-{f.id}.json").read_bytes()
        combined.update((b"," if f != folds[0] else b"") + shard)
        record = json.loads(shard)
        if record["fold"] != json.loads(json.dumps(vars(f))):
            raise ValueError(f.id)
        if (
            f.seed == 17
            and f.strategy == "split-1"
            and record["models"]["M-Main"]["status"] == "trained"
        ):
            archive.append(f)
    combined.update(b"]\n")
    if combined.hexdigest() != manifest["files"]["fold_training.json"]:
        raise ValueError("individual fold reports differ from training artifact")
    predictions = verify_grid(data)
    if replay_forecast:
        from .v6_forecast import forecast

        with TemporaryDirectory(dir=RUN) as temp:
            forecast(Path(temp), data)
            for filename in (PAIR, HEAD, HIGH, STABLE, "forecast_contexts.json"):
                if sha(Path(temp) / filename) != sha(RUN / filename):
                    raise ValueError("ensemble forward replay: " + filename)
    replay = replay_models(data, archive, RUN, RUN / "checkpoints")
    receipt = io._load(RUN / "candidate_manifest.json")
    for name, digest in (
        receipt["files"] | receipt["code"] | receipt["inputs"]
    ).items():
        if sha(ROOT / name) != digest:
            raise ValueError(name)
    print(
        f"PASS v6: {len(folds)} folds, {predictions} forecasts, {len(archive)} model replays",
        flush=True,
    )
    return (
        data,
        archive,
        {"folds": len(folds), "forecast_rows": predictions, "model_replay": replay},
    )


def receipts(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def finalize():
    metrics()
    files = [
        *(RUN / "audit" / n for n in AUDIT),
        *(RUN / n for n in TABLES),
        *(
            RUN / n
            for n in (
                "forecast_contexts.json",
                "regression_guards.json",
                "fold_boundary.json",
                "training_manifest.json",
                "frozen_release_sha256.json",
            )
        ),
    ]
    code = [
        *sorted(Path(__file__).parent.glob("*.py")),
        ROOT / "scripts/train_monomer_pair_model_v6.py",
        ROOT / "scripts/publish_monomer_pair_v6.py",
    ]
    from .v4_audit import BASELINE
    from .v5_audit import V4

    inputs = [
        PREV / "audit/manifest.json",
        PROC / "source_manifest.json",
        RECIPE,
        PREV / "v5_full/training_manifest.json",
        *(
            d / "oof_predictions.tsv"
            for d in (
                ROOT / "runs" / BASELINE / "modeling/v3",
                ROOT / "runs" / V4 / "modeling/v4",
                PREV / "v4_1_reweighted",
                PREV / "v5_full",
            )
        ),
    ]
    save(
        RUN / "candidate_manifest.json",
        {"files": receipts(files), "code": receipts(code), "inputs": receipts(inputs)},
    )


def publish(verify_only):
    data, archive, accept = verify(replay_forecast=verify_only)
    log = RUN / "unit_tests.log"
    test_log = log.read_text()
    count = re.search(r"^Ran (\d+) tests? in ", test_log, re.MULTILINE)
    if "OK" not in test_log.splitlines() or not count or int(count[1]) < 122:
        raise ValueError("passing unit test evidence required")
    accept.update(
        unit_tests=int(count[1]),
        unit_tests_sha256=sha(log),
        increment_qc_replayed=198,
        reused_measurements_checked=25,
        independent_measurements=3139,
        layer_rows=3164,
        frozen_release_files=len(io._load(RUN / "frozen_release_sha256.json")),
        regression_guards=io._load(RUN / "regression_guards.json"),
    )
    if not verify_only:
        save(RUN / "acceptance.json", accept)
    elif io._load(RUN / "acceptance.json") != accept:
        raise ValueError("acceptance record differs")
    results = [
        (RUN / "audit" / n if n in AUDIT else RUN / n, RESULTS / n)
        for n in (*AUDIT, *TABLES)
    ]
    models = [
        (
            RUN / "checkpoints" / f"{f.seed}-{f.id}-M-Main.pt",
            MODELS_DIR / "checkpoints" / f"{f.seed}-{f.id}-M-Main.pt",
        )
        for f in archive
    ]
    receipt = io._load(RUN / "candidate_manifest.json")
    for dest, files, filename in [
        (MODELS_DIR, models, "model_manifest.json"),
        (RESULTS, results, "release_manifest.json"),
    ]:
        inventory = [
            {
                "source": str(p.relative_to(ROOT)),
                "published": str(q.relative_to(ROOT)),
                "sha256": sha(p),
            }
            for p, q in files
        ]
        manifest = {
            "source_run": str(RUN.relative_to(ROOT)),
            "files": inventory,
            "code": receipt["code"],
            "inputs": receipt["inputs"],
            "candidate_manifest_sha256": sha(RUN / "candidate_manifest.json"),
            "acceptance": receipts([RUN / "acceptance.json"]),
            "entry": "scripts/publish_monomer_pair_v6.py verify",
            "model_loader": "monomer_pair_synergy.calibrated_training.load_checkpoint",
            "retention": "保留唯一 run 的审计、折记录、模型、预测和验证日志，供离线重放。",
        }
        manifest["rank_eligible"] = io._load(RUN / "eligibility.json")["by_model"][
            "M-Main"
        ]["rank_eligible"]
        manifest["archived_scope"] = {
            "model": "M-Main",
            "strategy": "split-1",
            "seed": 17,
            "folds": len(archive),
        }
        manifest["forecast_scope"] = (
            "All eligible Split-1 M-Main folds from seeds 17, 43 and 91 in source_run."
        )
        manifest["fold_feature_loader"] = (
            "monomer_pair_synergy.v6_audit.load_data and calibrated_training._feature_sets(data, fold)['shared']"
        )
        if dest == RESULTS:
            manifest["model_manifest"] = receipts([MODELS_DIR / "model_manifest.json"])
        if not verify_only and not dest.exists():
            with TemporaryDirectory(dir=RUN) as temp:
                staging = Path(temp) / "release"
                staging.mkdir()
                for src, dst in files:
                    target = staging / dst.relative_to(dest)
                    target.parent.mkdir(exist_ok=True)
                    shutil.copyfile(src, target)
                save(staging / filename, manifest)
                staging.rename(dest)
        if io._load(dest / filename) != manifest or any(
            sha(dst) != sha(src) for src, dst in files
        ):
            raise ValueError("release mismatch " + str(dest))
    replay_models(data, archive, RUN, MODELS_DIR / "checkpoints")
    print("PASS v6 release and archived model forwards")
