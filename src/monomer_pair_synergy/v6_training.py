"""Apply the frozen C0 training curriculum after checking each fold's shared keys."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from . import v4_training as io
from . import v5_pipeline as trainer
from .audit import sha
from .v6_audit import RECIPE, ROOT, RUN, assemble, load_data


def check_partition(fold, reused):
    side = {
        rid: label
        for label in ("train", "validation", "test")
        for rid in getattr(fold, label)
    }
    for key, ids in reused.items():
        if len({side[i] for i in ids if i in side}) > 1:
            raise ValueError(f"{fold.seed}/{fold.id} measurement leakage: {key}")


EVALUATION = {
    "forecast_contexts": ["RAW264.7 LPS", "THP-1 LPS"],
    "per_member_doses_uM": [1, 10, 25],
    "seed_aggregation": "Mean of all eligible folds within seed, then equal mean of the three seeds (17,43,91).",
    "seed_std": "Population standard deviation of the three seed means of total response.",
    "strong_residual_abs_threshold": 0.30,
    "additive_reference": "Sum of predicted member responses from the same checkpoint and context (log2 scale).",
    "d2_axis_counts": "All audited D2 rows in member display order on this axis, including potency records.",
    "d2_input_hit_counts": "Distinct selected response records across ensemble folds in the requested context and dose; chemical-only inputs use zero.",
    "bootstrap": "10,000 resamples of paired resource-connected pair or study clusters; percentile intervals, seed 4611.",
    "stability": "Attention on active positive-dose pairs. Single-pair entropy defined as zero; Top-2 sums available weights.",
    "coverage": "M>=3 is exploratory. D3 has 197 binary and 24 ternary rows, no M>=4.",
    "strict_gate": "Use the frozen eligibility protocol; longitudinal strong-direction guards use the 09 threshold.",
}


def frozen_receipts():
    directories = [
        *ROOT.glob("models/monomer-pair-explicit9-v[345]"),
        *ROOT.glob("results/核心单体*"),
        *ROOT.glob("results/黄芩生地*"),
        ROOT / "results/v5误差诊断与校准消融",
    ]
    files = {
        str(p.relative_to(ROOT)): sha(p)
        for d in directories
        for p in sorted(d.rglob("*"))
        if p.is_file()
    }
    path = RUN / "frozen_release_sha256.json"
    if path.exists() and io._load(path) != files:
        raise ValueError("frozen publication inventory changed")
    if not path.exists():
        io._save(path, files)


def train(workers):
    if (RUN / "training_manifest.json").exists():
        raise ValueError("completed training already exists")
    recipe = io._load(RECIPE)
    locked = {
        "recipe_id": "C0_v5_default",
        "study_weight": "sqrt_inv",
        "stage_c_single_weight": 0.10,
        "stage_c_potency_weight": 0.10,
        "ctx_lr_mult": 2.0,
        "min_epochs_c": 15,
        "stage_c_d3_only": False,
    }
    if any(recipe[k] != v for k, v in locked.items()):
        raise ValueError("unexpected recipe")
    if workers < 1:
        raise ValueError("positive worker count required")
    RUN.mkdir(exist_ok=True)
    frozen_receipts()
    assemble()
    data = load_data()
    if not data.training_permitted:
        raise ValueError(data.stop_reason)
    folds, coverage = io._plan(data)
    reused = data.decision["measurement_inventory"]["reused"]
    for f in folds:
        check_partition(f, reused)
    io._save(
        RUN / "fold_boundary.json",
        {"folds": len(folds), "reused_keys": len(reused), "violations": []},
    )
    (RUN / "shards").mkdir(exist_ok=True)
    (RUN / "checkpoints").mkdir(exist_ok=True)
    io._save(
        RUN / "protocol.json",
        io._protocol()
        | {
            "stage": "v6",
            "recipe": locked,
            "recipe_sha256": sha(RECIPE),
            "v6_evaluation": EVALUATION,
        },
    )
    os.environ.update(dict.fromkeys(io.THREAD_ENV, "1"))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=trainer._init_worker,
        initargs=(data, RUN, io._clusters(data)),
    ) as pool:
        io._collect(RUN, folds, coverage, pool.map(trainer._fit_worker, folds))
    io._save(RUN / "split_scope.json", coverage)
    io._save(
        RUN / "training_manifest.json",
        {"audit": data.versions, "files": io._files(RUN)},
    )
