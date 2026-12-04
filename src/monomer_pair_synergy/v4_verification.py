"""Read-only provenance and coverage checks for the v4 calculation."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import v4_audit, v4_metrics, v4_ranking, v4_training
from .audit import sha
from .dataset import _json
from .training import MODES

TRAINING_LAUNCHER = "logs/B002-T001/attempt-0/first-install-source/train_monomer_pair_model_v4.py"
COUNT_FIELDS = {
    "D1": "stage_a_d1_p9_row_ids",
    "D2": "stage_a_d2_p9_row_ids",
    "D3": "stage_c_all_d3_combination_loss_row_ids",
    "D4": "stage_b_d4_row_ids",
}


def training_state(root, run):
    """Check the signed run and regenerate the per-seed folds from the audited input."""
    output = run / "modeling/v4"
    if output.resolve(strict=True) != output:
        raise ValueError("v4 modeling path escapes its run")
    data = v4_audit.load_v4_audit(root, run.name)
    protocol = v4_training._load(output / "protocol.json")
    if _json(protocol) != _json(v4_training._protocol()):
        raise ValueError("v4 training protocol or recorded runtime differs")
    provenance = v4_training._provenance(root, data, protocol)
    receipts = v4_training.verify_training(output, provenance=provenance)
    if sha(run / TRAINING_LAUNCHER) != receipts["launcher_sha256"]:
        raise ValueError("historical v4 training launcher fingerprint mismatch")
    folds, coverage = v4_training._plan(data)
    records = v4_training._load(output / "fold_training.json")
    if (receipts["planned_folds"] != len(folds)
            or receipts["ready_folds"] != sum(f.status == "ready" for f in folds)
            or _json([r["fold"] for r in records]) != _json([asdict(f) for f in folds])):
        raise ValueError("recorded fold plan differs from source-replayed folds")
    saved = v4_training._load(output / "split_scope.json")
    if _json({s: {k: v for k, v in row.items() if k != "oof"} for s, row in saved.items()}) != _json(coverage):
        raise ValueError("recorded split scope differs from source-replayed coverage")
    checkpoints = {
        item["checkpoint"]
        for row in records for item in row["models"].values() if item["status"] == "trained"
    }
    canonical = {
        f"checkpoints/{fold.seed}-{fold.id}-{model}.pt"
        for fold in folds if fold.status == "ready"
        for model in v4_training.training.MODELS[2:]
    }
    if checkpoints != canonical or canonical != {p for p in receipts["files"] if p.startswith("checkpoints/")}:
        raise ValueError("v4 checkpoint inventory differs from fitted folds and models")
    return data, output, receipts, folds, records, saved


def verify_coverage(data, run, output, folds, saved):
    gate = v4_training._load(run / "audit" / v4_audit.DECISION)
    counts = {layer: len(data.denominators[field]) for layer, field in COUNT_FIELDS.items()}
    families = gate["gate1"]["families_passed"]
    if not gate["training_permitted"] or not {"F1", "F2", "F6"}.issubset(families):
        raise ValueError("required Gate 1 families or v4 training gate are closed")
    if counts != {layer: sum(1 for _ in v4_audit.jsonl(run / "audit" / name))
                  for layer, name in v4_audit.ca.QUALIFIED.items()}:
        raise ValueError("audited layer count differs from the training denominators")

    b1 = set(data.denominators["B1_row_ids"])
    exact = set(data.denominators["exact_residual_row_ids"])
    tier_c = {rid for rid in data.stage_ids("C") if data.observations[rid].raw["tier"] == "C"}
    if tier_c & (b1 | exact):
        raise ValueError("Tier-C appears in a B1 or exact residual denominator")

    rows = v4_metrics.read_oof(output / "oof_predictions.tsv")
    keys = {(r["seed"], r["strategy"], r["fold"], r["mode"], r["observation"]) for r in rows}
    scheduled = {(f.seed, f.strategy, f.id, mode, rid)
                 for f in folds for mode in MODES[f.strategy] for rid in f.scored}
    if keys != scheduled or len(rows) != len(keys):
        raise ValueError("OOF keys differ from source-replayed scores")
    actual = {seed: {strategy: {mode: Counter() for mode in modes} for strategy, modes in MODES.items()
                     if strategy in saved[seed]["strategies"]} for seed in saved}
    for row in rows:
        rid = row["observation"]
        obs = data.observations[rid]
        scoring = row["b1_scoring_reference"] is not None
        residual = row["true_residual"] is not None
        forward = row["models"]["B1"]["prediction"] is not None
        if (obs.raw["tier"] != row["tier"] or obs.scale.value != row["truth"]
                or scoring != (rid in b1) or residual != (rid in exact)
                or (forward and rid not in b1)):
            raise ValueError(f"OOF source truth or denominator differs: {rid}")
        if scoring and (row["b1_scoring_reference"] != obs.b1_target or row["true_residual"] != obs.residual_target):
            raise ValueError(f"OOF source reference differs: {rid}")
        actual[str(row["seed"])][row["strategy"]][row["mode"]].update(
            {"rows": 1, "exact_reference": scoring, "true_residual": residual, "b1_forward": forward})
    if actual != {s: row["oof"] for s, row in saved.items()}:
        raise ValueError("recorded aggregate OOF counts differ from the row-level matrix")
    return {"qualified": counts, "gate1_passed": families, "scoring_rows": len(rows),
            "split_1_and_2_leakage_checks": "passed", "tier_c_whitelist_intersection": 0,
            "tier_c_observations": len(tier_c)}


def verify(root, run, *, master=None):
    root = Path(root)
    data, output, receipts, folds, _, saved = training_state(root, run)
    coverage = verify_coverage(data, run, output, folds, saved)
    metrics = v4_metrics.evaluate_saved(root, run.name, verify_only=True)
    forecast = v4_ranking.run_forecast(root, run.name, master=master, verify_only=True)
    return {"run_id": run.name, "training_permitted": True, "coverage": coverage,
            "training_manifest_sha256": sha(output / v4_training.MANIFEST),
            "planned_folds": receipts["planned_folds"], "ready_folds": receipts["ready_folds"],
            "verified_checkpoint_digests": len(receipts["files"]) - len(v4_training.TABLES),
            "metrics": metrics, "forecast_and_factors": forecast}
