"""Merge the signed v5 and data08 streams into a separate v6 training view."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from . import calibrated_audit as ca
from . import v4_audit as v4
from .audit import jsonl, sha, write_table
from .calibrated_dataset import _row
from .public_audit import save, write_lines
from .qc_calibrated import _neighbor
from .reconciled_dataset import scope_treatment_own_resources
from .v5_audit import load_v5

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT / "runs/20261128T060000-v5cal1"
INC = ROOT / "runs/20261129T080000-v6data08"
PROC = ROOT / "data/processed" / ca.AREA / INC.name
RUN = ROOT / "runs/20261129T100000-v6full"
RECIPE = ROOT / "results/v5误差诊断与校准消融/v5_1_recommended_recipe.json"


def source_rows():
    receipt = ca.load(PROC / "source_manifest.json")
    if sha(PREV / "audit/manifest.json") != receipt["baseline_manifest"]:
        raise ValueError("unexpected v5 audit")
    for name, digest in (receipt["products"] | receipt["files"]).items():
        if sha(ROOT / name) != digest:
            raise ValueError(name)
    layers, keys, added = {}, defaultdict(list), set()
    for layer, filename in ca.QUALIFIED.items():
        old = list(jsonl(PREV / "audit" / filename))
        new = (
            list(jsonl(PROC / (layer.lower() + "_incremental.jsonl")))
            if layer != "D4"
            else []
        )
        layers[layer] = old + new
        local = set()
        for row in layers[layer]:
            k = row["original_measurement_key"]
            if k in local:
                raise ValueError("duplicate in " + layer)
            local.add(k)
            keys[k].append(row["id"])
        added.update(row["original_measurement_key"] for row in new)
    reused = {k: v for k, v in keys.items() if len(v) > 1}
    if (
        [len(layers[k]) for k in ("D1", "D2", "D3", "D4")] != [501, 463, 221, 1979]
        or len(keys) != 3139
        or len(added) != 198
        or added.intersection(reused)
        or len(reused) != 25
        or any(sorted(i[:2] for i in ids) != ["D1", "D2"] for ids in reused.values())
    ):
        raise ValueError("v6 measurement inventory")
    return layers, reused


def assemble():
    layers, reused = source_rows()
    base, _, frozen, proc, manifest, _ = v4._sources(ROOT)
    _, _, _, core, refs = v4._registries(frozen, proc)
    seeds = ca.load(PROC / "seed_additions.json")
    new = {s["seed_id"]: s for s in seeds}
    refs.update(new)
    core.update(new)
    # Recompute the new seeds' neighborhood against the entire qualified D1 pool.
    in_domain = {k: s for k, s in new.items() if s["family"] != "bio_assisted"}
    for row in layers["D1"]:
        neighbors = {
            n["seed_id"]: n for n in row["neighbors"] if n["seed_id"] not in new
        }
        neighbors.update(
            {n["seed_id"]: n for n in _neighbor(row["members"][0], in_domain)}
        )
        row["neighbors"] = list(neighbors.values())
    ledger = [
        *jsonl(PREV / "audit/qc_ledger_v5.jsonl"),
        *jsonl(INC / "increment_qc.jsonl"),
    ]
    coverage = Path(
        ca.load(base / ca.DECISION)["gate3"]["source_completeness"][
            "disposition_source"
        ]
    )
    decision, families, roles = ca.training_decision(
        layers,
        ledger,
        RUN.name,
        list(refs.values()),
        ca.load(Path(manifest["source_manifest"]["path"])),
        coverage,
    )
    roles = [r for r in roles if r["seed_id"] in core]
    decision = v4._replace_roles(decision, roles)
    decision.update(
        schema="monomer_pair_audit_v6",
        schema_version=6,
        role_path="roles.json",
        analog_path="analogs.json",
        fingerprint_manifest="manifest.json",
        load_entry="monomer_pair_synergy.v6_audit.load_data",
    )
    decision["gate2"]["roles_path"] = "roles.json"
    decision["measurement_inventory"] = {
        "layer_rows": 3164,
        "independent_keys": 3139,
        "increment_keys": 198,
        "reused": reused,
    }
    for r in roles:
        if r["family"] == "bio_assisted" and (
            r["family_gate1"] or r["anchor_predict_core"]
        ):
            raise ValueError(r["name"])
    out = RUN / "audit"
    out.mkdir(exist_ok=True, parents=True)
    for name, obj in [
        ("gate_decision_v6", decision),
        ("roles", roles),
        ("analogs", v4._analogs(RUN.name, layers["D1"], families, decision)),
    ]:
        save(out / (name + ".json"), obj)
    for name, rows in [
        ("audit_summary_v6", families),
        ("layer_summary_v6", ca.layer_summary(ledger)),
    ]:
        write_table(out / (name + ".tsv"), rows, tuple(rows[0]))
    for layer, rows in layers.items():
        write_lines(out / ca.QUALIFIED[layer], rows)
    save(
        out / "manifest.json",
        {
            "inputs": {
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    PREV / "audit/manifest.json",
                    PROC / "source_manifest.json",
                    RECIPE,
                ]
            },
            "outputs": {
                p.name: sha(p)
                for p in sorted(out.iterdir())
                if p.name != "manifest.json"
            },
        },
    )


def load_data():
    out = RUN / "audit"
    manifest = ca.load(out / "manifest.json")
    for folder, items in ((ROOT, manifest["inputs"]), (out, manifest["outputs"])):
        for name, digest in items.items():
            if sha(folder / name) != digest:
                raise ValueError(name)
    data = load_v5(ROOT, PREV)
    decision = ca.load(out / "gate_decision_v6.json")
    roles = ca.load(out / "roles.json")
    tables = decision["denominators"]
    obs = dict(data.observations)
    excluded = dict(data.excluded)
    structures = {}
    for layer in ("D1", "D2", "D3"):
        for raw in jsonl(out / ca.QUALIFIED[layer]):
            rid = raw["id"]
            if rid in obs or rid in excluded:
                continue
            row = _row(
                raw,
                rid in tables["B1_row_ids"],
                rid in tables["exact_residual_row_ids"],
                structures,
            )
            if layer in ("D1", "D2") and not row.axis:
                excluded[rid] = {
                    "reason": "endpoint_outside_p9_model_channels",
                    "layer": layer,
                    "endpoint": row.endpoint,
                }
            else:
                obs[rid] = scope_treatment_own_resources(row)
    return replace(
        data,
        observations=dict(sorted(obs.items())),
        excluded=excluded,
        roles=tuple(roles),
        decision=decision,
        denominators=tables,
        training_permitted=decision["training_permitted"],
        stop_reason=decision["stop_reason"],
        analogs=ca.load(out / "analogs.json"),
        core_keys=tuple(sorted(r["inchikey"] for r in roles if r["pair_eval_core"])),
        anchor_keys=tuple(
            sorted(r["inchikey"] for r in roles if r["anchor_predict_core"])
        ),
        chemical_keys=tuple(
            sorted(
                {m.key for o in obs.values() for m in o.members if m.chemical_allowed}
            )
        ),
        gate_counts={k: decision["gate3"][k] for k in decision["gate3"]["thresholds"]},
        versions={
            **data.versions,
            "run_id": RUN.name,
            "audit_manifest_sha256": sha(out / "manifest.json"),
            "audit_schema": "monomer_pair_audit_v6",
            "audit_schema_version": 6,
        },
    )


def replay_increment():
    """Read-only reconstruction of the 198 admitted rows from the signed 08 assets."""
    import importlib.util

    from . import reconciled_audit as ra
    from .reconciled_qc import build_reconciled_identity_catalog

    path = ROOT / "scripts/audit_v6_incremental_data.py"
    if sha(path) != ca.load(PROC / "source_manifest.json")["script_sha256"]:
        raise ValueError("08 replay code changed")
    spec = importlib.util.spec_from_file_location("data08_replay", path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    materials = upstream.identities()
    seeds = {m["id"]: m for n, m in materials.items() if n != "IOX4"}
    molecules = {m["inchikey"]: m for m in materials.values()}
    catalog = build_reconciled_identity_catalog(materials.values())
    raw = [*upstream.literature(materials), *upstream.database_rows(materials)]
    candidates = INC / "candidates.jsonl"
    ledger = list(jsonl(INC / "increment_qc.jsonl"))
    qualified = {
        row["id"]: row
        for layer in ("d1", "d2", "d3")
        for row in jsonl(PROC / (layer + "_incremental.jsonl"))
    }
    replayed = set()
    for idx, (r, recorded, decision) in enumerate(
        zip(raw, jsonl(candidates), ledger, strict=True), 1
    ):
        if ca.dump(r) != ca.dump(recorded) or r["id"] != decision["id"]:
            raise ValueError("candidate reconstruction at row " + str(idx))
        result = ra.prepare_reconciled(r, None, {}, catalog, molecules, seeds)
        rec = ca.compact_record(*result, candidates.relative_to(ROOT), idx, None, None)
        if rec["checks"] != decision["checks"]:
            raise ValueError("QC checks diverged for " + r["id"])
        if decision["disposition"] == "qualified":
            row = ca.qualified_row(*result[:-1], decision)
            if ca.dump(row) != ca.dump(qualified[r["id"]]):
                raise ValueError("qualified row reconstruction: " + r["id"])
            replayed.add(r["id"])
    if replayed != qualified.keys() or len(replayed) != 198:
        raise ValueError("increment replay coverage")
    return len(replayed)
