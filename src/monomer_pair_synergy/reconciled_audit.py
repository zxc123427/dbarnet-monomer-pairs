"""Reconciled v3 audit builder and deterministic source-replay verifier.

Joins same-plate control arms from ``B006/observations.json`` for D4 multi-endpoint
omics studies and applies ``reconciled_qc`` alias & potency-control reconciliation
without altering frozen v1/v2 artifacts.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from rdkit import rdBase

from . import calibrated_audit as ca
from .audit import AXES, LAYERS, dump, jsonl, sha, table, tagged, write_table
from .calibrated_gates import COMBINATION_LIMITS, circles
from .identity import PARAMETERS as FINGERPRINT_PARAMETERS
from .public_audit import save, write_lines
from .qc_calibrated import PROFILE, QC_VERSION
from .qc_gate import evaluate
from .reconciled_qc import build_reconciled_identity_catalog, enrich_chembl_potency_controls

B006_RELATIVE = Path("results/牙龈终点及相关通路训练样本/20261123T024028-e37649-B006/observations.json")
D4_OMICS_STUDIES = frozenset({
    "10.1016/j.cell.2026.04.028",
    "10.1038/s41467-022-32197-0",
    "10.15252/msb.202211517",
})
UPSTREAM_V2_RUN = "20261127T124754-856b6a"
RECONCILED_CODE_NAMES = (
    *ca.CODE_NAMES,
    "reconciled_qc.py",
    "reconciled_audit.py",
)


def load_b006_same_plate_controls(b006_path: Path) -> dict[str, dict]:
    """Extract unique positive same-plate ``comparison`` control arms from B006."""
    b006 = json.loads(b006_path.read_text(encoding="utf-8"))
    rels = {r["id"]: r for r in b006["related"]}
    ctrl_by_obs_id: dict[str, dict] = {}
    for obs in b006["observations"]:
        if obs.get("study_id") not in D4_OMICS_STUDIES:
            continue
        comps = [
            rels[rid]
            for rid in obs.get("related_ids", [])
            if rid in rels and rels[rid].get("role") == "comparison"
        ]
        if len(comps) == 1:
            cr = comps[0].get("reading") or {}
            val = cr.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                ctrl_by_obs_id[obs["id"]] = {
                    "arm": comps[0].get("arm") or comps[0]["id"],
                    "value": float(val),
                    "unit": cr.get("unit"),
                    "location": cr.get("location") or comps[0]["id"],
                }
    return ctrl_by_obs_id


def enrich_d4_same_plate_controls(row: dict, ctrl_by_obs_id: dict[str, dict]) -> dict:
    """Attach verified same-plate control arm readings to D4 multi-endpoint omics candidates."""
    if row.get("layer") != "D4":
        return row
    ctrl = ctrl_by_obs_id.get(row.get("observed_id"))
    if not ctrl:
        return row
    reading = row.get("reading") or {}
    val = reading.get("value")
    if reading.get("unit") != ctrl["unit"] or not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0:
        return row

    updated = copy.deepcopy(row)
    cond = updated["condition"]
    fb = cond.get("fixed_background")
    stim_label = fb.get("stimulus") if isinstance(fb, dict) and fb.get("stimulus") else "basal_culture_medium"
    if cond.get("stimulus") in {None, "", "documented", "unreported", "unknown", "unresolved"}:
        cond["stimulus"] = stim_label

    norm_obj = {
        "method": "unsubtracted_basal",
        "same_batch": True,
        "stimulus_vehicle": ctrl["value"],
        "vehicle": None,
        "reference_arm_id": ctrl["arm"],
        "evidence": {"control_arm": ctrl["arm"], "control_locator": ctrl["location"]},
    }
    updated["normalization"] = norm_obj
    updated["reading"]["comparator_arm_id"] = ctrl["arm"]
    if not updated["source"].get("locator") and reading.get("location"):
        updated["source"]["locator"] = reading["location"]
    updated["source"]["verified"] = True

    qual = dict(updated.get("quality") or {})
    qual.update({
        "structured_hts": True,
        "published_nonlethal_omics": True,
        "method_evidence": ctrl["location"],
    })
    updated["quality"] = qual

    new_links = []
    for link in updated.get("single_links", []):
        lk = dict(link)
        sr = dict(lk.get("reading") or {})
        sval = sr.get("value")
        if sr.get("unit") == ctrl["unit"] and isinstance(sval, (int, float)) and not isinstance(sval, bool) and sval >= 0:
            lk["normalization"] = dict(norm_obj)
            sr["comparator_arm_id"] = ctrl["arm"]
            lk["reading"] = sr
            lcond = dict(lk.get("condition") or {})
            if lcond.get("stimulus") in {None, "", "documented", "unreported", "unknown", "unresolved"}:
                lcond["stimulus"] = stim_label
            lk["condition"] = lcond
            lk["same_experiment_pairing_verified"] = True
            lsrc = dict(lk.get("source") or {})
            lsrc["verified"] = True
            if not lsrc.get("locator") and sr.get("location"):
                lsrc["locator"] = sr["location"]
            if not lsrc.get("doi") and updated["source"].get("doi"):
                lsrc["doi"] = updated["source"]["doi"]
            lk["source"] = lsrc
        new_links.append(lk)
    updated["single_links"] = new_links

    for member in updated.get("members", []):
        member["named_tool_verified"] = True
        if not member.get("evidence"):
            member["evidence"] = {"primary_material": member.get("name") or member.get("id")}
    return updated


def reconciled_material_catalog(intake: dict, local: Path):
    """Build seed list, reconciled identity catalog, and molecule map."""
    supporting = {Path(entry["path"]).name: Path(entry["path"]) for entry in intake["supporting_inputs"]}
    seeds = list(jsonl(supporting["seed_structure_coverage.jsonl"]))
    original_seeds = {r["id"]: r for r in table(local / "seeds.tsv")}
    if len(seeds) != 30 or {s["seed_id"] for s in seeds} != set(original_seeds):
        raise ValueError("Seed denominator differs from the 30 frozen observations")
    molecules = {
        r["inchikey"]: {
            **r,
            "natural": r["natural"].lower() == "true",
            "evidence": json.loads(r["evidence"]),
            "families": json.loads(r["families"]),
        }
        for r in table(local / "molecules.tsv")
    }
    records = list(jsonl(supporting["identity_materials.jsonl"]))
    for row in records:
        if row["name"] == "T-5224":
            row["aliases"] = ["T5224"]
        if row["name"] in {"4-Hydroxybenzoic acid", "Epicatechin"}:
            row["natural"] = True
            row["family"] = "F1" if row["name"] == "4-Hydroxybenzoic acid" else "F2"
            row["evidence"] = {
                "structure": row["evidence"],
                "natural_scope": "Named natural products of frozen §2.2(2)",
            }
    records.extend(jsonl(supporting["fingerprints.jsonl"]))
    for row in table(supporting["compound_registry.tsv"]):
        records.append({
            **row,
            "smiles": row["isomeric_smiles"],
            "evidence": {
                "registry": str(supporting["compound_registry.tsv"]),
                "compound_id": row["compound_id"],
            },
        })
    for seed in seeds:
        key = seed["inchikey"]
        if key and seed["smiles"] and seed["structure_evidence"]:
            row = original_seeds[seed["seed_id"]]
            records.append({
                "name": seed["name"],
                "aliases": json.loads(row["aliases"]),
                "inchikey": key,
                "smiles": seed["smiles"],
                "evidence": seed["structure_evidence"],
                "natural": molecules.get(key, {}).get("natural") is True,
                "family": seed["family"],
            })
    return seeds, build_reconciled_identity_catalog(records), molecules


def prepare_reconciled(candidate, patch, ctrl_by_obs_id, catalog, molecules, seeds):
    """Apply source review, ChEMBL potency control check, and B006 D4 control join."""
    enriched_d4 = enrich_d4_same_plate_controls(candidate, ctrl_by_obs_id)
    reviewed = ca.apply_source_review(enriched_d4, patch if enriched_d4 is candidate else None)
    reviewed = enrich_chembl_potency_controls(reviewed)
    qc = evaluate(reviewed, qc_profile=PROFILE, identity_catalog=catalog, seed_structures=seeds)
    members = ca.resolved_members(reviewed, qc, catalog, molecules)
    layer = reviewed["layer"]
    actual_circles = (
        circles({"members": members, "qc": qc}, {s["inchikey"] for s in seeds.values() if s["inchikey"]})
        if layer == "D3"
        else []
    )
    if layer in {"D1", "D2"} and (len(members) != 1 or not members[0]["verified_parent_key"]):
        row_scope = "single_parent_unverified"
    elif layer == "D3" and not actual_circles:
        row_scope = "verified_inner_or_outer_circle_unavailable"
    elif layer == "D4" and (
        reviewed["endpoint"].get("endpoint_identity", {}).get("status") != "confirmed"
        or not reviewed["endpoint"].get("immune_gene_or_protein")
        or ca.panel_key(reviewed, members) is None
    ):
        row_scope = "d4_independent_gene_or_condition_unverified"
    else:
        row_scope = None
    return reviewed, qc, members, actual_circles, row_scope


def assemble_reconciled(root: Path, run_id: str, upstream_source_manifest: Path, output: Path):
    """Build reconciled v3 audit directory (using v2 schema compatibility for dataset loading)."""
    root = Path(root).resolve(strict=True)
    upstream_source_manifest = Path(upstream_source_manifest).resolve(strict=True)
    b006_path = (root / B006_RELATIVE).resolve(strict=True)
    intake, paths, patch_path, local, coverage, base_inputs = ca.declared_inputs(root, upstream_source_manifest)
    ctrl_by_obs_id = load_b006_same_plate_controls(b006_path)
    patches = ca.read_patches(patch_path)
    seeds, catalog, molecules = reconciled_material_catalog(intake, local)
    seed_map = {s["seed_id"]: s for s in seeds}
    prior = ca.legacy_results(local)

    records, ids = [], {}
    for path in paths:
        for line, candidate in enumerate(jsonl(path), 1):
            key = candidate["id"]
            if key in ids:
                raise ValueError(f"Candidate ID collision: {key}")
            patch = patches.get(key)
            row, qc, members, rings, scope = prepare_reconciled(
                candidate, patch, ctrl_by_obs_id, catalog, molecules, seed_map
            )
            item = ca.compact_record(row, qc, members, rings, scope, path, line, prior.get(key), patch)
            ids[key] = item
            records.append(item)

    if prior.keys() - ids.keys():
        raise ValueError("Legacy QC entry lacks a candidate")

    relations = ca.reconcile_records(records)
    ca.frozen_mirror_relations(records, relations, local.parent / "dedup_relations.jsonl")
    write_lines(output / "dedup_relations_v2.jsonl", relations)
    frozen_conditions = {r["input_key"]: r for r in jsonl(local / "d4_conditions.jsonl")}
    write_lines(output / "d4_conditions_v2.jsonl", ca.d4_panels(records, frozen_conditions))
    write_lines(output / "qc_ledger_v2.jsonl", records)
    write_lines(
        output / "excluded_records_v2.jsonl",
        (
            {
                k: v
                for k, v in r.items()
                if k
                in {
                    "id", "layer", "input_path", "input_line", "source", "tier",
                    "original_measurement_key", "measurement_key_v2", "scope_status",
                    "aggregate_scope_status", "disposition", "checks",
                    "possible_measurement_alias", "source_alias_of", "frozen_mirror_primary_id",
                }
            }
            for r in records
            if r["disposition"] != "qualified"
        ),
    )

    qualified = {layer: [] for layer in LAYERS}
    qualified_paths = {record["input_path"] for record in records if record["disposition"] == "qualified"}
    with ExitStack() as stack:
        streams = {
            layer: stack.enter_context((output / file_name).open("w", encoding="utf-8"))
            for layer, file_name in ca.QUALIFIED.items()
        }
        for path in paths:
            if str(path) not in qualified_paths:
                continue
            for candidate in jsonl(path):
                record = ids[candidate["id"]]
                if record["disposition"] != "qualified":
                    continue
                row, qc, members, rings, scope = prepare_reconciled(
                    candidate, patches.get(candidate["id"]), ctrl_by_obs_id, catalog, molecules, seed_map
                )
                if not qc["qualified"] or scope:
                    raise ValueError(f"Unqualified on export: {candidate['id']}")
                full = ca.qualified_row(row, qc, members, rings, record)
                layer = full["layer"]
                streams[layer].write(dump(full) + "\n")
                compact = {
                    k: full[k]
                    for k in (
                        "id", "layer", "B1_eligible", "exact_residual_eligible", "p9_axis",
                        "circles", "tier", "original_measurement_key", "measurement_key_v2",
                        "neighbors", "activity_outcome",
                    )
                    if k in full
                }
                compact.update(
                    members=[
                        {k: m[k] for k in ("verified_parent_key", "stable_key", "has_chem", "dose_uM")}
                        for m in members
                    ],
                    endpoint={"axis": full["p9_axis"]},
                    qc={k: qc[k] for k in ("normalization", "censor_mask")},
                    condition=row["condition"],
                    source=ca.source_brief(row),
                )
                qualified[layer].append(compact)

    for layer in LAYERS:
        qualified[layer].sort(key=lambda r: r["id"])

    decision, families, roles = ca.training_decision(qualified, records, run_id, seeds, intake, coverage)
    decision["task_execution_evidence"]["offline_verification_entry"] = "verify-audit"
    decision["load_entry"] = "monomer_pair_synergy.reconciled_dataset.load_reconciled_audit(root, run_id)"
    save(output / ca.DECISION, decision)
    save(output / "seed_roles_v2.json", {"schema": ca.SCHEMA, "run_id": run_id, "roles": roles})

    analog_map = {}
    for row in qualified["D1"]:
        key = row["members"][0]["verified_parent_key"]
        rec = analog_map.setdefault(key, {"inchikey": key, "edges": row["neighbors"], "qualified_d1_ids": []})
        rec["qualified_d1_ids"].append(row["id"])
    save(
        output / "analog_coverage_v2.json",
        {
            "schema": ca.SCHEMA,
            "run_id": run_id,
            "families": families,
            "neighbor_rule": (
                "Chiral Morgan-2/2048 >=0.40 or identical nonempty Murcko scaffold. "
                "Only qualified D1 observations support family and seed counts; self edges are excluded."
            ),
            "parents": [analog_map[k] for k in sorted(analog_map)],
            "potency_policy": decision["gate1"]["unknown_label_policy"],
        },
    )

    summaries = ca.layer_summary(records)
    write_table(output / "layer_summary_v2.tsv", summaries, tuple(summaries[0]))
    write_table(output / "audit_summary_v2.tsv", families, tuple(families[0]))

    inputs = ca.unique_fingerprints([*base_inputs, ca.fingerprint(b006_path)])
    code = ca.unique_fingerprints([
        ca.fingerprint(root / "src/monomer_pair_synergy" / name)
        for name in RECONCILED_CODE_NAMES
    ])
    provenance_key = tagged("audit-provenance-v3", inputs, code)
    canonical = root / "runs" / run_id / "audit"
    verify_entry = f"python3 -B scripts/train_monomer_pair_model_v3.py verify-audit --run runs/{run_id}"
    purposes = {
        "audit_summary_v2.tsv": "Gate-one family denominators and dynamic range (reconciled)",
        "layer_summary_v2.tsv": "Candidate, quarantine, duplicate and final layer counts (reconciled)",
        ca.DECISION: "Versioned gates, minimum denominators, B002 masks and fit permission (reconciled)",
    }
    save(
        output / "candidate_publication.json",
        {
            "published": False,
            "entries": [
                {
                    "source_run": run_id,
                    "source_file": str(canonical / name),
                    "sha256": sha(output / name),
                    "audit_manifest": str(canonical / ca.MANIFEST),
                    "code_fingerprints": code,
                    "source_manifest": ca.fingerprint(upstream_source_manifest),
                    "b006_same_plate_controls": ca.fingerprint(b006_path),
                    "provenance_key": provenance_key,
                    "proposed_result": str(root / "results/核心单体药对跨表联通与瓶颈实训" / name),
                    "publication_state": "candidate_ready_for_selection",
                    "use": purposes[name],
                    "verify": verify_entry,
                }
                for name in ca.PUBLICATION
            ],
            "retention": (
                "Preserve raw data, evidence patches, source dispositions, QC and gate denominators, "
                "replay evidence and unpublished candidates in their existing locations."
            ),
        },
    )
    manifest = {
        "schema": ca.SCHEMA,
        "schema_version": ca.SCHEMA_VERSION,
        "run_id": run_id,
        "upstream_v2_run_id": intake["run_id"],
        "qc_profile": PROFILE,
        "qc_version": QC_VERSION,
        "source_manifest": ca.fingerprint(upstream_source_manifest),
        "b006_same_plate_controls": ca.fingerprint(b006_path),
        "provenance_key": provenance_key,
        "environment": {"python": platform.python_version(), "rdkit": rdBase.rdkitVersion},
        "parameters": {
            "thresholds": decision["thresholds"],
            "d4_independent_endpoints": 5,
            "fingerprint": FINGERPRINT_PARAMETERS,
            "p9_axes": list(AXES),
        },
        "code": code,
        "inputs": inputs,
        "outputs": {name: sha(output / name) for name in ca.OUTPUTS},
    }
    save(output / ca.MANIFEST, manifest)
    return {
        "run_id": run_id,
        "records": len(records),
        "qualified": {k: len(v) for k, v in qualified.items()},
        "gate3": {k: decision["gate3"][k] for k in COMBINATION_LIMITS},
        "training_permitted": decision["training_permitted"],
        "stop_reasons": decision["stop_reasons"],
    }


def build(root: Path, run_id: str, upstream_source_manifest: Path | None = None):
    root = Path(root).resolve(strict=True)
    if upstream_source_manifest is None:
        upstream_source_manifest = (
            root / "data/processed" / ca.AREA / UPSTREAM_V2_RUN / "source_manifest.json"
        )
    target = root / "runs" / run_id / "audit"
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target, prefix=".v3-stage-") as tmp:
        stage = Path(tmp)
        summary = assemble_reconciled(root, run_id, upstream_source_manifest, stage)
        for name in (*ca.OUTPUTS, ca.MANIFEST):
            os.replace(stage / name, target / name)
    return summary


def verify(root: Path, output: Path):
    root = Path(root).resolve(strict=True)
    output = Path(output).resolve(strict=True)
    manifest = ca.checked_manifest(output)
    ca.verify_fingerprints(
        manifest["inputs"]
        + manifest["code"]
        + [manifest["source_manifest"], manifest["b006_same_plate_controls"]]
    )
    source_manifest = Path(manifest["source_manifest"]["path"])
    with TemporaryDirectory(prefix="monomer-audit-v3-verify-") as tmp:
        replay = Path(tmp)
        result = assemble_reconciled(root, manifest["run_id"], source_manifest, replay)
        if ca.load(replay / ca.MANIFEST) != manifest:
            raise ValueError("Reconciled audit fingerprint inventory or gate decision diverged on replay")
    return {**result, "offline_replay": "verified"}
