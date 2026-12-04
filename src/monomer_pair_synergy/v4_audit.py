"""Merge the frozen v3 audit and the verified Huangqin–Shengdi increment."""

from collections import Counter, defaultdict
from dataclasses import replace
from fcntl import LOCK_EX, flock
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from rdkit import rdBase

from . import calibrated_audit as ca
from . import reconciled_audit as ra
from .audit import AXES, LAYERS, dump, jsonl, sha, tagged, write_table
from .calibrated_gates import circles, family_and_roles, gate_three
from .identity import PARAMETERS as FINGERPRINT_PARAMETERS
from .public_audit import save, write_lines
from .qc_calibrated import _doi_value, _neighbor, _normalize_response
from .qc_gate import molecular_identity
from .reconciled_qc import build_reconciled_identity_catalog

BASELINE = "20261127T174500-c9a4e1"
INCREMENT = "20261127T221947-6feee9"
SCHEMA = "monomer_pair_audit_v4"
MANIFEST = "manifest_v4.json"
DECISION = "gate_decision_v4.json"
ROLES = "seed_roles_v4.json"
ANALOGS = "analog_coverage_v4.json"
REFERENCES = "structure_references_v4.json"
PANELS = "d4_conditions_v4.jsonl"
CONTROLS = "d4_same_plate_controls_v4.jsonl"
QC = "qc_ledger_v4.jsonl"
DEDUP = "dedup_relations_v4.jsonl"
PUBLICATION = ("audit_summary_v4.tsv", "layer_summary_v4.tsv", DECISION)
OUTPUTS = (*ca.QUALIFIED.values(), *PUBLICATION, ROLES, ANALOGS, REFERENCES, PANELS,
           CONTROLS, QC, DEDUP, "candidate_publication.json")
HUANGQIN = frozenset(f"CMP-{name}" for name in ("BAICALIN", "BAICALEIN", "WOGONIN",
                                               "WOGONOSIDE", "OROXYLIN-A"))
SHENGDI = frozenset(("CMP-CATALPOL", "CMP-ACTEOSIDE"))
SUPPORT = frozenset(f"CMP-{name}" for name in ("AUCUBIN", "ISOACTEOSIDE",
                                              "REHMANNIOSIDE-A", "REHMANNIOSIDE-D"))
IDENTITY_ONLY = "CMP-HYDROXYTYROSOL"
CANDIDATES = tuple(f"{origin}_target_candidates.jsonl" for origin in ("chembl", "pubchem", "literature"))
SPEC_VERSION = 4


def _run_directory(root, run_id):
    if (not isinstance(run_id, str) or Path(run_id).name != run_id
            or run_id in {"", ".", "..", BASELINE, INCREMENT, ra.UPSTREAM_V2_RUN, ca.FROZEN}):
        raise ValueError("Expected a separate v4 run ID")
    runs = (root / "runs").resolve(strict=True)
    directory = runs / run_id
    if directory.is_symlink() or (directory / "audit").is_symlink():
        raise ValueError("A v4 run and audit must be actual directories")
    return directory


def _receipt_paths(root, items):
    results = []
    for item in items:
        asset = Path(item["asset"])
        if asset.is_absolute() or ".." in asset.parts:
            raise ValueError(f"Invalid registered source path: {asset}")
        results.append({"path": str(root / asset), "sha256": item["sha256"]})
    return results


def _sources(root):
    baseline = root / "runs" / BASELINE / "audit"
    increment = root / "runs" / INCREMENT / "audit"
    processed = root / "data/processed" / ca.AREA
    intake = processed / INCREMENT
    raw = root / "data/raw" / ca.AREA / INCREMENT
    baseline_manifest = ca.checked_manifest(baseline)
    if baseline_manifest["run_id"] != BASELINE:
        raise ValueError("Unexpected frozen v3 audit ID")
    source_file = intake / "source_manifest.json"
    source = ca.load(source_file)
    verification = ca.load(increment / "verification.json")
    if (source["run_id"], source["baseline_id"], source["schema_reference"], verification["status"]) != (
            INCREMENT, BASELINE, ra.UPSTREAM_V2_RUN, "PASS"):
        raise ValueError("Unexpected increment manifest or pre-audit status")
    processed_files = {intake / name for name in (*CANDIDATES, "identity_materials.jsonl",
                                                 "seed_structure_coverage.jsonl")}
    registered = _receipt_paths(root, source["processed_outputs"])
    if {Path(item["path"]) for item in registered} != processed_files:
        raise ValueError("Increment candidate inventory differs from its source manifest")
    frozen_processed = processed / ra.UPSTREAM_V2_RUN
    required_seed_inputs = {frozen_processed / name for name in ("identity_materials.jsonl",
                                                                 "seed_structure_coverage.jsonl")}
    if required_seed_inputs - {Path(item["path"]) for item in _receipt_paths(root, source["frozen_inputs"])}:
        raise ValueError("Increment omits its frozen identity or structure registry")
    increment_inputs = _receipt_paths(root, [
        *(item for section in ("raw_assets", "frozen_inputs", "processed_outputs", "code")
          for item in source[section]),
        *ca.load(raw / "chembl_frozen_response_receipts.json").values(),
        *verification["qualified_seed_role_and_pair_files"],
    ])
    inputs = ca.unique_fingerprints([
        *increment_inputs,
        *baseline_manifest["inputs"],
        *baseline_manifest["code"],
        baseline_manifest["source_manifest"],
        baseline_manifest["b006_same_plate_controls"],
        *({"path": str(baseline / name), "sha256": expected}
          for name, expected in baseline_manifest["outputs"].items()),
        *(ca.fingerprint(path) for path in (
            baseline / ca.MANIFEST, source_file, increment / "verification.json", increment / "dedup_relations.jsonl",
            *(increment / ca.QUALIFIED[layer] for layer in ("D1", "D2", "D3")),
        )),
    ])
    ca.verify_fingerprints(inputs)
    return baseline, increment, frozen_processed, intake, baseline_manifest, inputs


def _indexed(rows, key):
    result = {}
    for row in rows:
        identity = row[key]
        if identity in result:
            raise ValueError(f"Duplicate {key}: {identity}")
        result[identity] = row
    return result


def _registries(frozen, increment):
    original = _indexed(jsonl(frozen / "seed_structure_coverage.jsonl"), "seed_id")
    added = _indexed(jsonl(increment / "seed_structure_coverage.jsonl"), "seed_id")
    identity = _indexed(jsonl(increment / "identity_materials.jsonl"), "id")
    if (len(original) != 30 or set(added) != HUANGQIN | SHENGDI | SUPPORT
            or set(original) & set(added) != SHENGDI
            or not (set(added) | {IDENTITY_ONLY}) <= identity.keys()):
        raise ValueError("Frozen denominator or incremental identity inventory differs")
    for sid, seed in added.items():
        if (molecular_identity(seed["smiles"], seed["inchikey"])
                or seed["inchikey"] != identity[sid]["inchikey"]
                or seed["family"] != identity[sid]["family"]
                or (sid in original and (seed["inchikey"], seed["family"])
                    != (original[sid]["inchikey"], original[sid]["family"]))):
            raise ValueError(f"Core or support structure does not reconcile: {sid}")
    hydroxytyrosol = identity[IDENTITY_ONLY]
    if molecular_identity(hydroxytyrosol["smiles"], hydroxytyrosol["inchikey"]):
        raise ValueError("Hydroxytyrosol identity does not reconcile")
    core = {**original, **{sid: added[sid] for sid in HUANGQIN}}
    references = {**core, **{sid: added[sid] for sid in SUPPORT}}
    parents = [seed["inchikey"] for seed in references.values() if seed["inchikey"]]
    if len(parents) != len(set(parents)) or hydroxytyrosol["inchikey"] in parents:
        raise ValueError("Reused parent in the v4 structure reference roster")
    return original, added, identity, core, references


def _replay_increment(frozen, processed, audit, original, added, identity):
    # Reproduce the pre-audit with its original identity dictionary and scope.
    seed_map = {**original, **added}
    molecules = {s["inchikey"]: s for s in seed_map.values() if s["inchikey"]}
    catalog = build_reconciled_identity_catalog([
        *jsonl(frozen / "identity_materials.jsonl"), *identity.values(),
    ])
    ledger, prepared = [], {}
    for name in CANDIDATES:
        candidate_path = processed / name
        for lineno, candidate in enumerate(jsonl(candidate_path), 1):
            reviewed = ra.prepare_reconciled(candidate, None, {}, catalog, molecules, seed_map)
            record = ca.compact_record(*reviewed, Path("data/processed") / ca.AREA / INCREMENT / name,
                                       lineno, None, None)
            ledger.append(record)
            prepared[record["id"]] = reviewed[:-1]
    _indexed(ledger, "id")
    relations = ca.reconcile_records(ledger)
    if ledger != list(jsonl(audit / "qc_ledger.jsonl")) or relations != list(jsonl(audit / "dedup_relations.jsonl")):
        raise ValueError("Increment candidate QC or original deduplication diverged on replay")
    layers = {layer: [] for layer in LAYERS}
    for record in ledger:
        if record["disposition"] == "qualified":
            layers[record["layer"]].append(ca.qualified_row(*prepared[record["id"]], record))
    for layer in ("D1", "D2", "D3"):
        if layers[layer] != list(jsonl(audit / ca.QUALIFIED[layer])):
            raise ValueError(f"{layer} pre-audited qualified data diverged on replay")
    verification = ca.load(audit / "verification.json")
    if sum(map(len, layers.values())) != verification["qualified_rows_checked"] or layers["D4"]:
        raise ValueError("Replayed increment counts differ from its verification")
    return layers, ledger, relations


def _provenance_keys(row):
    """Index documented measurement aliases and same-source original readout coordinates."""
    condition, source = row["condition"], row["source"]
    coordinate = list(json.loads(ca.coordinates(row, row["members"])))
    coordinate[-1] = sorted([
        m["verified_parent_key"] or m["stable_key"],
        ["uM", format(m["dose_uM"], ".12g")] if m["dose_uM"] is not None
        else ca.comparable_member_dose(m),
    ] for m in row["members"])
    doi = _doi_value(source["doi"]).removeprefix("doi:") if source.get("doi") else None
    assay = source.get("assay_id") or source.get("aid")
    namespace = (str(assay).upper() if assay else None, doi or condition.get("study"))
    coordinate[0] = namespace
    norm = row["qc"].get("normalization") or {}
    kind = norm.get("method")
    # D1/D2 can share an observed fixed response, but potency outcomes describe a curve.
    coordinate.append(kind if kind in {"assay_potency", "assay_inactive"} else "fixed_response")
    coordinate.append(condition.get("batch"))
    scope = "single" if row["layer"] in {"D1", "D2"} else row["layer"]
    physical = dump((scope, coordinate))
    aliases = {row["original_measurement_key"], *row.get("source_aliases", ()),
               *row.get("source_keys", ())}
    keys = {("alias", physical, alias) for alias in aliases if alias}
    keys.add(("measurement", physical, row["measurement_key_v2"]))
    locator = row["reading"].get("location") or source.get("locator")
    if any(namespace) and source.get("verified") is True and locator:
        keys.add(("locator", physical, dump(locator)))
    if assay and source.get("verified") is True:
        # A frozen PubChem deposit mirror identifies the original readout across
        # database-specific document and assay IDs. The material and assay context still agree.
        mirror_coordinate = dump((scope, coordinate[2:]))
        keys.update(("verified_deposit_alias", mirror_coordinate, alias)
                    for alias in aliases if isinstance(alias, str) and alias.startswith("pubchem:"))
    if assay and source.get("record_id") is not None and source.get("verified") is True:
        record_id = str(source["record_id"])
        keys.add(("assay_record", physical, record_id))
        activity_alias = f"chembl:activity:{record_id}"
        if namespace[0].startswith("CHEMBL") and record_id.isdecimal() and activity_alias in aliases:
            # The verified assay and deposit activity identify the study even if
            # one capture includes a DOI and the other only a ChEMBL document label.
            deposited_coordinate = dump((scope, namespace[0], coordinate[1:]))
            keys.add(("verified_chembl_activity", deposited_coordinate, activity_alias))
    return keys, physical


def _merge(baseline, increment):
    """Keep frozen IDs and physical keys, reject contradictory same-source data."""
    parents, fingerprints, rows, coordinates = {}, {}, {}, {}

    def find(rid):
        while parents[rid] != rid:
            parents[rid] = parents[parents[rid]]
            rid = parents[rid]
        return rid

    for is_frozen, layers in ((True, baseline), (False, increment)):
        for layer in LAYERS:
            for row in layers[layer]:
                rid = row["id"]
                if rid in rows:
                    raise ValueError(f"Qualified ID collision: {rid}")
                parents[rid] = rid
                rows[rid] = row, is_frozen
                keys, coordinates[rid] = _provenance_keys(row)
                for key in sorted(keys):
                    if key in fingerprints:
                        parents[find(rid)] = find(fingerprints[key])
                    else:
                        fingerprints[key] = rid

    groups = defaultdict(list)
    for rid in rows:
        groups[find(rid)].append(rid)
    result = {layer: [] for layer in LAYERS}
    relations, audited = [], {}
    for ids in groups.values():
        ids.sort(key=lambda rid: (not rows[rid][1], rid))
        primary, _ = rows[ids[0]]
        signatures = {ca.response_signature(rows[rid][0]) for rid in ids}
        by_layer = defaultdict(list)
        for rid in ids:
            by_layer[rows[rid][0]["layer"]].append(rid)
        frozen_keys = {rows[rid][0]["measurement_key_v2"] for rid in ids if rows[rid][1]}
        if len(signatures) != 1 or len(frozen_keys) > 1:
            raise ValueError(f"Conflicting same-source measurements: {ids}")
        key = primary["measurement_key_v2"]
        shared_aliases = set()
        if len(ids) > 1:
            for rid in ids:
                physical_row, _ = rows[rid]
                shared_aliases.update(physical_row.get("source_aliases", ()))
                shared_aliases.add(physical_row["original_measurement_key"])
        for layer, members in sorted(by_layer.items()):
            kept, *removed = members
            if any(rows[rid][1] for rid in removed):
                raise ValueError(f"Ambiguous aliases between frozen measurements: {members}")
            row, is_frozen = rows[kept]
            if not is_frozen and row["measurement_key_v2"] != key:
                row = {**row, "measurement_key_v2": key,
                       "original_measurement_key": primary["original_measurement_key"]}
            if shared_aliases - set(row.get("source_aliases", ())):
                row = {**row, "source_aliases": sorted(shared_aliases)}
            result[layer].append(row)
            for rid in members:
                audited[rid] = {"merge_coordinate": coordinates[rid], "merged_measurement_key": key,
                                "merge_disposition": "qualified" if rid == kept else "duplicate"}
            if len(ids) > 1:
                relations.append({"layer": layer, "members": members,
                                  "physical_group_members": sorted(ids), "kept": kept, "removed_ids": removed,
                                  "measurement_key_v2": key, "signature": next(iter(signatures)),
                                  "reason": "same_original_measurement" if removed else "shared_physical_supervision"})
    for layer in LAYERS:
        result[layer].sort(key=lambda row: row["id"])
        _indexed(result[layer], "measurement_key_v2")
    return result, sorted(relations, key=lambda row: (row["layer"], row["kept"])), audited


def _d4_controls(root, baseline_manifest, rows):
    path = root / ra.B006_RELATIVE
    if ca.fingerprint(path) != baseline_manifest["b006_same_plate_controls"]:
        raise ValueError("B006 same-plate source does not match the frozen manifest")
    source = ca.load(path)
    originals = _indexed(source["observations"], "id")
    roles_by_related_id = {r["id"]: r["role"] for r in source["related"]}
    controls = ra.load_b006_same_plate_controls(path)
    for row in rows:
        rid = row["id"]
        raw = originals[row["observed_id"]]["reading"]
        control = controls[row["observed_id"]]
        restored = ra.enrich_d4_same_plate_controls(row, controls)
        normalized, error = _normalize_response(row["reading"], restored["normalization"])
        comparison_ids = [identifier for identifier in originals[row["observed_id"]]["related_ids"]
                          if roles_by_related_id.get(identifier) == "comparison"]
        if (error or normalized != row["qc_normalized"]
                or restored["normalization"] != row["normalization"]
                or raw["value"] != row["reading"]["value"] or raw["unit"] != row["reading"]["unit"]
                or control["arm"] != row["resources"]["comparison_arm_id"] or len(comparison_ids) != 1):
            raise ValueError(f"{rid}: B006 same-plate value, arm, or normalization differs")
        yield {"id": rid, "observation_id": row["observed_id"], "panel_key": row["panel_key"],
               "observed_reading": raw, "comparison_observation_id": comparison_ids[0],
               "comparison": control, "qc_normalized": normalized,
               "source_path": str(ra.B006_RELATIVE)}


def _apply_references(layers, core, references):
    core_keys = {seed["inchikey"] for seed in core.values() if seed["inchikey"]}
    for row in layers["D1"]:
        edges = _neighbor(row["members"][0], references)
        if not edges:
            raise ValueError(f"{row['id']}: v4 lost qualified D1 structure references")
        row["neighbors"] = edges
        row["qc"]["checks"]["QC-1"]["evidence"][0]["neighbors"] = edges
    for row in layers["D3"]:
        row["circles"] = circles(row, core_keys)
        if not row["circles"]:
            raise ValueError(f"{row['id']}: v4 lost a qualified D3 circle")


def _replace_roles(decision, roles):
    """Apply Gate 2 and related stage admission for the given roster."""
    gate = {**decision["gate2"]}
    for field in ("seed_denominator", "pair_eval_core_denominator", "anchor_predict_core_denominator"):
        gate[field] = len(roles)
    for flag in ("pair_eval_core", "anchor_predict_core", "zero_d3_extrapolation"):
        gate[f"{flag}_ids"] = [r["seed_id"] for r in roles if r[flag]]
    denominators = {**decision["denominators"]}
    pair_eval_rows = {rid for role in roles if role["pair_eval_core"] for rid in role["participating_d3_row_ids"]}
    denominators["stage_c_pair_eval_row_ids"] = sorted(
        pair_eval_rows.intersection(denominators["stage_c_all_d3_combination_loss_row_ids"],
                                    denominators["stage_c_d3_p9_row_ids"]))
    stages = {**decision["b002_input_status"],
              "stage_c_pair_eval_core_combinations": bool(denominators["stage_c_pair_eval_row_ids"])}
    stop_reasons = [f"gate3:{name}" for name, gap in decision["gate3"]["difference_to_threshold"].items() if gap]
    stop_reasons.extend(f"input:{name}" for name, present in stages.items() if not present)
    return {**decision, "gate2": gate, "denominators": denominators, "b002_input_status": stages,
            "b002_training_inputs_available": all(stages.values()), "training_permitted": not stop_reasons,
            "stop_reason": stop_reasons[0] if stop_reasons else None, "stop_reasons": stop_reasons}


def _reference_report(run_id, layers, original, added, identities, core, refs):
    entries = []
    for sid in sorted(refs.keys() | {IDENTITY_ONLY}):
        item = refs.get(sid) or identities[sid]
        key = item["inchikey"]
        exact = [r["id"] for r in layers["D1"] if r["members"][0]["verified_parent_key"] == key] if key else []
        edges = (_neighbor(identities[sid], refs) if sid == IDENTITY_ONLY else [])
        entries.append({
            "seed_id": sid, "name": item["name"], "family": item["family"], "inchikey": key,
            "smiles": item["smiles"], "core": sid in core, "d1_structure_reference": sid in refs,
            "frozen_identity_evidence": original.get(sid, {}).get("structure_evidence"),
            "incremental_identity_evidence": identities.get(sid, {}).get("evidence") if (
                sid in added or sid == IDENTITY_ONLY) else None,
            "identity_only_neighbor_edges": edges,
            "exact_parent_d1_row_ids": exact,
        })
    return {"schema": SCHEMA, "run_id": run_id, "core_denominator": len(core),
            "d1_reference_roster": sorted(refs), "entries": entries}


def _analogs(run_id, d1, families, decision):
    parents = {}
    for row in d1:
        key = row["members"][0]["verified_parent_key"]
        entry = parents.setdefault(key, {"inchikey": key, "edges": row["neighbors"], "qualified_d1_ids": []})
        entry["qualified_d1_ids"].append(row["id"])
    return {"schema": SCHEMA, "run_id": run_id, "families": families,
            "neighbor_rule": "Chiral Morgan-2/2048 >=0.40 or identical nonempty Murcko scaffold. "
                             "Self edges are retained in the ledger and excluded from Gate 1 and Gate 2 counts.",
            "potency_policy": decision["gate1"]["unknown_label_policy"],
            "parents": [parents[key] for key in sorted(parents)]}


def _adapt(layers, decision, core_roles, refs, analogs, panels, versions=None):
    from .reconciled_dataset import adapt_reconciled

    gates = gate_three(layers["D3"])
    ref_structures = [r for r in refs["entries"] if r["d1_structure_reference"]]
    reference_ids = [r["seed_id"] for r in ref_structures]
    core_ids = {r["seed_id"] for r in ref_structures if r["core"]}
    if (reference_ids != refs["d1_reference_roster"] or set(reference_ids) - core_ids != SUPPORT
            or len(core_ids) != 35 or refs["core_denominator"] != 35
            or len(reference_ids) != 39 or core_ids != {r["seed_id"] for r in core_roles}):
        raise ValueError("Invalid core and structural reference inventories")
    families, all_roles = family_and_roles(layers, ref_structures, gates["rows"])
    checked_core_roles = [r for r in all_roles if r["seed_id"] in core_ids]
    if dump(checked_core_roles) != dump(core_roles) or families != analogs["families"]:
        raise ValueError("v4 gate and core roles disagree with qualified records")
    if dump(_replace_roles(decision, checked_core_roles)) != dump(decision):
        raise ValueError("v4 core role denominators or training permission disagree")
    compat = _replace_roles(decision, all_roles)
    compat.update(schema=ca.SCHEMA, schema_version=ca.SCHEMA_VERSION, role_path="seed_roles_v2.json",
                  analog_path="analog_coverage_v2.json", fingerprint_manifest=ca.MANIFEST)
    dataset = adapt_reconciled(layers, compat, all_roles, {**analogs, "schema": ca.SCHEMA}, panels,
                               versions=versions)
    return replace(
        dataset, decision=decision, roles=tuple(core_roles), analogs=analogs,
        denominators=decision["denominators"], training_permitted=decision["training_permitted"],
        stop_reason=decision["stop_reason"],
        core_keys=tuple(sorted({role["inchikey"] for role in core_roles if role["pair_eval_core"]})),
        anchor_keys=tuple(sorted({role["inchikey"] for role in core_roles if role["anchor_predict_core"]})),
    )


def _assemble(root, run_id, output):
    baseline, increment, frozen, processed, base_manifest, inputs = _sources(root)
    original, added, identities, core, refs = _registries(frozen, processed)
    new_layers, increment_ledger, increment_relations = _replay_increment(
        frozen, processed, increment, original, added, identities,
    )
    base_layers = {layer: list(jsonl(baseline / ca.QUALIFIED[layer])) for layer in LAYERS}
    layers, relations, merge_status = _merge(base_layers, new_layers)
    _apply_references(layers, core, refs)

    qualified = {r["id"]: r for values in layers.values() for r in values}
    records = []
    for source_batch, ledger in ((BASELINE, jsonl(baseline / "qc_ledger_v2.jsonl")),
                                  (INCREMENT, increment_ledger)):
        for raw in ledger:
            rid = raw["id"]
            if (raw["disposition"] == "qualified") != (rid in merge_status):
                raise ValueError(f"{rid}: original qualified stream differs from its ledger")
            final = merge_status.get(rid)
            row = {**raw, "source_batch": source_batch, "upstream_disposition": raw["disposition"],
                   "disposition": final["merge_disposition"] if final else raw["disposition"]}
            if final:
                row.update(final)
            if rid in qualified:
                row["circles"] = qualified[rid]["circles"]
                if row["layer"] == "D1":
                    row["neighbors"] = qualified[rid]["neighbors"]
            records.append(row)
    if not qualified.keys() <= _indexed(records, "id").keys():
        raise ValueError("Qualified data missing from the combined ledger")
    records.sort(key=lambda r: (r["layer"], r["id"]))

    panels = list(jsonl(baseline / "d4_conditions_v2.jsonl"))
    coverage = Path(ca.load(baseline / ca.DECISION)["gate3"]["source_completeness"]["disposition_source"])
    decision, families, all_roles = ca.training_decision(
        layers, records, run_id, [refs[sid] for sid in sorted(refs)],
        ca.load(Path(base_manifest["source_manifest"]["path"])), coverage,
    )
    roles = [role for role in all_roles if role["seed_id"] in core]
    decision = _replace_roles(decision, roles)
    decision.update(schema=SCHEMA, schema_version=SPEC_VERSION, role_path=ROLES, analog_path=ANALOGS,
                    fingerprint_manifest=MANIFEST, load_entry="monomer_pair_synergy.v4_audit.load_v4_audit(root, run_id)",
                    upstream_runs={"baseline": BASELINE, "increment": INCREMENT},
                    structure_reference_path=REFERENCES)
    decision["gate2"]["roles_path"] = ROLES
    decision["gate3"]["source_completeness"]["increment_disposition_source"] = str(increment / "summary.json")
    decision["task_execution_evidence"]["offline_verification_entry"] = "verify-audit"
    analogs = _analogs(run_id, layers["D1"], families, decision)
    references = _reference_report(run_id, layers, original, added, identities, core, refs)
    _adapt(layers, decision, roles, references, analogs, panels)

    for layer in LAYERS:
        write_lines(output / ca.QUALIFIED[layer], layers[layer])
    write_lines(output / QC, records)
    upstream_relations = [
        {**row, "source_batch": source_batch, "phase": "upstream"}
        for source_batch, rows in ((BASELINE, jsonl(baseline / "dedup_relations_v2.jsonl")),
                                   (INCREMENT, increment_relations))
        for row in rows
    ]
    write_lines(output / DEDUP, [*upstream_relations, *({**r, "phase": "merge"} for r in relations)])
    write_lines(output / PANELS, panels)
    write_lines(output / CONTROLS, _d4_controls(root, base_manifest, layers["D4"]))
    save(output / ROLES, {"schema": SCHEMA, "run_id": run_id, "roles": roles})
    save(output / ANALOGS, analogs)
    save(output / REFERENCES, references)
    save(output / DECISION, decision)
    summaries = ca.layer_summary(records)
    upstream_counts = Counter((r["layer"], r["source_batch"], r["upstream_disposition"]) for r in records)
    batch_counts = Counter((r["layer"], r["source_batch"]) for r in records)
    merge_counts = Counter(r["layer"] for r in records if r.get("merge_disposition") == "duplicate")
    for summary in summaries:
        layer = summary["layer"]
        summary.update(baseline_candidates=batch_counts[layer, BASELINE],
                       increment_candidates=batch_counts[layer, INCREMENT],
                       baseline_qualified=upstream_counts[layer, BASELINE, "qualified"],
                       increment_qualified=upstream_counts[layer, INCREMENT, "qualified"],
                       merge_duplicates=merge_counts[layer])
    write_table(output / "layer_summary_v4.tsv", summaries, tuple(summaries[0]))
    write_table(output / "audit_summary_v4.tsv", families, tuple(families[0]))

    code = ca.unique_fingerprints([
        ca.fingerprint(root / "src/monomer_pair_synergy" / name)
        for name in (*ra.RECONCILED_CODE_NAMES, "v4_audit.py", "reconciled_dataset.py",
                     "calibrated_dataset.py", "dataset.py", "tanimoto_kpca.py")
    ])
    provenance = tagged("audit-provenance-v4", inputs, code)
    target = root / "runs" / run_id / "audit"
    release = root / "results/黄芩生地合入显式通路瓶颈实训"
    publication_use = {
        "audit_summary_v4.tsv": "Read Gate 1 family denominators and response dispersion.",
        "layer_summary_v4.tsv": "Reconcile frozen and incremental candidate and qualified layer counts.",
        DECISION: "Read family and role thresholds, training permission, and exact-reference masks.",
    }
    save(output / "candidate_publication.json", {
        "published": False,
        "acceptance_report": None,
        "entries": [{"source_run": run_id, "source_file": str(target / name), "sha256": sha(output / name),
                     "audit_manifest": str(target / MANIFEST), "provenance_key": provenance,
                     "code_fingerprints": code, "use": publication_use[name],
                     "source_manifests": [ca.fingerprint(baseline / ca.MANIFEST),
                                          ca.fingerprint(processed / "source_manifest.json")],
                     "proposed_result": str(release / name), "publication_state": "candidate_ready_for_selection",
                     "verify": f"scripts/train_monomer_pair_model_v4.py verify-audit --run runs/{run_id}"}
                    for name in PUBLICATION],
        "retention": "Retain source receipts, ledgers, excluded observations, and candidate files for offline replay.",
    })
    manifest = {
        "schema": SCHEMA, "schema_version": SPEC_VERSION, "run_id": run_id,
        "qc_profile": ca.PROFILE, "qc_version": ca.QC_VERSION,
        "baseline_audit_manifest": ca.fingerprint(baseline / ca.MANIFEST),
        "increment_source_manifest": ca.fingerprint(processed / "source_manifest.json"),
        "b006_same_plate_controls": base_manifest["b006_same_plate_controls"],
        "environment": {"python": platform.python_version(), "rdkit": rdBase.rdkitVersion},
        "parameters": {"thresholds": decision["thresholds"], "fingerprint": FINGERPRINT_PARAMETERS,
                       "d4_independent_endpoints": 5, "p9_axes": list(AXES),
                       "core_denominator": len(core), "reference_roster": len(refs)},
        "provenance_key": provenance, "inputs": inputs, "code": code,
        "outputs": {name: sha(output / name) for name in OUTPUTS},
    }
    save(output / MANIFEST, manifest)
    return {"run_id": run_id, "records": len(records),
            "qualified": {layer: len(layers[layer]) for layer in LAYERS},
            "gate1_passed": decision["gate1"]["families_passed"],
            "gate3": {key: decision["gate3"][key] for key in decision["gate3"]["thresholds"]},
            "training_permitted": decision["training_permitted"], "stop_reasons": decision["stop_reasons"]}


def checked_manifest(directory):
    """Check the actual selected copy, including the complete output inventory."""
    manifest = ca.load(directory / MANIFEST)
    if (manifest.get("schema"), manifest.get("schema_version"), manifest.get("qc_profile"),
            manifest.get("qc_version")) != (SCHEMA, SPEC_VERSION, ca.PROFILE, ca.QC_VERSION):
        raise ValueError("v4 audit schema or QC version mismatch")
    if set(manifest["outputs"]) != set(OUTPUTS):
        raise ValueError("v4 audit output fingerprint inventory mismatch")
    for name, expected in manifest["outputs"].items():
        if sha(directory / name) != expected:
            raise ValueError(f"v4 output fingerprint mismatch: {name}")
    return manifest


def _check_install_target(target):
    if target.is_dir() and any(target.iterdir()):
        if not (target / MANIFEST).is_file() or ca.load(target / MANIFEST).get("schema") != SCHEMA:
            raise ValueError(f"Refusing to replace a non-v4 audit directory: {target}")


def build(root, run_id):
    root = Path(root).resolve(strict=True)
    run = _run_directory(root, run_id)
    run.mkdir(exist_ok=True)
    target = run / "audit"
    _check_install_target(target)
    with (run / ".audit-build.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        _check_install_target(target)
        with TemporaryDirectory(dir=run, prefix=".v4-stage-") as tmp:
            stage = Path(tmp)
            result = _assemble(root, run_id, stage)
            ca.verify_fingerprints(checked_manifest(stage)["inputs"])
            if not target.exists() or not any(target.iterdir()):
                stage.chmod(0o755)
                os.replace(stage, target)
            else:
                # A partial replacement fails checks against the preceding manifest.
                for name in (*OUTPUTS, MANIFEST):
                    os.replace(stage / name, target / name)
    return result


def verify(root, directory, *, run_id=None):
    root = Path(root).resolve(strict=True)
    directory = Path(directory).resolve(strict=True)
    manifest = checked_manifest(directory)
    recorded_run = manifest["run_id"]
    _run_directory(root, recorded_run)
    if run_id is not None and run_id != recorded_run:
        raise ValueError("v4 audit run ID mismatch")
    ca.verify_fingerprints([*manifest["inputs"], *manifest["code"]])
    with TemporaryDirectory(prefix="monomer-audit-v4-verify-") as tmp:
        output = Path(tmp)
        result = _assemble(root, recorded_run, output)
        if ca.load(output / MANIFEST) != manifest:
            raise ValueError("v4 audit diverged on source replay")
    return {**result, "offline_replay": "verified"}


def load_v4_audit(root, run_id):
    """Verify and adapt the audited v4 data for reconciled training."""
    root = Path(root).resolve(strict=True)
    directory = _run_directory(root, run_id) / "audit"
    manifest_digest = sha(directory / MANIFEST)
    manifest = checked_manifest(directory)
    verify(root, directory, run_id=run_id)
    layers = {layer: tuple(jsonl(directory / name)) for layer, name in ca.QUALIFIED.items()}
    decision, roles, refs, analogs = (ca.load(directory / name) for name in (DECISION, ROLES, REFERENCES, ANALOGS))
    panels = tuple(jsonl(directory / PANELS))
    if checked_manifest(directory) != manifest or sha(directory / MANIFEST) != manifest_digest:
        raise ValueError("v4 audit changed during verification")
    return _adapt(layers, decision, roles["roles"], refs, analogs, panels, versions={
        "run_id": run_id, "audit_schema": SCHEMA, "audit_schema_version": SPEC_VERSION,
        "qc_profile": ca.PROFILE, "qc_version": ca.QC_VERSION, "audit_manifest_sha256": manifest_digest,
        "audit_provenance_key": manifest["provenance_key"], "audit_output_sha256": manifest["outputs"],
        "baseline_audit_manifest": manifest["baseline_audit_manifest"],
        "increment_source_manifest": manifest["increment_source_manifest"],
        "b006_same_plate_controls": manifest["b006_same_plate_controls"],
        "audit_verification": "source_replay_verified",
    })
