"""Replay the calibrated audit from the verified v2 intake and frozen v1 evidence."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import platform

from rdkit import rdBase

from .audit import AXES, LAYERS, dump, jsonl, sha, table, tagged, write_table
from .calibrated_gates import (
    COMBINATION_LIMITS, EXACT_TIERS, FAMILY_LIMITS, ROLE_LIMITS, TIERS, circles,
    family_and_roles, gate_three, potency_category,
)
from .identity import PARAMETERS as FINGERPRINT_PARAMETERS
from .public_audit import comparable_member_dose, observation_key, save, write_lines
from .qc_calibrated import PROFILE, QC_VERSION, build_identity_catalog, _material_identity
from .qc_gate import evaluate, molar_dose
from .target_sources import AREA, FROZEN, PBMC, S04, VERSION as SOURCE_VERSION, load, target_endpoint

SCHEMA = "monomer_pair_audit_v2"
SCHEMA_VERSION = 2
MANIFEST = "manifest_v2.json"
DECISION = "gate_decision_v2.json"
QUALIFIED = {layer: f"qualified_{layer.lower()}.jsonl" for layer in LAYERS}
PUBLICATION = ("audit_summary_v2.tsv", "layer_summary_v2.tsv", DECISION)
OUTPUTS = (*QUALIFIED.values(), *PUBLICATION, "qc_ledger_v2.jsonl", "dedup_relations_v2.jsonl",
           "excluded_records_v2.jsonl", "d4_conditions_v2.jsonl", "analog_coverage_v2.json",
           "seed_roles_v2.json", "candidate_publication.json")
CONTEXT_FIELDS = ("study", "experiment", "plate", "model", "species", "time", "stimulus", "fixed_background")
CODE_NAMES = ("audit.py", "calibrated_audit.py", "calibrated_gates.py", "public_audit.py", "qc_gate.py",
              "qc_calibrated.py", "target_sources.py", "endpoint_identity.py", "identity.py", "legacy_qc_provenance.py")


def fingerprint(path):
    return {"path": str(path), "sha256": sha(path)}


def unique_fingerprints(entries):
    records = {}
    for entry in entries:
        path = str(Path(entry["path"]).resolve())
        item = {"path": path, "sha256": entry["sha256"]}
        if path in records and records[path] != item:
            raise ValueError(f"Conflicting source fingerprints: {path}")
        records[path] = item
    return [records[path] for path in sorted(records)]


def verify_fingerprints(entries):
    for entry in entries:
        path = Path(entry["path"])
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Fingerprint mismatch: {path}")


def declared_inputs(root, source_manifest):
    intake = load(source_manifest)
    if intake["source_version"] != SOURCE_VERSION or intake["frozen_run_id"] != FROZEN:
        raise ValueError("Unsupported source intake or frozen run")
    local = root / "runs" / FROZEN / "audit/local"
    frozen_processed = root / "data/processed" / AREA / FROZEN
    run_id = intake["run_id"]
    if not run_id or run_id == FROZEN or Path(run_id).name != run_id:
        raise ValueError("Calibrated audit requires a separate run ID")
    intake_processed = root / "data/processed" / AREA / run_id
    inputs = {str(item["path"]): item for item in intake["candidate_inputs"]}
    expected = (local / "candidates.jsonl",
                *(frozen_processed / f"{name}_candidates.jsonl" for name in ("chembl", "pubchem", "literature")),
                *(intake_processed / f"{name}_target_candidates.jsonl" for name in ("chembl", "literature")))
    patches = intake_processed / "evidence_patches.jsonl"
    if set(inputs) != {str(p) for p in (*expected, patches)}:
        raise ValueError("Candidate intake differs from the declared frozen and incremental inventory")
    from .legacy_qc_provenance import manifest_digest

    local_path = local / "input_manifest.json"
    public_path = local.parent / "manifest.json"
    manifest_digest(local_path, root, sha, local=True)
    manifest_digest(public_path, root, sha, local=False)
    local_manifest = load(local_path)
    public_manifest = load(public_path)
    prior_release = root / "results/核心单体药对多级监督验证/release_manifest.json"
    coverage = root / "runs" / run_id / "audit/sources/source_coverage.json"
    frozen_guard = root / ".agent-workflow/coding/runs" / run_id / "requirements"
    old_v1_stage = root / "docs/02_阶段二/阶段总结/02_核心单体药对多级监督验证.md"
    old_v1_plan = root / "docs/02_阶段二/02_核心单体药对多级监督建模/01_核心单体数据盘点与多级监督模型训练方案.md"
    frozen_plan = root / ".agent-workflow/coding/runs" / FROZEN / "requirements" / old_v1_plan.name
    current_plan, = sorted(frozen_guard.glob("*.md"))
    references = [fingerprint(p) for p in (source_manifest, prior_release, old_v1_stage, old_v1_plan, frozen_plan, current_plan)]
    references.extend(intake["candidate_inputs"] + intake["supporting_inputs"] +
                      intake["audit_outputs"] + intake["code"])
    for source in intake["request_sources"]:
        references.extend([source, *source["failed_assets"]])
        if source["original"]:
            references.append(source["original"])
    references.extend(item for item in local_manifest["inputs"] if "audit_code" not in item["purposes"])
    references.extend({**item, "path": str(local / item["path"])} for item in local_manifest["outputs"].values())
    for key, records in public_manifest["records"].items():
        if key != "code":
            references.extend(records)
    inputs = unique_fingerprints(references)
    verify_fingerprints(inputs)
    return intake, expected, patches, local, coverage, inputs


def read_patches(path):
    result = {}
    for row in jsonl(path):
        key = row["candidate_id"]
        if key in result or set(row["before"]) != set(row["after"]):
            raise ValueError(f"Duplicate or inconsistent before/after patch: {key}")
        result[key] = row
    return result


def material_catalog(intake, local):
    supporting = {Path(entry["path"]).name: Path(entry["path"]) for entry in intake["supporting_inputs"]}
    seeds = list(jsonl(supporting["seed_structure_coverage.jsonl"]))
    original_seeds = {r["id"]: r for r in table(local / "seeds.tsv")}
    if len(seeds) != 30 or {s["seed_id"] for s in seeds} != set(original_seeds):
        raise ValueError("Seed denominator differs from the 30 frozen observations")
    molecules = {r["inchikey"]: {**r, "natural": r["natural"].lower() == "true",
                 "evidence": json.loads(r["evidence"]), "families": json.loads(r["families"])}
                 for r in table(local / "molecules.tsv")}
    records = list(jsonl(supporting["identity_materials.jsonl"]))
    for row in records:
        if row["name"] == "T-5224":
            row["aliases"] = ["T5224"]
        if row["name"] in {"4-Hydroxybenzoic acid", "Epicatechin"}:
            row["natural"] = True
            row["family"] = "F1" if row["name"] == "4-Hydroxybenzoic acid" else "F2"
            row["evidence"] = {"structure": row["evidence"],
                               "natural_scope": "Named natural products of frozen §2.2(2)"}
    records.extend(jsonl(supporting["fingerprints.jsonl"]))
    for row in table(supporting["compound_registry.tsv"]):
        records.append({**row, "smiles": row["isomeric_smiles"], "evidence": {
            "registry": str(supporting["compound_registry.tsv"]), "compound_id": row["compound_id"]}})
    for seed in seeds:
        key = seed["inchikey"]
        if key and seed["smiles"] and seed["structure_evidence"]:
            row = original_seeds[seed["seed_id"]]
            records.append({"name": seed["name"], "aliases": json.loads(row["aliases"]), "inchikey": key,
                            "smiles": seed["smiles"], "evidence": seed["structure_evidence"],
                            "natural": molecules.get(key, {}).get("natural") is True,
                            "family": seed["family"]})
    return seeds, build_identity_catalog(records), molecules


def primary_condition(candidate, doi):
    """Fill specific stimuli only where an archived control or panel protocol establishes one."""
    c = candidate["condition"]
    if c.get("stimulus") != "documented":
        return None
    reference = candidate["reading"].get("comparator_arm_id") or ""
    if doi == PBMC:
        if reference.startswith("X02.R848."):
            return "R848"
        if reference.startswith("X02.LPS."):
            return "LPS"
    if doi == S04:
        axis = candidate["endpoint"].get("axis")
        if axis == "TNF" and c.get("time") in {"2 h", "3 h"}:
            return "LPS 100 pg/mL"
        if axis == "IL1B" and c.get("time") == "24 h":
            return "LPS 1 µg/mL"
    return None


def apply_source_review(candidate, patch):
    if patch:
        if (candidate.get("observed_id") != patch["frozen_observed_id"] or
                any(candidate.get(k) != v for k, v in patch["before"].items())):
            raise ValueError(f"Before image differs for {candidate['id']}")
        candidate = {**candidate, **patch["after"]}
    if "qc" in candidate:
        candidate.pop("qc")
    if candidate.get("scope_status") is None:
        candidate["scope_status"] = "eligible"
    source = candidate["source"]
    doi = source.get("doi")
    # AID 586 gives the qualifier and outcome for the fitted curve as separate
    # submission fields. The recorded fixed-dose percent is an equality measurement.
    locator = source.get("locator")
    if (str(source.get("aid")) == "586" and isinstance(locator, dict)
            and str(locator.get("column", "")).casefold().startswith("inhibition at ")):
        read = candidate["reading"]
        candidate["reading"] = {**read, "deposited_curve_relation": read.get("relation"), "relation": "="}
        candidate["deposited_curve_outcome"] = candidate.get("activity_outcome")
        candidate["activity_outcome"] = "unknown"
    if stimulus := primary_condition(candidate, doi):
        c = candidate["condition"]
        locator = "Figure 2 caption/source reference arm"
        if doi == S04:
            layers = candidate["endpoint"].get("measurement_layers") or []
            locator = "S04 §2.5, cytokine mRNA expression" if "rna" in layers else "S04 §2.4, cytokine protein secretion"
        candidate["condition"] = {**c, "original_stimulus": c["stimulus"], "stimulus": stimulus,
                                  "stimulus_evidence": locator}
        if "single_links" in candidate:
            candidate["single_links"] = [
                {**link, "condition": {**link["condition"], "original_stimulus": c["stimulus"], "stimulus": stimulus}}
                if link["condition"].get("stimulus") == c["stimulus"] and link["condition"].get("study") == c.get("study")
                and link["condition"].get("experiment") == c.get("experiment") else link for link in candidate["single_links"]]
    deposit = candidate.get("original_deposit", {}).get("activity")
    if candidate.get("cross_version_numeric_match") is True and deposit:
        mapped = target_endpoint(deposit, candidate["reading"])
        candidate["endpoint"] = mapped
        if mapped["axis"] and candidate["scope_status"] == "unresolved_measured_endpoint":
            candidate["scope_status"] = "eligible"
    if candidate.get("cross_version_numeric_match") is False:
        candidate["scope_status"] = "conflicting_original_numeric_deposits"
    if candidate.get("possible_measurement_alias"):
        candidate["scope_status"] = "pending_primary_duplicate_resolution"
    if candidate["layer"] == "D1" and candidate["endpoint"].get("axis") not in AXES:
        if candidate["scope_status"] in {"eligible", "natural_or_semisynthetic_origin_unproved"}:
            candidate["scope_status"] = "unresolved_measured_endpoint"
    return candidate


def resolved_members(candidate, qc, catalog, molecules):
    by_id = {m["member"]: m for m in qc["checks"]["QC-1"]["evidence"]}
    result = []
    for m, dose in zip(candidate["members"], qc["dose_uM"], strict=True):
        record = by_id[m["id"]]
        material, error, _hard = _material_identity(m, catalog)
        key = material.get("inchikey") if error is None else None
        known = molecules.get(key, {})
        is_natural = bool(key and (material.get("natural") is True or known.get("natural") is True))
        if material.get("catalog_evidence"):
            proof = material["catalog_evidence"]
            natural_basis = proof.get("natural_scope") if isinstance(proof, dict) else None
        else:
            natural_basis = None
        stable = key or f"bio:{candidate['condition'].get('study')}:{m['id']}"
        result.append({**material, "verified_parent_key": key, "stable_key": stable,
                       "has_chem": record["has_chem"], "natural": is_natural,
                       "natural_basis": natural_basis, "dose_uM": dose["uM"] if dose else None})
    return result


def response_signature(row):
    """Canonicalize the reported numerical value while keeping independent comparison arms distinct."""
    r = row["reading"]
    potency = molar_dose([r.get("value"), r.get("unit")], {})
    value = (format(potency["uM"], ".10g"), "uM") if potency else (r.get("value"), r.get("unit"))
    return dump((value, str(r.get("metric") or r.get("scale") or "").casefold().removeprefix("pubchem "),
                 r.get("relation") or "="))


def coordinates(row, members):
    c, reading, e = row["condition"], row["reading"], row["endpoint"]
    material_doses = sorted((m["stable_key"], dump(comparable_member_dose(m))) for m in members)
    # Distinct endpoint methods may share an axis or symbol but remain separate original readings.
    endpoint = (e.get("canonical_endpoint") or e.get("name"), e.get("method"), e.get("matrix"))
    comparator = reading.get("comparator_arm_id") or row.get("normalization", {}).get("reference_arm_id")
    return dump((*(c.get(k) for k in CONTEXT_FIELDS), comparator, endpoint, material_doses))


def panel_key(row, members):
    c = row["condition"]
    if not c.get("input_key"):
        return None
    parts = sorted((m["stable_key"], dump(comparable_member_dose(m))) for m in members)
    return tagged("condition-v2", row["origin"], c["input_key"], *(c.get(k) for k in CONTEXT_FIELDS), parts)


def aliases_for(row):
    if row.get("original_measurement_key"):
        return [observation_key(row)]
    return sorted(set(row.get("source_keys") or (observation_key(row),)))


def tier_label(qc):
    return TIERS.get(qc["pair_tier"], "not_applicable")


def prepare(candidate, patch, catalog, molecules, seeds):
    row = apply_source_review(candidate, patch)
    qc = evaluate(row, qc_profile=PROFILE, identity_catalog=catalog, seed_structures=seeds)
    members = resolved_members(row, qc, catalog, molecules)
    layer = row["layer"]
    actual_circles = circles({"members": members, "qc": qc},
                             {s["inchikey"] for s in seeds.values() if s["inchikey"]}) if layer == "D3" else []
    if layer in {"D1", "D2"} and (len(members) != 1 or not members[0]["verified_parent_key"]):
        row_scope = "single_parent_unverified"
    elif layer == "D3" and not actual_circles:
        row_scope = "verified_inner_or_outer_circle_unavailable"
    elif layer == "D4" and (row["endpoint"].get("endpoint_identity", {}).get("status") != "confirmed" or
                           not row["endpoint"].get("immune_gene_or_protein") or panel_key(row, members) is None):
        row_scope = "d4_independent_gene_or_condition_unverified"
    else:
        row_scope = None
    return row, qc, members, actual_circles, row_scope


def source_brief(row):
    s = row["source"]
    return {k: s[k] for k in ("doi", "assay_id", "aid", "sid", "record_id", "locator", "verified") if k in s}


def compact_record(row, qc, members, actual_circles, scope, library, line, legacy_pass, patch):
    e = row["endpoint"]
    return {"id": row["id"], "layer": row["layer"], "origin": row.get("origin"),
            "input_path": str(library), "input_line": line, "source": source_brief(row),
            "observed_id": row.get("observed_id"), "source_keys": row.get("source_keys", []),
            "aliases": aliases_for(row), "coordinate_key": coordinates(row, members),
            "response_signature": response_signature(row), "possible_measurement_alias": row.get("possible_measurement_alias"),
            "source_alias_of": row.get("source_alias_of"), "legacy_qualified": legacy_pass,
            "evidence_patch": patch["reason"] if patch else None,
            "explicit_original_key": row.get("original_measurement_key"),
            "scope_status": qc["scope_status"], "aggregate_scope_status": scope,
            "checks": {k: {key: v[key] for key in ("status", "reason")} for k, v in qc["checks"].items()},
            "qc_qualified_before_reconciliation": qc["qualified"], "tier": tier_label(qc),
            "circles": actual_circles, "endpoint_axis": e.get("axis"),
            "endpoint_measured_status": e.get("measured_endpoint_status"), "endpoint_gene": e.get("canonical_endpoint"),
            "dose_uM": [m["dose_uM"] for m in members], "member_keys": [m["stable_key"] for m in members],
            "member_count": len(members), "raw_value": row["reading"].get("value"),
            "raw_unit": row["reading"].get("unit"), "raw_relation": row["reading"].get("relation"),
            "deposited_curve_relation": row["reading"].get("deposited_curve_relation"),
            "deposited_curve_outcome": row.get("deposited_curve_outcome"),
            "potency_category": potency_category({"qc": qc, "activity_outcome": row.get("activity_outcome")}),
            "normalization_method": (qc["normalization"] or {}).get("method"),
            "log2fc": (qc["normalization"] or {}).get("log2fc"),
            "pAct": (qc["normalization"] or {}).get("pAct"),
            "pAct_relation": (qc["normalization"] or {}).get("pAct_relation"), "censor_mask": qc["censor_mask"],
            "panel_key": panel_key(row, members) if row["layer"] == "D4" else None,
            "panel_input_key": row["condition"].get("input_key") if row["layer"] == "D4" else None}


def reconcile_records(records):
    """Union original aliases before resolving normalized condition/arm and dose identities."""
    aliases, groups = {}, defaultdict(list)

    def root(key):
        while key in aliases:
            key = aliases[key]
        return key

    for row in records:
        layer = "single" if row["layer"] in {"D1", "D2"} else row["layer"]
        keys = [root((layer, key, row["coordinate_key"])) for key in row["aliases"]]
        head, *tail = sorted(set(keys))
        for alias in tail:
            aliases[alias] = head
            groups[head].extend(groups.pop(alias, []))
        groups[head].append(row)

    relations = []
    for (_layer, fallback, coordinate), group in groups.items():
        all_aliases = sorted({key for row in group for key in row["aliases"] + row["source_keys"]})
        originals = sorted({row["explicit_original_key"] for row in group if row["explicit_original_key"]})
        original = originals[0] if originals else fallback
        key = tagged("measurement-v2", original, coordinate)
        if any(row["scope_status"].startswith("conflicting_original") for row in group):
            conflict = True
        else:
            conflict = len({r["response_signature"] for r in group}) > 1
        by_layer = defaultdict(list)
        for row in group:
            by_layer[row["layer"]].append(row)
            row.update(original_measurement_key=original, measurement_key_v2=key, source_aliases=all_aliases)
        for layer, rows in by_layer.items():
            keep = min(rows, key=lambda r: (not r["qc_qualified_before_reconciliation"], bool(r["aggregate_scope_status"]),
                                           bool(r["source_alias_of"]), r["id"]))
            if len(rows) > 1 or conflict:
                relations.append({"layer": layer, "original_key": original, "measurement_key_v2": key,
                                  "kept": None if conflict else keep["id"], "members": sorted(r["id"] for r in rows),
                                  "removed_ids": [] if conflict else sorted(r["id"] for r in rows if r is not keep),
                                  "reason": "unresolved_response_conflict" if conflict else "same_original_measurement",
                                  "signatures": sorted({r["response_signature"] for r in rows})})
            for row in rows:
                if conflict:
                    disposition = "conflict"
                elif row is not keep:
                    disposition = "duplicate"
                elif not row["qc_qualified_before_reconciliation"] or row["aggregate_scope_status"]:
                    checks = {r["status"] for r in row["checks"].values()}
                    if (row["possible_measurement_alias"] or "unresolved_cross_database" in row["scope_status"]):
                        disposition = "conflict"
                    elif row["scope_status"].startswith("mirrors_"):
                        disposition = "duplicate"
                    elif "fail" in checks or row["tier"] == "formula_only":
                        disposition = "rejected"
                    else:
                        disposition = "hold"
                else:
                    disposition = "qualified"
                row["disposition"] = disposition
    return relations



def frozen_mirror_relations(records, relations, frozen_path):
    by_source = {dump(r["source"]): r for r in records if r["source"].get("aid")}
    by_id = {r["id"]: r for r in records}
    covered = {key for relation in relations for key in relation["removed_ids"]}
    for entry in jsonl(frozen_path):
        if entry["reason"] == "byte_identical_primary_asset":
            relations.append({**entry, "removed_ids": [], "accounting": "source_asset_level"})
            continue
        if "mirror_sources" not in entry or entry["kept"] not in by_id:
            continue
        kept = by_id[entry["kept"]]
        removed = []
        for source in entry["mirror_sources"]:
            brief = {k: source[k] for k in ("doi", "assay_id", "aid", "sid", "record_id", "locator", "verified")
                     if k in source}
            mirror = by_source.get(dump(brief))
            if mirror is None or mirror["disposition"] != "duplicate":
                continue
            kept["source_aliases"] = sorted(set(kept["source_aliases"] + mirror["source_aliases"]))
            mirror["frozen_mirror_primary_id"] = kept["id"]
            if mirror["id"] not in covered:
                removed.append(mirror["id"])
                covered.add(mirror["id"])
        if removed:
            relations.append({"reason": entry["reason"], "original_key": kept["original_measurement_key"],
                              "measurement_key_v2": kept["measurement_key_v2"], "layer": kept["layer"],
                              "kept": kept["id"], "members": [kept["id"], *sorted(removed)],
                              "removed_ids": sorted(removed), "evidence": str(frozen_path)})
    missing = {r["id"] for r in records if r["disposition"] == "duplicate"} - covered
    if missing:
        raise ValueError(f"Duplicate dispositions lack a measured alias relation: {sorted(missing)}")

def d4_panels(records, frozen_conditions):
    groups = {}
    for row in records:
        if row["layer"] != "D4":
            continue
        if not row["panel_key"]:
            continue
        key = row["panel_key"]
        group = groups.setdefault(key, {"panel_key": key, "input_key": row["panel_input_key"], "rows": [],
                                        "endpoints": set()})
        if row["disposition"] == "qualified":
            group["endpoints"].add(row["endpoint_gene"])
        group["rows"].append(row)
    for key, group in sorted(groups.items()):
        eligible = len(group["endpoints"]) >= 5
        before = [r["id"] for r in group["rows"] if r["disposition"] == "qualified"]
        for row in group["rows"]:
            if row["disposition"] == "qualified" and not eligible:
                row["disposition"] = "hold"
                row["aggregate_scope_status"] = "d4_fewer_than_five_independent_immune_endpoints"
        yield {"panel_key": key, "input_key": group["input_key"], "min_endpoints": 5,
               "qualified": eligible, "endpoints": sorted(group["endpoints"]),
               "unique_qualified_endpoints": len(group["endpoints"]), "candidate_rows": len(group["rows"]),
               "pre_panel_qualified_row_ids": before, "qualified_row_ids": before if eligible else [],
               "frozen_prescreen": frozen_conditions.get(group["input_key"])}
    represented = {g["input_key"] for g in groups.values()}
    for input_key in sorted(frozen_conditions.keys() - represented):
        yield {"panel_key": None, "input_key": input_key, "min_endpoints": 5, "qualified": False,
               "endpoints": [], "unique_qualified_endpoints": 0, "candidate_rows": 0,
               "pre_panel_qualified_row_ids": [], "qualified_row_ids": [],
               "frozen_prescreen": frozen_conditions[input_key]}


def qualified_row(row, qc, members, actual_circles, record):
    references = qc["member_references"]
    source_links = {link["id"]: link for link in row.get("single_links", []) if link.get("id")}
    single_resources = []
    for member in members:
        ref = references.get(member["id"], {})
        selected = [ref[k] for k in ("evidence", "lower", "upper") if k in ref] + ref.get("anchors", [])
        single_resources.extend({
            "member_key": member["stable_key"], "member_id": member["id"], "id": point["id"],
            "original_id": source_links.get(point["id"], {}).get("original_id"),
            "dose_uM": point["dose_uM"], "reference_arm_id": point["normalized"].get("reference_id"),
        } for point in selected)
    tier = tier_label(qc)
    exact = tier in EXACT_TIERS and qc["b1_available"] and qc["residual_available"]
    normalized = qc["normalization"] or {}
    e = row["endpoint"]
    return {**row, "schema_version": SCHEMA_VERSION, "schema": SCHEMA, "qc_profile": PROFILE,
            "qc_version": QC_VERSION, "qc": qc, "members": members, "member_count": len(members),
            "has_chem": qc["has_chem"],
            "member_order": [m["stable_key"] for m in members], "qc_normalized": normalized,
            "original_measurement_key": record["original_measurement_key"], "source_aliases": record["source_aliases"],
            "measurement_key_v2": record["measurement_key_v2"],
            "resources": {"source": source_brief(row), "candidate_input_line": record["input_line"],
                          "candidate_input_path": record["input_path"], "single_measurements": single_resources,
                          "comparison_arm_id": row["reading"].get("comparator_arm_id") or normalized.get("reference_id"),
                          "treatment_arm_id": row.get("arm") or row.get("arm_id")},
            "p9_axis": e["axis"] if e.get("axis") in AXES else None,
            "auxiliary_endpoint": (e.get("canonical_endpoint") or e.get("id")) if e.get("axis") not in AXES else None,
            "neighbors": qc["checks"]["QC-1"]["evidence"][0]["neighbors"] if row["layer"] == "D1" else [],
            "circles": actual_circles, "tier": tier, "panel_key": record["panel_key"],
            "member_references": references, "B1_eligible": bool(exact),
            "B1": qc["b1"] if exact else None, "exact_residual_eligible": bool(exact),
            "exact_residual": qc["residual_label"] if exact else None,
            "combination_loss_eligible": row["layer"] == "D3",
            "modalities": {"chem_only": all(m["has_chem"] for m in members),
                           "bio_assisted": bool(references), "has_chem": qc["has_chem"]}}


def legacy_results(local):
    results = {}
    for path in (local / "qc_ledger.jsonl", local.parent / "public_qc_ledger.jsonl"):
        for row in jsonl(path):
            if row["id"] in results:
                raise ValueError(f"Legacy candidate ID collision: {row['id']}")
            results[row["id"]] = row["qualified"]
    return results


def layer_summary(records):
    rows = []
    for layer in LAYERS:
        items = [r for r in records if r["layer"] == layer]
        dispositions = Counter(r["disposition"] for r in items)
        rows.append({"layer": layer, "input_candidates": len(items), "frozen_candidates": sum(
                    r["legacy_qualified"] is not None for r in items),
                    "incremental_candidates": sum(r["legacy_qualified"] is None for r in items),
                    "with_patch": sum(bool(r["evidence_patch"]) for r in items),
                    "legacy_qc_qualified": sum(r["legacy_qualified"] is True for r in items),
                    "calibrated_qc_before_reconciliation": sum(r["qc_qualified_before_reconciliation"] for r in items),
                    **{k: dispositions[k] for k in ("qualified", "duplicate", "hold", "conflict", "rejected")},
                    "effect_categories": dict(sorted(Counter(r["potency_category"] for r in items
                        if r["disposition"] == "qualified" and r["layer"] in {"D1", "D2"}).items())),
                    "by_source": dict(sorted(Counter(r["origin"] for r in items).items())),
                    "source_dispositions": {origin: dict(sorted(Counter(r["disposition"] for r in items
                        if r["origin"] == origin).items())) for origin in sorted({r["origin"] for r in items})},
                    "raw_qc_status": {check: dict(sorted(Counter(r["checks"][check]["status"]
                        for r in items).items())) for check in ("QC-1", "QC-2", "QC-3", "QC-4", "QC-5", "QC-6")},
                    "transitions": dict(sorted(Counter(
                        f"{'new' if r['legacy_qualified'] is None else 'v1_qualified' if r['legacy_qualified'] else 'v1_withheld'}"
                        f"->{r['disposition']}" for r in items).items())),
                    "tier_pre_reconciliation": dict(sorted(Counter(r["tier"] for r in items).items())),
                    "tier_final_qualified": dict(sorted(Counter(r["tier"] for r in items
                        if r["disposition"] == "qualified").items()))})
    return rows


def source_completeness(intake, coverage_path, records):
    evidence = load(coverage_path)
    d1 = Counter(r["disposition"] for r in records
                 if r["layer"] == "D1" and r["scope_status"] == "unresolved_measured_endpoint")
    complete_pages = sum(v["verified_complete"] is True for v in evidence["chembl_activity_coverage"].values())
    return {"disposition_source": str(coverage_path),
            "source_intake_version": intake["source_version"],
            "counts_are": "verified_lower_bounds",
            "coverage_complete": False,
            "qualified_source_verification": "QC-6 passed for every exported row",
            "chembl_retrieval": {"complete_target_pages": complete_pages,
                                 "targets_with_activity_pages": len(evidence["chembl_activity_coverage"]),
                                 "same_release": evidence["same_release"]},
            "unmapped_d1_readouts_by_disposition": dict(sorted(d1.items())),
            "unmapped_d1_policy": "A target search hit supplies provenance only. A D1 P9 axis requires a verified actual readout.",
            "frozen_seed_structure_coverage": evidence["seeds_by_coverage"],
            "literature_dispositions": evidence["literature_review_counts"],
            "known_gaps": ["Four seeds lack frozen ChEMBL similarity pages.",
                           "Some original publication panels, arm doses or references remain unavailable or unresolved.",
                           "Strongly clipped PBMC colour cells lack recoverable continuous means.",
                           "A successful target query need not establish an actual P9 readout."]}


def training_decision(qualified, records, run_id, seeds, intake, coverage):
    gate3 = gate_three(qualified["D3"])
    families, roles = family_and_roles(qualified, seeds, gate3["rows"])
    completeness = source_completeness(intake, coverage, records)
    completeness["qualified_gate3_rows"] = len(gate3["rows"])
    gate3["candidate_d3_tier_counts"] = dict(sorted(Counter(r["tier"] for r in records if r["layer"] == "D3").items()))
    gate3["qualified_rows_excluded"] = len(qualified["D3"]) - len(gate3["rows"])
    gate3["source_completeness"] = completeness

    # Coverage describes observed scope. A sufficient verified lower bound need not wait
    # for every possible study, but a trainable dataset also needs stage inputs and roles.
    d1_ids = sorted(r["id"] for r in qualified["D1"] if r["p9_axis"] and r["members"][0]["has_chem"])
    d2_ids = sorted(r["id"] for r in qualified["D2"] if r["p9_axis"])
    d4_ids = sorted(r["id"] for r in qualified["D4"])
    d3_ids = sorted(r["id"] for r in qualified["D3"] if r["p9_axis"])
    pair_ids = [r["seed_id"] for r in roles if r["pair_eval_core"]]
    anchor_ids = [r["seed_id"] for r in roles if r["anchor_predict_core"]]
    gate3_ids = {r["id"] for r in gate3["rows"]}
    pair_eval_d3 = sorted(gate3_ids.intersection(d3_ids).intersection(
        row_id for role in roles if role["pair_eval_core"] for row_id in role["participating_d3_row_ids"]))
    family_passing = {row_id for family in families if family["gate1"] for row_id in family["d1_record_ids"]}
    b1_ids = sorted(r["id"] for r in qualified["D3"] if r["B1_eligible"])
    residual_ids = sorted(r["id"] for r in qualified["D3"] if r["exact_residual_eligible"])
    stages = {"stage_a_measured_p9_singles": bool(d1_ids or d2_ids),
              "stage_b_qualified_panels": bool(d4_ids),
              "stage_c_measured_p9_combinations": bool(d3_ids),
              "stage_c_pair_eval_core_combinations": bool(pair_eval_d3)}
    failures = [f"gate3:{name}" for name, gap in gate3["difference_to_threshold"].items() if gap]
    failures.extend(f"input:{name}" for name, present in stages.items() if not present)
    allowed = not failures
    return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "qc_profile": PROFILE, "qc_version": QC_VERSION,
            "run_id": run_id, "source_intake_version": intake["source_version"],
            "thresholds": {"gate1": {**FAMILY_LIMITS, "negative_fraction": [.10, .90], "pAct_sd": .35},
                           "gate2": ROLE_LIMITS, "gate3": COMBINATION_LIMITS},
            "gate1": {"families": families, "families_passed": [r["family"] for r in families if r["gate1"]],
                      "sample_sd_method": "statistics.stdev, n-1; uncensored quantitative pAct only",
                      "proportion_policy": "inclusive 0.10 to 0.90 for every assignment of unknown source labels",
                      "unknown_label_policy": "No inferred weak label from an arbitrary potency, zero response or missing comment."},
            "gate2": {"seed_denominator": len(seeds), "roles_path": "seed_roles_v2.json",
                      "pair_eval_core_ids": pair_ids, "anchor_predict_core_ids": anchor_ids,
                      "pair_eval_core_denominator": len(seeds), "anchor_predict_core_denominator": len(seeds),
                      "zero_d3_extrapolation_ids": [r["seed_id"] for r in roles if r["zero_d3_extrapolation"]]},
            "gate3": gate3, "thresholds_met_on_verified_lower_bound": gate3["reaches_threshold"],
            "task_execution_evidence": {"all_declared_candidates_processed": True,
                                        "all_declared_overlays_applied": True,
                                        "offline_verification_entry": "verify-v2"},
            "training_permitted": allowed, "stop_reason": failures[0] if failures else None,
            "stop_reasons": failures, "b002_training_inputs_available": all(stages.values()),
            "b002_input_status": stages, "counts_are": completeness["counts_are"],
            "qualified_paths": QUALIFIED, "fingerprint_manifest": MANIFEST,
            "load_entry": "monomer_pair_synergy.calibrated_audit.load_training_input(audit_dir)",
            "role_path": "seed_roles_v2.json", "analog_path": "analog_coverage_v2.json",
            "denominators": {"B1_row_ids": b1_ids, "exact_residual_row_ids": residual_ids,
                             "stage_a_d1_p9_row_ids": d1_ids, "stage_a_d1_family_gate1_row_ids": sorted(set(d1_ids) & family_passing),
                             "stage_a_d2_p9_row_ids": d2_ids,
                             "stage_b_d4_row_ids": d4_ids, "stage_c_d3_p9_row_ids": d3_ids,
                             "stage_c_pair_eval_row_ids": pair_eval_d3,
                             "stage_c_all_d3_combination_loss_row_ids": sorted(gate3_ids)}}, families, roles


def assemble(root, source_manifest, output, *, provenance=None):
    intake, paths, patch_path, local, coverage, inputs = provenance or declared_inputs(root, source_manifest)
    run_id = intake["run_id"]
    patches = read_patches(patch_path)
    seeds, catalog, molecules = material_catalog(intake, local)
    seed_structures = {s["seed_id"]: s for s in seeds if s["smiles"] and s["inchikey"]}
    prior = legacy_results(local)
    records, ids, used = [], {}, set()
    for path in paths:
        for line, candidate in enumerate(jsonl(path), 1):
            key = candidate["id"]
            if key in ids:
                raise ValueError(f"Candidate ID collision: {key}")
            patch = patches.get(key)
            if patch:
                used.add(key)
            row, qc, members, rings, scope = prepare(candidate, patch, catalog, molecules, seed_structures)
            item = compact_record(row, qc, members, rings, scope, path, line, prior.get(key), patch)
            ids[key] = item
            records.append(item)
    if used != patches.keys() or prior.keys() - ids.keys():
        raise ValueError("At least one approved overlay or legacy QC entry lacks a candidate")
    relations = reconcile_records(records)
    frozen_mirror_relations(records, relations, local.parent / "dedup_relations.jsonl")
    write_lines(output / "dedup_relations_v2.jsonl", relations)
    frozen_conditions = {r["input_key"]: r for r in jsonl(local / "d4_conditions.jsonl")}
    write_lines(output / "d4_conditions_v2.jsonl", d4_panels(records, frozen_conditions))
    write_lines(output / "qc_ledger_v2.jsonl", records)
    write_lines(output / "excluded_records_v2.jsonl", (
        {k: v for k, v in r.items() if k in {"id", "layer", "input_path", "input_line", "source", "tier",
            "original_measurement_key", "measurement_key_v2", "scope_status", "aggregate_scope_status",
            "disposition", "checks", "possible_measurement_alias", "source_alias_of", "frozen_mirror_primary_id"}}
        for r in records if r["disposition"] != "qualified"))

    # Export unabridged provenance from the known candidate offsets. Retain only the
    # lightweight projection needed for gate statistics in memory.
    qualified = {layer: [] for layer in LAYERS}
    qualified_paths = {record["input_path"] for record in records if record["disposition"] == "qualified"}
    with ExitStack() as stack:
        streams = {layer: stack.enter_context((output / file_name).open("w", encoding="utf-8"))
                   for layer, file_name in QUALIFIED.items()}
        for path in paths:
            if str(path) not in qualified_paths:
                continue
            for candidate in jsonl(path):
                record = ids[candidate["id"]]
                if record["disposition"] != "qualified":
                    continue
                row, qc, members, rings, scope = prepare(candidate, patches.get(candidate["id"]),
                                                         catalog, molecules, seed_structures)
                if not qc["qualified"] or scope:
                    raise ValueError(f"Unqualified on export: {candidate['id']}")
                full = qualified_row(row, qc, members, rings, record)
                layer = full["layer"]
                streams[layer].write(dump(full) + "\n")
                compact = {k: full[k] for k in ("id", "layer", "B1_eligible", "exact_residual_eligible",
                    "p9_axis", "circles", "tier", "original_measurement_key", "measurement_key_v2",
                    "neighbors", "activity_outcome") if k in full}
                compact.update(members=[{k: m[k] for k in ("verified_parent_key", "stable_key", "has_chem", "dose_uM")}
                                        for m in members], endpoint={"axis": full["p9_axis"]},
                               qc={k: qc[k] for k in ("normalization", "censor_mask")},
                               condition=row["condition"], source=source_brief(row))
                qualified[layer].append(compact)
    decision, families, roles = training_decision(qualified, records, run_id, seeds, intake, coverage)
    save(output / DECISION, decision)
    save(output / "seed_roles_v2.json", {"schema": SCHEMA, "run_id": run_id, "roles": roles})
    analog_map = {}
    for row in qualified["D1"]:
        member = row["members"][0]
        key = member["verified_parent_key"]
        record = analog_map.setdefault(key, {"inchikey": key, "edges": row["neighbors"], "qualified_d1_ids": []})
        record["qualified_d1_ids"].append(row["id"])
    save(output / "analog_coverage_v2.json", {"schema": SCHEMA, "run_id": run_id, "families": families,
         "neighbor_rule": "Chiral Morgan-2/2048 >=0.40 or identical nonempty Murcko scaffold. "
                          "Only qualified D1 observations support family and seed counts; self edges are excluded.",
         "parents": [analog_map[k] for k in sorted(analog_map)],
         "potency_policy": decision["gate1"]["unknown_label_policy"]})
    summaries = layer_summary(records)
    write_table(output / "layer_summary_v2.tsv", summaries, tuple(summaries[0]))
    write_table(output / "audit_summary_v2.tsv", families, tuple(families[0]))
    code = unique_fingerprints([fingerprint(root / "scripts/monomer_pair_audit.py"), *(fingerprint(
        root / "src/monomer_pair_synergy" / name) for name in CODE_NAMES)])
    provenance_key = tagged("audit-provenance", inputs, code)
    canonical = root / "runs" / run_id / "audit"
    verify_entry = f"python3.12 -B scripts/monomer_pair_audit.py verify-v2 --output {canonical}"
    tester = root / ".agent-workflow/coding/runs" / run_id / "tasks/B001-T003/tester"
    purposes = {"audit_summary_v2.tsv": "Gate-one family denominators and dynamic range",
                "layer_summary_v2.tsv": "Candidate, quarantine, duplicate and final layer counts",
                DECISION: "Versioned gates, minimum denominators, B002 masks and fit permission"}
    save(output / "candidate_publication.json", {"published": False,
         "entries": [{"source_run": run_id, "source_file": str(canonical / name),
                      "sha256": sha(output / name), "audit_manifest": str(canonical / MANIFEST),
                      "code_fingerprints": code,
                      "source_manifest": fingerprint(source_manifest), "provenance_key": provenance_key,
                      "proposed_result": str(root / "results/核心单体药对显式通路瓶颈实训" / name),
                      "publication_state": "candidate_pending_independent_acceptance",
                      "use": purposes[name], "verify": verify_entry, "acceptance_record_directory": str(tester)}
                     for name in PUBLICATION],
         "retention": "Preserve raw data, evidence patches, source dispositions, QC and gate denominators, "
                      "replay evidence and unpublished candidates in their existing locations."})
    manifest = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "run_id": run_id, "qc_profile": PROFILE,
                "qc_version": QC_VERSION, "source_manifest": fingerprint(source_manifest), "provenance_key": provenance_key,
                "environment": {"python": platform.python_version(), "rdkit": rdBase.rdkitVersion},
                "parameters": {"thresholds": decision["thresholds"], "d4_independent_endpoints": 5,
                               "fingerprint": FINGERPRINT_PARAMETERS, "p9_axes": list(AXES)},
                "code": code, "inputs": inputs, "outputs": {name: sha(output / name) for name in OUTPUTS}}
    save(output / MANIFEST, manifest)
    return {"run_id": run_id, "records": len(records), "qualified": {k: len(v) for k, v in qualified.items()},
            "gate3": {k: decision["gate3"][k] for k in COMBINATION_LIMITS},
            "training_permitted": decision["training_permitted"], "stop_reasons": decision["stop_reasons"]}


def build(root, output, source_manifest):
    provenance = declared_inputs(root, source_manifest)
    run_id = provenance[0]["run_id"]
    target = root / "runs" / run_id / "audit"
    if output != target:
        raise ValueError(f"Build writes only to the designated calibrated audit root: {target}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".v2-stage-") as tmp:
        stage = Path(tmp)
        summary = assemble(root, source_manifest, stage, provenance=provenance)
        for name in (*OUTPUTS, MANIFEST):
            os.replace(stage / name, output / name)
    return summary


def checked_manifest(output):
    manifest = load(output / MANIFEST)
    if (manifest.get("schema"), manifest.get("schema_version"), manifest.get("qc_profile"),
            manifest.get("qc_version")) != (SCHEMA, SCHEMA_VERSION, PROFILE, QC_VERSION):
        raise ValueError("Calibrated manifest schema/profile mismatch")
    if set(manifest["outputs"]) != set(OUTPUTS):
        raise ValueError("Calibrated output fingerprint inventory mismatch")
    for name, expected in manifest["outputs"].items():
        if sha(output / name) != expected:
            raise ValueError(f"Output fingerprint mismatch: {name}")
    return manifest


def verify(root, output):
    manifest = checked_manifest(output)
    verify_fingerprints(manifest["inputs"] + manifest["code"] + [manifest["source_manifest"]])
    source_manifest = Path(manifest["source_manifest"]["path"])
    # Rebuild from anchored sources even when a copied decision and its output digest
    # have both been changed. No output from the verifier is installed in the audit.
    with TemporaryDirectory(prefix="monomer-audit-v2-verify-") as tmp:
        replay = Path(tmp)
        result = assemble(root, source_manifest, replay)
        if load(replay / MANIFEST) != manifest:
            raise ValueError("Calibrated audit fingerprint inventory or gate decision diverged on replay")
    return {**result, "offline_replay": "verified"}


class CalibratedTrainingInput:
    """Fingerprint-checked audit contract with a streaming row reader per layer."""

    def __init__(self, directory, decision, manifest, roles, analogs):
        self.directory = directory
        self.decision = decision
        self.manifest = manifest
        self.roles = roles
        self.analogs = analogs

    def rows(self, layer):
        if layer not in QUALIFIED:
            raise ValueError(f"Unknown qualified layer: {layer}")
        for row in jsonl(self.directory / QUALIFIED[layer]):
            if (row["layer"] != layer or row["schema"] != SCHEMA or row["qc_profile"] != PROFILE
                    or not row["qc"]["qualified"]):
                raise ValueError(f"Invalid calibrated observation: {row.get('id')}")
            if row["tier"] == "C" and (row["B1_eligible"] or row["exact_residual_eligible"]):
                raise ValueError(f"Tier-C in an exact denominator: {row['id']}")
            yield row


def load_training_input(audit_dir):
    """Read v2 denominators and roles without loading the frozen v1 model adapter."""
    output = Path(audit_dir).resolve()
    manifest = checked_manifest(output)
    decision = load(output / DECISION)
    roles = load(output / "seed_roles_v2.json")
    analogs = load(output / "analog_coverage_v2.json")
    if any(item.get("schema") != SCHEMA or item.get("run_id") != manifest["run_id"]
           for item in (decision, roles, analogs)) or decision["qualified_paths"] != QUALIFIED:
        raise ValueError("Calibrated decision, roles and manifest disagree")
    if decision["qc_profile"] != PROFILE or decision["qc_version"] != QC_VERSION:
        raise ValueError("Calibrated decision QC version mismatch")
    return CalibratedTrainingInput(output, decision, manifest, roles["roles"], analogs)
