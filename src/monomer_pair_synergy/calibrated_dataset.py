"""Versioned model inputs from the calibrated audit. No fitting happens here."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import math
import re

import numpy as np

from . import calibrated_audit as audit
from .calibrated_gates import EXACT_TIERS, TIERS, family_and_roles, gate_three
from .dataset import (
    LAYERS, P9, Dataset, FoldFeatures, Member, Observation, Reference, Scale, ScoreReference,
    _control_resources, _json, _known, _matched_values, _measurement_resources, _number, _sha,
)
from .identity import structure
from .qc_calibrated import _dose, _member_pairing, _neighbor, _normalize_response, _potency, _potency_normalization


DATA_VERSION = 2
INCHIKEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
PANEL_MIN_ENDPOINTS = 5
CONDITION_FIELDS = (*audit.CONTEXT_FIELDS, "batch")


@dataclass(frozen=True)
class CalibratedScale(Scale):
    censored_relation: str | None = None
    floored: bool = False

    @property
    def inverse_reason(self):
        if self.censored:
            return "potency_censored"
        return "epsilon_clipped_source" if self.floored else None

    def inverse(self, prediction):
        if self.inverse_reason or not _number(prediction):
            return None
        if self.method == "reported_log2fc":
            return prediction
        try:
            if self.method == "reported_lnfc":
                value = prediction * math.log(2)
            elif self.method == "reported_fold":
                value = 2.0 ** prediction
            elif self.method in {"raw_with_controls", "unsubtracted_basal"}:
                value = (self.vehicle or 0) + 2.0 ** prediction * self.denominator
            else:
                return super().inverse(prediction)
        except OverflowError:
            return None
        return value if math.isfinite(value) else None


@dataclass(frozen=True)
class BiologicalAnchor:
    member_key: str
    value: float | None
    resources: tuple
    observed_doses_uM: tuple
    treatment_dose_uM: float
    source_records: tuple
    tier: str

    @property
    def unavailable_reason(self):
        return "multiple_observed_anchor_doses_or_values" if self.value is None else None


@dataclass(frozen=True)
class CalibratedObservation(Observation):
    biological: tuple
    b1_target: float | None
    exact_residual: float | None
    bliss_target: float | None
    reference_reasons: dict

    @property
    def residual_target(self):
        return self.exact_residual


@dataclass(frozen=True)
class CalibratedDataset(Dataset):
    decision: dict
    roles: tuple
    analogs: dict
    denominators: dict

    def stage_ids(self, stage):
        """Return usable audited IDs. Fold membership is applied by the caller."""
        fields = {
            "A": ("stage_a_d1_p9_row_ids", "stage_a_d2_p9_row_ids"),
            "B": ("stage_b_d4_row_ids",),
            "C": ("stage_c_all_d3_combination_loss_row_ids",),
        }
        return tuple(rid for key in fields[stage] for rid in self.denominators[key]
                     if rid in self.observations)


@dataclass(frozen=True)
class CalibratedScoreReference(ScoreReference):
    bliss_unavailable: str | None
    residual_unavailable: str | None


def _require(predicate, message):
    if not predicate:
        raise ValueError(message)


def _same_float(left, right):
    return _number(left) and _number(right) and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _version(document):
    return tuple(document.get(k) for k in ("schema", "schema_version", "qc_profile", "qc_version"))


AUDIT_VERSION = (audit.SCHEMA, audit.SCHEMA_VERSION, audit.PROFILE, audit.QC_VERSION)


def _scale(row):
    reading = row["reading"]
    comparison = row["normalization"]
    method, potency, error = _potency(row)
    if method:
        result, error = _potency_normalization(row, method, potency, error)
    else:
        result, error = _normalize_response(reading, comparison)
    if result is None:
        raise ValueError(f"{row['id']}: {error}")
    _require(result == row["qc_normalized"] == row["qc"]["normalization"],
             f"{row['id']}: conflicting normalized audit values")
    _require(row["qc"]["potency_head"] is bool(method)
             and row["qc"]["censor_mask"] is bool(result.get("censor_mask")),
             f"{row['id']}: potency or censor route mismatch")
    raw, unit = reading.get("value"), reading.get("unit")
    if method:
        relation = result["pAct_relation"]
        target = result[{"=": "pAct", "<": "pAct_upper_bound", "<=": "pAct_upper_bound",
                         ">": "pAct_lower_bound", ">=": "pAct_lower_bound"}[relation]]
        return CalibratedScale(method, unit, raw, target, censored=result["censored"], censored_relation=relation)
    values = result["original_values"]
    blank = None if result["unsubtracted_basal"] else values["vehicle"]
    stimulus = values["stimulus_vehicle"]
    denominator = (stimulus - (blank or 0) if result["method"] in
                   {"blank_corrected_log2fc", "raw_with_controls", "unsubtracted_basal"} else None)
    return CalibratedScale(result["method"], unit, raw, result["log2fc"], blank, denominator,
                 result.get("epsilon"), ratio=result["R"], floored=result["floored"])


def _members(row, scale, structures):
    rid, layer = row["id"], row["layer"]
    qc, materials = row["qc"], row["members"]
    arities = {"D1": {1}, "D2": {1}, "D3": {2, 3}}
    count = len(materials)
    _require(count in arities.get(layer, range(2, count + 1)) and count == row["member_count"]
             and count == len(qc["dose_uM"]), f"{rid}: invalid arity or dose vector")
    has_chem = [m["has_chem"] for m in materials]
    _require(has_chem == row["has_chem"] == qc["has_chem"]
             and all(type(flag) is bool for flag in has_chem)
             and row["member_order"] == [m["stable_key"] for m in materials],
             f"{rid}: inconsistent audited chemical route or member order")
    roster = []
    for material, audited_dose in zip(materials, qc["dose_uM"], strict=True):
        mid, key = material["id"], material["stable_key"]
        parent = material["verified_parent_key"]
        _require(isinstance(mid, str) and _known(mid) and isinstance(key, str)
                 and ((isinstance(parent, str) and INCHIKEY.fullmatch(parent)
                       and key == parent == material["inchikey"])
                      or (layer == "D4" and not material["has_chem"] and not parent
                          and key == f"bio:{row['condition']['study']}:{mid}")),
                 f"{rid}: unresolved member identity {mid}")
        if parent:
            smiles = material.get("smiles")
            bits = material.get("fingerprint_on_bits")
            _require(isinstance(smiles, str) and smiles, f"{rid}: missing parent structure for {mid}")
            if smiles not in structures:
                structures[smiles] = structure(smiles)
            molecular = structures[smiles]
            _require(molecular["inchikey"] == parent and
                     (bits is None or set(molecular["fingerprint_on_bits"]) == set(bits)),
                     f"{rid}: parent structure or fingerprint mismatch for {mid}")
        _require(not (material["has_chem"] and (layer == "D4" or not parent))
                 and not (layer == "D1" and not material["has_chem"]), f"{rid}: invalid chemical route")
        if scale.method in {"assay_potency", "assay_inactive"}:
            _require(audited_dose is None and material["dose_uM"] is None,
                     f"{rid}: curve potency has an unexpected fixed dose")
            dose = 0.0  # Dose-free potency head reads the chemical state before dose modulation.
        else:
            recomputed = _dose(material["dose"], material)
            _require(recomputed and recomputed == audited_dose
                     and _same_float(recomputed["uM"], material["dose_uM"]),
                     f"{rid}: canonical dose or dose unit mismatch for {mid}")
            dose = recomputed["uM"]
        roster.append(Member(mid, key, dose, material["has_chem"], material))
    _require(len({m.key for m in roster}) == count and len({m.id for m in roster}) == count,
             f"{rid}: duplicated member keys")
    return tuple(sorted(roster, key=lambda m: m.key))


def _keys(values, label):
    _require(isinstance(values, (tuple, list)) and all(isinstance(v, str) and _known(v) for v in values),
             f"{label}: invalid resource or record IDs")
    _require(len(set(values)) == len(values), f"{label}: duplicated IDs")
    return set(values)


def _references(row, members):
    rid, layer = row["id"], row["layer"]
    audited, qc = row["member_references"], row["qc"]
    raw_links = {link["id"]: link for link in row.get("single_links", ()) if link.get("id")}
    resource_rows = row["resources"]["single_measurements"]
    fixed = {m["id"]: q for m, q in zip(row["members"], qc["dose_uM"], strict=True)}
    _require(audited == qc["member_references"], f"{rid}: conflicting reference tables")
    _require(len(raw_links) == sum(bool(link.get("id")) for link in row.get("single_links", ())),
             f"{rid}: duplicate single measurement ID")
    if layer in {"D1", "D2"}:
        _require(not audited and not resource_rows and row["tier"] == "not_applicable",
                 f"{rid}: unexpected combination references")
        return (), (), None
    replayed = {member.id: _member_pairing(row, member.material, fixed[member.id], row["qc_normalized"])
                for member in members}
    _require(replayed == audited, f"{rid}: matched single reference or dose does not reproduce")
    tiers = {r["tier"] for r in audited.values()}
    combined_tier = next((tier for tier in ("same_experiment_diff_dose", "interpolated_dose", "exact_dose")
                          if tier in tiers), None)
    _require("unresolved" not in tiers and combined_tier == qc["pair_tier"]
             and row["tier"] == TIERS.get(combined_tier)
             and (layer != "D4" or row["tier"] == "A"), f"{rid}: incompatible matched reference tier")
    anchors, exact_refs, expected_resources = [], [], []
    for member in members:
        ref = audited[member.id]
        tier = ref["tier"]
        points = [ref[k] for k in ("evidence", "lower", "upper") if k in ref] + ref.get("anchors", [])
        point_keys = set()
        for point in points:
            link = raw_links[point["id"]]
            _require(all(not (row["condition"].get(field) and link["condition"].get(field))
                         or row["condition"][field] == link["condition"][field]
                         for field in ("batch", "species")),
                     f"{rid}: contradictory single reference batch or species")
            reference_arm = point["normalized"].get("reference_id")
            point_keys.update(_measurement_resources(link) | _control_resources(link, link["condition"]))
            if _known(reference_arm):
                point_keys.add(("control_arm", link["condition"]["study"], link["condition"]["experiment"],
                                reference_arm))
            expected_resources.append((member.key, member.id, point["id"], link.get("original_id"),
                                       point["dose_uM"], reference_arm))
        source_ids = tuple(point["id"] for point in points)
        resources = tuple(sorted(point_keys))
        if tier == "same_experiment_diff_dose":
            # Several admissible same-condition concentrations have no unique panel value.
            value = points[0]["value"] if len({(p["dose_uM"], p["value"]) for p in points}) == 1 else None
        else:
            value = ref["value"]
            # Use the audited log2-scale interpolation only when both bracket
            # readings are bounded native inhibition percentages.
            bounded_percent = all(
                point["normalized"]["method"] == "inhibition_percent" and 0 <= point["normalized"]["R"] <= 1
                for point in points
            )
            inhibition = (1 - math.exp2(value) if tier == "interpolated_dose"
                          else 1 - points[0]["normalized"]["R"]) if bounded_percent else None
            exact_refs.append(Reference(member.key, tier, value, inhibition, resources, source_ids))
        anchors.append(BiologicalAnchor(member.key, value, resources, tuple(p["dose_uM"] for p in points),
                                        member.dose_uM, source_ids, tier))
    columns = ("member_key", "member_id", "id", "original_id", "dose_uM", "reference_arm_id")
    actual_resources = [tuple(item[k] for k in columns) for item in resource_rows]
    _require(Counter(actual_resources) == Counter(expected_resources), f"{rid}: inconsistent reference resource keys")
    exact = tuple(exact_refs) if row["tier"] in EXACT_TIERS else ()
    return tuple(anchors), exact, combined_tier


def _panel_resources(row, members, scale):
    rid, condition, layer = row["id"], row["condition"], row["layer"]
    resource = row["resources"]
    _require(_known(row.get("original_measurement_key")) and _known(row.get("measurement_key_v2"))
             and _known(condition.get("study")) and _known(condition.get("experiment")),
             f"{rid}: missing original measurement or research coordinates")
    for field in ("source_keys", "source_aliases", "reference_arms"):
        if row.get(field) is not None:
            _keys(row[field], f"{rid} {field}")
    _require(not condition.get("conflicting_source_conditions"),
             f"{rid}: conflicting experimental conditions")
    comparison = row["reading"].get("comparator_arm_id") or row["qc_normalized"].get("reference_id")
    _require(comparison == resource["comparison_arm_id"]
             and resource["treatment_arm_id"] == (row.get("arm") or row.get("arm_id"))
             and resource["source"] == audit.source_brief(row)
             and type(resource["candidate_input_line"]) is int and resource["candidate_input_line"] > 0
             and isinstance(resource["candidate_input_path"], str) and resource["candidate_input_path"],
             f"{rid}: inconsistent source, treatment, or control resource keys")
    resource_keys = _measurement_resources(row) | _control_resources(row, condition)
    resource_keys.add(("canonical_measurement", row["measurement_key_v2"]))
    if _known(comparison):
        resource_keys.add(("control_arm", condition["study"], condition["experiment"], comparison))
    token = condition.get("input_key") or row.get("treatment_arm") or resource["treatment_arm_id"]
    panel_id = audit.panel_key(row, row["members"]) if layer == "D4" and token else None
    _require(row["panel_key"] == panel_id and (layer != "D4" or panel_id),
             f"{rid}: panel identity mismatch")
    design = _json([condition.get(field) for field in CONDITION_FIELDS])
    doses = tuple((m.key, m.dose_uM) for m in members)
    physical = (design, doses, _json(token or rid), "curve" if scale.method.startswith("assay_") else "fixed")
    if token:
        resource_keys.add(("panel", _json(physical)))
    return (layer, *physical), resource_keys


def _row(row, allowed_b1, allowed_residual, structures):
    rid, layer, qc = row["id"], row["layer"], row["qc"]
    _require(_version(row) == AUDIT_VERSION and qc["id"] == rid and qc["layer"] == layer
             and (qc["qc_profile"], qc["qc_version"]) == AUDIT_VERSION[-2:]
             and qc["qualified"] is True and all(qc["checks"][f"QC-{i}"]["status"] in
                                                 {"pass", "not_applicable"} for i in range(1, 7)),
             f"{rid}: row and QC ledger disagree")
    scale = _scale(row)
    members = _members(row, scale, structures)
    panel, resources = _panel_resources(row, members, scale)
    bio, refs, tier = _references(row, members)
    resources.update(resource for anchor in bio for resource in anchor.resources)
    audited_exact = tier in {"exact_dose", "interpolated_dose"}
    _require(qc["b1_available"] is audited_exact and qc["residual_available"] is audited_exact
             and row["B1_eligible"] is audited_exact and row["exact_residual_eligible"] is audited_exact,
             f"{rid}: flags contradict reference tier")
    total = sum(ref.value for ref in refs) if audited_exact else None
    residual = scale.value - total if audited_exact else None
    for field, raw, expected in (("B1", row["B1"], total), ("QC B1", qc["b1"], total),
                                 ("exact residual", row["exact_residual"], residual),
                                 ("QC residual", qc["residual_label"], residual)):
        _require(raw is None if expected is None else _same_float(raw, expected), f"{rid}: invalid {field}")
    _require(row["combination_loss_eligible"] is (layer == "D3"), f"{rid}: invalid combination loss route")
    _require(row["modalities"] == {"chem_only": all(m.chemical_allowed for m in members),
                                  "bio_assisted": bool(bio), "has_chem": row["has_chem"]},
             f"{rid}: invalid modality flags")
    b1 = row["B1"] if allowed_b1 else None
    exact = row["exact_residual"] if allowed_residual else None
    if b1 is None:
        bliss, bliss_reason = None, "B1_reference_unavailable"
    elif scale.method != "inhibition_percent" or not 0 <= scale.ratio <= 1 or any(
            ref.inhibition is None for ref in refs):
        bliss, bliss_reason = None, "requires_bounded_same_dose_inhibition_percent"
    else:
        bliss, bliss_reason = 1 - math.prod(1 - ref.inhibition for ref in refs), None
    reason = "tier_c_different_dose" if row["tier"] == "C" else "no_qc_matched_references"
    reasons = {"b1": reason if b1 is None else None, "residual": reason if exact is None else None,
               "bliss": bliss_reason}
    endpoint = row["endpoint"]
    axis = endpoint.get("axis") if endpoint.get("axis") in P9 else None
    target = endpoint.get("canonical_endpoint") or endpoint.get("name") or endpoint.get("id")
    _require(axis == row["p9_axis"] and isinstance(target, str) and _known(target)
             and row["auxiliary_endpoint"] == ((endpoint.get("canonical_endpoint") or endpoint.get("id"))
                                                if not axis else None)
             and (layer != "D4" or (endpoint.get("immune_gene_or_protein") is True
                                    and endpoint.get("endpoint_identity", {}).get("status") == "confirmed")),
             f"{rid}: invalid endpoint identity or P9 mapping")
    context = row["condition"]
    batch = _json([context[k] for k in ("study", "experiment")] + [context.get("batch"), context.get("plate")])
    return CalibratedObservation(rid, layer, row["original_measurement_key"], members, context["study"],
                                 context["experiment"], batch, axis, target, panel, scale, refs,
                                 tuple(sorted(resources)), row, bio, b1, exact, bliss, reasons)


def _audit_memberships(layers, decision, roles, analogs, panels):
    rows = {layer: {r["id"]: r for r in layers[layer]} for layer in LAYERS}
    roster = {role["seed_id"]: role for role in roles}
    _keys(list(roster), "seed roster")
    _require(len(roster) == len(roles) and all(type(r.get(flag)) is bool for r in roles for flag in
             ("pair_eval_core", "anchor_predict_core", "zero_d3_extrapolation", "family_gate1")),
             "invalid seed roles")
    gates = gate_three(layers["D3"])
    _require(len(gates["rows"]) == len(layers["D3"]), "qualified D3 records lack a unique eligible combination")
    thresholds = {"gate1": {**audit.FAMILY_LIMITS, "negative_fraction": [.10, .90], "pAct_sd": .35},
                  "gate2": audit.ROLE_LIMITS, "gate3": gates["thresholds"]}
    _require(all(_json(value) == _json(decision["gate3"].get(field)) for field, value in gates.items())
             and decision["thresholds"] == thresholds
             and decision["thresholds_met_on_verified_lower_bound"] is gates["reaches_threshold"],
             "calibrated gate3 records, counts, or thresholds disagree")
    families, derived_roles = family_and_roles(layers, roles, gates["rows"])
    _require(_json(derived_roles) == _json(roles) and families == decision["gate1"]["families"] == analogs["families"]
             and decision["gate1"]["families_passed"] == [f["family"] for f in families if f["gate1"]],
             "seed roles or family admission disagree with measured evidence")
    role_gate = decision["gate2"]
    _require(all(role_gate[field] == len(roles) for field in
                 ("seed_denominator", "pair_eval_core_denominator", "anchor_predict_core_denominator"))
             and all(_keys(role_gate[field + "_ids"], field) == {r["seed_id"] for r in roles if r[field]}
                     for field in ("pair_eval_core", "anchor_predict_core", "zero_d3_extrapolation")),
             "decision seed roles disagree with roster")
    parent_index = {}
    seed_structures = {sid: seed for sid, seed in roster.items() if seed["inchikey"] and seed["smiles"]}
    for rid, row in rows["D1"].items():
        parent = row["members"][0]["verified_parent_key"]
        if parent not in parent_index:
            edges = _neighbor(row["members"][0], seed_structures)
            parent_index[parent] = {"inchikey": parent, "edges": edges, "qualified_d1_ids": []}
        entry = parent_index[parent]
        entry["qualified_d1_ids"].append(rid)
        _require(entry["edges"] == row["neighbors"]
                 and row["neighbors"] == row["qc"]["checks"]["QC-1"]["evidence"][0]["neighbors"]
                 and bool(row["neighbors"]) and all(edge["seed_id"] in roster for edge in row["neighbors"]),
                 f"{rid}: neighbor evidence does not agree with its parent or QC")
    _require(analogs["parents"] == [parent_index[key] for key in sorted(parent_index)],
             "analog coverage does not match qualified D1 records")

    seed_keys = {r["inchikey"] for r in roles if r["inchikey"]}
    for row in layers["D3"]:
        _require(row["circles"] == audit.circles(row, seed_keys), f"{row['id']}: inconsistent D3 circle")
    panel_rows = defaultdict(list)
    for row in layers["D4"]:
        panel_rows[row["panel_key"]].append(row)
    panel_ids = set()
    for panel in panels:
        key = panel["panel_key"]
        ids = _keys(panel["qualified_row_ids"], "D4 qualified panel")
        _require(type(panel["qualified"]) is bool and panel["min_endpoints"] == PANEL_MIN_ENDPOINTS
                 and (not key or key not in panel_ids), "invalid or repeated D4 panel ledger entry")
        if key:
            panel_ids.add(key)
        grouped = panel_rows.get(key, ())
        _require(ids == {row["id"] for row in grouped}
                 and bool(ids) is panel["qualified"] and (
                     not ids or len(panel["endpoints"]) == len(set(panel["endpoints"]))
                     == panel["unique_qualified_endpoints"] >= PANEL_MIN_ENDPOINTS
                     and set(panel["endpoints"]) == {
                        row["endpoint"].get("canonical_endpoint") or row["endpoint"].get("name") for row in grouped
                     } and all(row["condition"]["input_key"] == panel["input_key"] for row in grouped)),
                 f"{key}: D4 panel does not match its measured independent endpoints")
    _require(panel_rows.keys() <= panel_ids, "qualified D4 rows missing from panel ledger")

    d1 = {rid for rid, row in rows["D1"].items() if row["p9_axis"] and row["members"][0]["has_chem"]}
    d2 = {rid for rid, row in rows["D2"].items() if row["p9_axis"]}
    d3 = {rid for rid, row in rows["D3"].items() if row["p9_axis"]}
    d4 = set(rows["D4"])
    all_d3 = {row["id"] for row in gates["rows"]}
    pair_eval = {rid for role in roles if role["pair_eval_core"] for rid in role["participating_d3_row_ids"]}
    expected = {
        "stage_a_d1_p9_row_ids": d1,
        "stage_a_d1_family_gate1_row_ids": d1 & {rid for family in families if family["gate1"]
                                               for rid in family["d1_record_ids"]},
        "stage_a_d2_p9_row_ids": d2,
        "stage_b_d4_row_ids": d4,
        "stage_c_d3_p9_row_ids": d3,
        "stage_c_pair_eval_row_ids": all_d3 & d3 & pair_eval,
        "stage_c_all_d3_combination_loss_row_ids": all_d3,
        "B1_row_ids": {r["id"] for r in layers["D3"] if r["B1_eligible"] is True},
        "exact_residual_row_ids": {r["id"] for r in layers["D3"] if r["exact_residual_eligible"] is True},
    }
    tables = decision["denominators"]
    _require(tables.keys() == expected.keys() and all(_keys(tables[key], key) == value
             for key, value in expected.items()), "calibrated stage or exact-reference whitelist disagrees with audit rows")
    stage_flags = {
        "stage_a_measured_p9_singles": bool(d1 or d2),
        "stage_b_qualified_panels": bool(d4),
        "stage_c_measured_p9_combinations": bool(d3),
        "stage_c_pair_eval_core_combinations": bool(expected["stage_c_pair_eval_row_ids"]),
    }
    stop = [f"gate3:{name}" for name, gap in gates["difference_to_threshold"].items() if gap]
    stop.extend(f"input:{name}" for name, present in stage_flags.items() if not present)
    _require(decision["b002_input_status"].keys() == stage_flags.keys()
             and all(decision["b002_input_status"][name] is flag for name, flag in stage_flags.items())
             and decision["b002_training_inputs_available"] is all(stage_flags.values())
             and decision["training_permitted"] is (not stop)
             and decision["stop_reasons"] == stop and decision["stop_reason"] == (stop[0] if stop else None),
             "calibrated boolean training gate or stopping reason disagrees with audited stage inputs")
    return tables


def adapt_calibrated(layers, decision, roles, analogs, panels, *, versions=None):
    """Validate already-resolved v2 structures, stages and QC. In-memory fixture entry."""
    _require(_version(decision) == AUDIT_VERSION and type(decision.get("training_permitted")) is bool
             and set(layers) == set(LAYERS) and analogs["schema"] == audit.SCHEMA
             and analogs["run_id"] == decision["run_id"] and decision["qualified_paths"] == audit.QUALIFIED
             and decision.get("role_path") == "seed_roles_v2.json"
             and decision.get("analog_path") == "analog_coverage_v2.json"
             and decision.get("fingerprint_manifest") == audit.MANIFEST,
             "calibrated versions, boolean gate, or layer inventory disagree")
    layers = {layer: tuple(layers[layer]) for layer in LAYERS}
    roles = tuple(roles)
    try:
        _keys([row["id"] for values in layers.values() for row in values], "qualified records")
        for layer, values in layers.items():
            _keys([row["measurement_key_v2"] for row in values], f"{layer} canonical measurements")
            _require(all(row["layer"] == layer for row in values), "record layer does not match qualified stream")
        tables = _audit_memberships(layers, decision, roles, analogs, panels)
        b1, residual = set(tables["B1_row_ids"]), set(tables["exact_residual_row_ids"])
        observations, excluded, structures = {}, {}, {}
        for layer, values in layers.items():
            for raw in values:
                rid = raw["id"]
                observation = _row(raw, rid in b1 or (layer == "D4" and raw["B1_eligible"]),
                                   rid in residual or (layer == "D4" and raw["exact_residual_eligible"]),
                                   structures)
                if layer in {"D1", "D2"} and not observation.axis:
                    excluded[rid] = {"reason": "endpoint_outside_p9_model_channels", "layer": layer,
                                     "endpoint": observation.endpoint}
                else:
                    observations[rid] = observation
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed calibrated audit contract: {exc}") from exc
    aux = tuple(sorted({o.endpoint for o in observations.values()
                        if o.layer == "D4" or (o.layer == "D3" and o.axis is None)}))
    pair_keys = tuple(sorted({r["inchikey"] for r in roles if r["pair_eval_core"]}))
    anchor_keys = tuple(sorted({r["inchikey"] for r in roles if r["anchor_predict_core"]}))
    chemical = tuple(sorted({m.key for o in observations.values() for m in o.members if m.chemical_allowed}))
    numerical_gate = {k: decision["gate3"][k] for k in decision["gate3"]["thresholds"]}
    return CalibratedDataset(observations, excluded, pair_keys, chemical, anchor_keys, aux,
                             decision["training_permitted"], decision["stop_reason"],
                             {**(versions or {}), "dataset_version": DATA_VERSION}, numerical_gate,
                             decision, roles, analogs, tables)


def load_calibrated_audit(root, run_id):
    """Verify the same-run audited sources before reading decision or qualified streams."""
    root = Path(root).resolve(strict=True)
    _require(isinstance(run_id, str) and Path(run_id).name == run_id and run_id not in {"", ".", ".."},
             "invalid calibrated run ID")
    directory = root / "runs" / run_id / "audit"
    source = root / "data" / "processed" / audit.AREA / run_id / "source_manifest.json"
    paths = [directory, source, *(directory / name for name in (audit.MANIFEST, *audit.OUTPUTS))]
    _require(all(path.resolve(strict=True) == path for path in paths), "calibrated audit path escapes its run")
    manifest_path = directory / audit.MANIFEST
    manifest_sha = _sha(manifest_path)
    manifest = audit.checked_manifest(directory)
    _require(manifest["run_id"] == run_id and manifest["source_manifest"]["path"] == str(source)
             and tuple(manifest["parameters"]["p9_axes"]) == P9, "audit anchor, run, or axis order mismatch")
    audit.verify(root, directory)
    loaded = audit.load_training_input(directory)
    layers = {layer: tuple(loaded.rows(layer)) for layer in LAYERS}
    panels = tuple(audit.jsonl(directory / "d4_conditions_v2.jsonl"))
    _require(loaded.manifest == manifest == audit.checked_manifest(directory) and _sha(manifest_path) == manifest_sha,
             "calibrated manifest or outputs changed during verification")
    return adapt_calibrated(layers, loaded.decision, loaded.roles, loaded.analogs, panels, versions={
        "run_id": run_id, "audit_schema": audit.SCHEMA, "audit_schema_version": audit.SCHEMA_VERSION,
        "qc_profile": audit.PROFILE, "qc_version": audit.QC_VERSION, "audit_manifest_sha256": manifest_sha,
        "audit_provenance_key": manifest["provenance_key"], "audit_source_manifest": manifest["source_manifest"],
        "audit_output_sha256": manifest["outputs"], "audit_verification": "source_replay_verified",
    })


class CalibratedFoldFeatures(FoldFeatures):
    """v2 same-panel feature routing with independent B1 and residual scoring."""

    def _side_panels(self, side):
        if side == "train" and side not in self._panels:
            panels = defaultdict(list)
            for row in self._rows(self.fit_ids):
                panels[row.panel].append(row)
            self._panels[side] = panels
        return super()._side_panels(side)

    def _bio(self, row, panel, mode):
        if mode != "chem_only" and row.layer in {"D3", "D4"}:
            return _matched_values(panel, lambda o: (
                ((a.member_key, P9.index(o.axis)), a.value) for a in o.biological
                if o.axis in P9 and a.value is not None and a.member_key not in self.fold.blind_keys))
        return super()._bio(row, panel, mode)

    def combination_output(self, row):
        """Return absolute output, residual output and column for an eligible D3 target."""
        if row.layer != "D3":
            raise ValueError("combination output requires a D3 observation")
        channel, column = self._target_slot(row)
        outputs = ("y_aux_omics", "delta_y_aux_pred") if channel == "aux" else ("y_comb", "delta_y_pred")
        return (*outputs, column)

    def potency_censor_masks(self, side, groups):
        """Return upper/lower pAct masks on the same axes as potency supervision."""
        groups = self._groups(side, groups)
        shape = (len(groups), max((len(group[0].members) for group in groups), default=1), len(P9))
        upper, lower = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
        directions = {"<": upper, "<=": upper, ">": lower, ">=": lower}
        for i, group in enumerate(groups):
            for row in group:
                if row.potency and row.scale.censored:
                    directions[row.scale.censored_relation][i, 0, P9.index(row.axis)] = True
        return upper, lower

    def state_dict(self):
        return {**super().state_dict(), "dataset_version": DATA_VERSION,
                "single_panel_fit_ids": tuple(r.id for r in self._rows(self.fit_ids)
                                              if r.layer in {"D1", "D2"} and not r.potency),
                "biological_input_policy": "same-side same-panel audited anchors; no held-monomer anchors"}

    def scoring(self, side, ids=None, *, mode):
        if mode not in {"bio_assisted", "chem_only"}:
            raise ValueError("scoring mode must be bio_assisted or chem_only")
        result = {}
        for row in self._side_rows(side, ids):
            reason = row.reference_reasons["b1"]
            if reason is None:
                if set(row.keys).intersection(self.fold.blind_keys):
                    reason = "heldout_monomer_biological_reference_blinded"
                elif mode == "chem_only":
                    reason = "biological_inputs_not_permitted_in_chem_only"
            reference = CalibratedScoreReference(
                row.b1_target, row.bliss_target, row.exact_residual, reason,
                tuple(ref.member_key for ref in row.references),
                row.reference_reasons["bliss"] or reason, row.reference_reasons["residual"])
            result[row.id] = {"observation": row, "truth": row.scale.value, "reference": reference}
        return result
