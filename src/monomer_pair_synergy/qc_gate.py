"""Quality gates for one measured monomer or combination observation."""

from functools import lru_cache
import math
import re

from rdkit import Chem, rdBase

QC_VERSION = "1.1.0"
EPSILON = 1e-9
PASS = {"pass", "not_applicable"}
MEASURED = {"table_numeric", "figure_estimate", "repository_numeric", "assay_numeric",
            "text_numeric", "original_numeric", "table", "digitized"}


def number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def molar_dose(dose, material):
    """Return the concentration of the parent moiety in µM with its derivation."""
    if not isinstance(dose, (list, tuple)) or len(dose) != 2:
        return None
    value, unit = dose
    if not number(value) or value < 0 or not isinstance(unit, str):
        return None
    unit = unit.strip().casefold().replace("μ", "µ")
    factors = {"nm": .001, "µm": 1., "um": 1., "mm": 1000.}
    if unit in factors:
        return {"uM": value * factors[unit], "input": dose, "factor": factors[unit]}
    if unit in {"µg/ml", "ug/ml", "mg/l"}:
        mass = material.get("weighed_mw")
        count = material.get("parent_stoichiometry")
        source = material.get("weighed_mw_evidence")
        if number(mass) and mass > 0 and number(count) and count > 0 and source:
            factor = 1000 * count / mass
            return {"uM": value * factor, "input": dose, "factor": factor,
                    "weighed_mw": mass, "parent_stoichiometry": count, "mass_evidence": source}
    return None


def readout(reading):
    return (number(reading.get("value")) and bool(reading.get("unit"))
            and bool(reading.get("scale")) and reading.get("basis") in MEASURED)


def outcome(status, reason, evidence=None):
    return {"status": status, "reason": reason, "evidence": evidence}


def window(candidate, doses):
    evidence = candidate.get("quality", {})
    if evidence.get("artifact") or evidence.get("cytotoxic"):
        return outcome("fail", "documented_interference_or_cytotoxicity", evidence)
    if evidence.get("mode") == "cell_free" and evidence.get("method_evidence"):
        return outcome("not_applicable", "cell_free_no_viability_measure", evidence)
    if not doses or any(dose is None for dose in doses):
        return outcome("hold", "concentration_window_unresolved", evidence)
    concentrations = [d["uM"] for d in doses]
    high = [i for i, c in enumerate(concentrations) if c > 200]
    if any(concentrations[i] > 500 or not candidate["members"][i].get("saponin_evidence")
           for i in high):
        return outcome("fail", "concentration_above_allowed_cap", concentrations)
    viability = evidence.get("viability", {})
    matched = (viability.get("same_system") is True and viability.get("evidence")
               and number(viability.get("percent"))
               and len(viability.get("member_uM", [])) == len(concentrations)
               and all(number(v) and v >= c
                       for v, c in zip(viability["member_uM"], concentrations)))
    if matched:
        if viability["percent"] < 80:
            return outcome("fail", "viability_below_80_percent", viability)
        return outcome("pass", "matched_viability_at_least_80_percent", viability)
    if (not high and "percent" not in viability and max(concentrations) <= 100
            and evidence.get("structured_hts") is True and evidence.get("method_evidence")):
        return outcome("pass", "structured_hts_missing_viability_at_most_100_uM", evidence)
    return outcome("hold", "no_applicable_viability_measure", evidence)


def normalized(candidate):
    reading = candidate.get("reading", {})
    if not readout(reading):
        return None, "measured_value_unit_or_statistic_unresolved"
    comparison = candidate.get("normalization", {})
    if comparison.get("same_batch") is not True or not comparison.get("evidence"):
        return None, "same_batch_reference_not_verified"
    method = comparison.get("method")
    value = reading["value"]
    base = comparison.get("vehicle")
    stimulus = comparison.get("stimulus_vehicle")
    result = {"original_value": value, "formula": method, "epsilon": EPSILON,
              "reference_evidence": comparison["evidence"]}
    if method == "blank_corrected_log2fc" and number(base) and number(stimulus):
        if stimulus - base <= EPSILON:
            return None, "degenerate_stimulus_window"
        effect = math.log2(max(value - base, EPSILON) / max(stimulus - base, EPSILON))
        return dict(result, log2fc=effect, scale=reading["unit"],
                    direction="increase" if effect > 0 else "decrease" if effect < 0 else "zero"), None
    if method in {"signed_percent_change", "inhibition_percent", "percent_response"}:
        if (comparison.get("vehicle_verified") is not True
                or comparison.get("stimulus_verified") is not True):
            return None, "vehicle_or_stimulus_baseline_unresolved"
        effect = {"signed_percent_change": -value / 100, "inhibition_percent": value / 100,
                  "percent_response": 1 - value / 100}[method]
        if stimulus != (100 if method == "percent_response" else 0):
            return None, "reported_percent_reference_unresolved"
        return dict(result, inhibition_score=effect, scale=reading["unit"],
                    direction="decrease" if effect > 0 else "increase" if effect < 0 else "zero"), None
    if method in {"assay_potency", "assay_inactive"} and candidate["layer"] == "D1":
        if comparison.get("assay_controls_verified") is not True:
            return None, "assay_reference_controls_unresolved"
        metric = reading.get("metric")
        if method == "assay_inactive":
            if (comparison.get("inhibition_design_verified") is not True
                    or candidate.get("assay_design") == "activation_screen"):
                return None, "inhibition_design_unverified_for_inactive_censoring"
            cmax = candidate.get("cmax_uM")
            if candidate.get("activity_outcome") == "inactive" and number(cmax) and cmax >= 30:
                return dict(result, pIC50=4.0, censored=True, cmax_uM=cmax), None
        elif reading.get("relation", "=") == "=" and value > 0:
            potency = molar_dose([value, reading["unit"]], {})
            if potency and metric in {"IC50", "EC50", "Ki", "KD", "AC50"}:
                micromolar = potency["uM"]
                if metric == "IC50":
                    return dict(result, pIC50=6 - math.log10(micromolar), censored=False), None
                return dict(result, potency_type=metric, potency_uM=micromolar), None
    return None, "normalization_inputs_or_applicable_scale_unresolved"


def source_complete(reading, source):
    if not readout(reading) or not source.get("locator") or source.get("verified") is not True:
        return False
    return bool(source.get("doi") or
                (source.get("aid") and (source.get("cid") or source.get("sid"))) or
                (source.get("assay_id") and source.get("record_id")))


def dose_relation(target, single, material):
    first, second = molar_dose(target, material), molar_dose(single, material)
    if first is None or second is None:
        if (isinstance(target, (tuple, list)) and isinstance(single, (tuple, list))
                and len(target) == len(single) == 2
                and number(target[0]) and number(single[0]) and target[1] == single[1]
                and target[1] and target[0] > 0 and single[0] > 0):
            if target[0] == single[0]:
                return "exact_as_reported_molar_unresolved"
            return "other_as_reported_molar_unresolved"
        return "unresolved"
    if min(first["uM"], second["uM"]) <= 0:
        return "zero_or_negative"
    return "exact" if math.isclose(first["uM"], second["uM"], rel_tol=1e-9) else "other"


def reading_reference(reading):
    evidence = reading.get("scale_evidence") or {}
    return evidence.get("reference_arm_id") or reading.get("comparator_arm_id")


def comparable_reading(combined, single, *, require_relative_reference=True):
    if (not readout(single) or single["unit"] != combined.get("unit")
            or single["scale"] != combined.get("scale")):
        return False
    first, second = reading_reference(combined), reading_reference(single)
    if first and second and first != second:
        return False
    units = str(combined.get("unit", "")).casefold()
    combined_scale, single_scale = (r.get("scale_evidence") or {} for r in (combined, single))
    regime = combined_scale.get("kind", "")
    relative = (re.search(r"%|fold|relative|normalized|ratio", units)
                or regime in {"reference_normalized", "relative"})
    if relative:
        for field in ("kind", "reference_value"):
            left, right = combined_scale.get(field), single_scale.get(field)
            if left is not None and right is not None and left != right:
                return False
        if require_relative_reference:
            return bool(first and second and first == second)
    return True


def pair_links(candidate, doses):
    condition = candidate.get("condition", {})
    identity_fields = ("study", "experiment", "endpoint", "time", "model", "stimulus")
    for i, material in enumerate(candidate.get("members", [])):
        matches, links = [], []
        for single in candidate.get("single_links", []):
            if single.get("member") != material["id"]:
                continue
            context = single.get("condition", {})
            relation = dose_relation(material.get("dose"), single.get("dose"), material)
            same_context = (all(condition.get(k) and condition[k] == context.get(k)
                                for k in identity_fields)
                            and not context.get("conflicting_source_conditions")
                            and not (condition.get("fixed_background") and context.get("fixed_background")
                                     and condition["fixed_background"] != context["fixed_background"]))
            scale_compatible = comparable_reading(candidate.get("reading", {}), single.get("reading", {}))
            valid = (same_context and single.get("role") == "single" and scale_compatible
                     and single.get("member_ids", [single.get("member")]) == [material["id"]])
            same_plate = bool(condition.get("plate") and condition["plate"] == context.get("plate"))
            references = {"id": single["id"], "relation": relation, "same_context": same_context,
                          "same_plate": same_plate, "comparable_scale": scale_compatible,
                          "comparable": valid, "dose": single.get("dose")}
            links.append(references)
            if valid:
                matches.append((single, references))
        exact = next((s for s, ref in matches if ref["relation"] == "exact"
                      and (ref["same_plate"] or (not (condition.get("plate") and s["condition"].get("plate"))
                          and s.get("same_experiment_pairing_verified") is True))
                      and source_complete(s["reading"], s.get("source", {}))), None)
        if exact:
            yield material["id"], {"tier": "exact_dose", "evidence": exact, "links": links}
            continue
        interpolation = None
        if candidate["layer"] == "D3" and doses[i] and doses[i]["uM"] > 0:
            bracket = [(molar_dose(s.get("dose"), material)["uM"], s) for s, ref in matches
                       if ref["relation"] == "other" and ref["same_plate"]
                       and source_complete(s["reading"], s.get("source", {}))]
            target = doses[i]["uM"]
            lower = max((p for p in bracket if 0 < p[0] < target), default=None, key=lambda p: p[0])
            upper = min((p for p in bracket if p[0] > target), default=None, key=lambda p: p[0])
            if lower and upper:
                # Distinct conflicting replicates at the same bound need an explicit source aggregation.
                conflicts = any(len({s["reading"]["value"] for c, s in bracket if c == bound}) > 1
                                for bound in (lower[0], upper[0]))
                if not conflicts:
                    weight = math.log(target / lower[0]) / math.log(upper[0] / lower[0])
                    interpolation = {
                        "tier": "interpolated_dose", "value": (1 - weight) * lower[1]["reading"]["value"]
                        + weight * upper[1]["reading"]["value"],
                        "target_uM": target, "lower_uM": lower[0], "upper_uM": upper[0],
                        "lower": lower[1], "upper": upper[1], "upper_weight": weight,
                        "algorithm": "linear response on log concentration",
                        "error_status": "estimate; uncertainty requires a reported curve or covariance"}
        yield material["id"], dict(interpolation or {"tier": "unresolved"},
                                  links=links)


@lru_cache(maxsize=4096)
def molecular_identity(smiles, key):
    if not isinstance(smiles, str) or not isinstance(key, str) or not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
        return "invalid_standardized_smiles_or_inchikey"
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            return "invalid_or_multicomponent_smiles"
        if Chem.MolToInchiKey(mol) != key:
            return "standardized_smiles_inchikey_mismatch"
    return None


def _evaluate_strict(candidate):
    layer = candidate["layer"]
    members = candidate.get("members", [])
    reading = candidate.get("reading", {})
    source = candidate.get("source", {})
    malformed = [{"member": m["id"], "reason": issue, "smiles": m.get("smiles"), "inchikey": m.get("inchikey")}
                 for m in members if m.get("identity_status") == "verified"
                 if (issue := molecular_identity(m.get("smiles"), m.get("inchikey")))]
    if malformed:
        structure_gate = outcome("fail", "structure_pair_invalid_or_inconsistent", malformed)
    elif members and all(m.get("identity_status") == "verified" for m in members):
        structure_gate = outcome("pass", "unique_standardized_parent", [m["inchikey"] for m in members])
    else:
        rejected = any(m.get("identity_status") == "excluded" for m in members)
        structure_gate = outcome("fail" if rejected else "hold", "material_identity_unresolved_or_excluded",
                                 [m.get("evidence") for m in members])
    doses = [molar_dose(m.get("dose"), m) for m in members]
    qualified_doses = bool(doses) and all(d and d["uM"] > 0 for d in doses)
    normalized_reading, error = normalized(candidate)
    pairing = dict(pair_links(candidate, doses)) if layer in {"D3", "D4"} else {}
    tiers = {p["tier"] for p in pairing.values()}
    cross_study = any(s.get("condition", {}).get("study")
                      and s["condition"]["study"] != candidate.get("condition", {}).get("study")
                      for s in candidate.get("single_links", []))
    tier = ("interpolated_dose" if "interpolated_dose" in tiers else "exact_dose") if (
        pairing and "unresolved" not in tiers and len(pairing) == len(members)) else (
        "formula_only" if cross_study or candidate.get("learning") == "formula_only" else "unresolved")
    checks = {
        "QC-1": structure_gate,
        "QC-2": outcome("pass" if qualified_doses else "hold", "positive_molar_dose" if qualified_doses
                        else "dose_zero_missing_or_unconvertible", doses),
        "QC-3": window(candidate, doses),
        "QC-4": outcome("hold" if error else "pass", error or "verified_explicit_reference",
                        normalized_reading or candidate.get("normalization")),
        "QC-5": outcome("not_applicable", "single_agent") if layer in {"D1", "D2"} else
                outcome("pass" if tier in {"exact_dose", "interpolated_dose"} else "hold", tier, pairing),
        "QC-6": outcome("pass" if source_complete(reading, source) else "hold",
                        "primary_value_linked" if source_complete(reading, source)
                        else "primary_value_statistic_or_locator_unverified", source),
    }
    scope = candidate.get("scope_status", "eligible")
    return {"id": candidate["id"], "layer": layer, "checks": checks, "dose_uM": doses,
            "normalization": normalized_reading, "pair_tier": tier if pairing else None,
            "scope_status": scope, "qualified": scope == "eligible" and all(
                item["status"] in PASS for item in checks.values())}


def evaluate(candidate, *, qc_profile="v1_strict", identity_catalog=None, seed_structures=None):
    """Replay an observation under the selected QC contract."""
    if qc_profile == "v1_strict":
        return _evaluate_strict(candidate)
    if qc_profile == "v2_calibrated":
        from .qc_calibrated import evaluate_calibrated
        return evaluate_calibrated(candidate, identity_catalog=identity_catalog,
                                   seed_structures=seed_structures)
    raise ValueError(f"Unknown QC profile: {qc_profile}")
