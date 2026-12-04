"""Calibrated row QC. Source adapters must preserve the original assay evidence."""

from collections import defaultdict
from functools import lru_cache
import math
import re

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from .identity import FINGERPRINT, UNCHARGE, structure
from .qc_gate import (EPSILON, PASS, comparable_reading, molar_dose, molecular_identity,
                      number, outcome, readout, reading_reference)

QC_VERSION = "2.0.0"
PROFILE = "v2_calibrated"
FLOOR = 2 ** -6
POTENCY = {metric.casefold(): metric for metric in ("IC50", "EC50", "Ki", "KD", "AC50")}
PERCENT = {
    "signed_percent_change": (0, 1, "1 + value / 100"),
    "inhibition_percent": (0, -1, "1 - value / 100"),
    "percent_response": (100, 1, "value / 100"),
}
FOLD = {
    "reported_log2fc": (0, "log2", "2 ** value"),
    "reported_lnfc": (0, "ln", "exp(value)"),
    "reported_fold": (1, "ratio", "value"),
}
EXCLUDED_MATERIAL = {"extract", "whole_herb", "botanical", "formula", "fraction",
                     "mixture", "total_flavonoids", "total_saponins"}
GLYCYRRHIZIN = "LPLVUJXQOOQHMX-QWBHMCJMSA-N"
ORGANIC_COUNTERIONS = frozenset({
    "CC(=O)[O-]", "O=C([O-])C(=O)[O-]", "O=C([O-])C/C=C/C(=O)[O-]",
    r"O=C([O-])C/C=C\C(=O)[O-]", "O=C([O-])CC(O)C(=O)[O-]",
    "CS(=O)(=O)[O-]",
})


def _identity_keys(record):
    def labels(field):
        raw = record.get(field) or ()
        return raw.split(";") if isinstance(raw, str) else raw

    if name := record.get("name"):
        yield "name", " ".join(name.casefold().split())
    for alias in labels("aliases"):
        if alias.strip():
            yield "name", " ".join(alias.casefold().split())
    for label, values in (("cas", (record.get("cas"), record.get("cas_registry"))),
                          ("cid", (record.get("cid"), record.get("pubchem_cid")))):
        for value in values:
            if value:
                yield label, str(value).strip()


def build_identity_catalog(records):
    """Index only evidence-backed parent records from the source catalog."""
    catalog = defaultdict(list)
    for original in records:
        row = dict(original)
        if row.get("standardized_smiles") and not row.get("smiles"):
            row["smiles"] = row["standardized_smiles"]
        if row.get("sources") and not row.get("evidence"):
            row["evidence"] = row["sources"]
        if (row.get("evidence") and row.get("identity_status", "verified") == "verified"
                and not molecular_identity(row.get("smiles"), row.get("inchikey"))):
            keys = list(_identity_keys(row))
            for entry in row.get("sources") or ():
                ref = entry.get("structure_source") or {}
                if ref.get("cid") and ref.get("sha256"):
                    keys.append(("cid", str(ref["cid"])))
            for key in dict.fromkeys(keys):
                catalog[key].append(row)
    return dict(catalog)


@lru_cache(maxsize=4096)
def _structure_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return FINGERPRINT.GetFingerprint(mol), MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def _neighbor(member, seed_structures):
    bits, scaffold = _structure_features(member["smiles"])
    proof = []
    for seed_id, seed in sorted((seed_structures or {}).items()):
        if molecular_identity(seed.get("smiles"), seed.get("inchikey")):
            continue
        seed_bits, seed_scaffold = _structure_features(seed["smiles"])
        score = DataStructs.TanimotoSimilarity(bits, seed_bits)
        shared = bool(scaffold and scaffold == seed_scaffold)
        if score >= .40 or shared:
            proof.append({"seed_id": seed_id, "seed_inchikey": seed["inchikey"],
                          "tanimoto": score, "shared_scaffold": shared})
    return proof


def _has_only_salt_fragments(smiles, parent_key, parent_count):
    fragments = Chem.GetMolFrags(Chem.MolFromSmiles(smiles), asMols=True)
    count = 0
    for fragment in fragments:
        if Chem.MolToInchiKey(UNCHARGE.uncharge(fragment)) == parent_key:
            count += 1
        else:
            fragment_smiles = Chem.MolToSmiles(fragment)
            has_carbon = any(atom.GetAtomicNum() == 6 for atom in fragment.GetAtoms())
            if has_carbon and fragment_smiles not in ORGANIC_COUNTERIONS:
                return False
            if not has_carbon and not (Chem.GetFormalCharge(fragment) or fragment_smiles == "O"):
                return False
    return count == parent_count


def _material_identity(material, catalog):
    material_type = str(material.get("material_type") or "").casefold()
    if (material.get("identity_status") == "excluded" or material_type in EXCLUDED_MATERIAL
            or any(material.get(flag) for flag in ("mixture", "identity_conflict", "stereo_unresolved",
                                                   "aglycone_unresolved"))):
        return material, "excluded_or_conflicting_material", True
    possible = [row for key in _identity_keys(material) for row in catalog.get(key, ())]
    keys = {row["inchikey"] for row in possible}
    key, smiles = material.get("inchikey"), material.get("smiles")
    if len(keys) > 1 or (keys and key and key not in keys):
        return material, "conflicting_catalog_parents", True
    if (key or smiles) and molecular_identity(smiles, key):
        return material, "structure_pair_invalid_or_inconsistent", True
    if key and material.get("identity_status") == "verified" and material.get("evidence"):
        resolved = material
    elif possible:
        row = possible[0]
        resolved = {**material, "inchikey": row["inchikey"], "smiles": row["smiles"],
                    "catalog_evidence": row.get("evidence"),
                    "natural": material.get("natural") is True or row.get("natural") is True,
                    "family": material.get("family") or row.get("family"),
                    "families": material.get("families") or row.get("families")}
    else:
        return material, "unique_parent_not_verified", False

    raw_smiles = material.get("raw_smiles")
    if raw_smiles:
        with rdBase.BlockLogs():
            raw = structure(raw_smiles)
        if not raw or raw["inchikey"] != resolved["inchikey"]:
            return material, "original_and_parent_structure_conflict", True
        if material.get("raw_inchikey") and material["raw_inchikey"] != raw["raw_inchikey"]:
            return material, "original_structure_key_conflict", True
        if raw["removed_fragments"] and not (
                (material.get("salt_form_evidence") or material.get("weighed_mw_evidence"))
                and number(material.get("parent_stoichiometry"))
                and material["parent_stoichiometry"] > 0
                and _has_only_salt_fragments(raw_smiles, resolved["inchikey"],
                                             material["parent_stoichiometry"])):
            return material, "unresolved_multicomponent_or_salt_stoichiometry", True
    elif material.get("removed_fragments") or (
            material.get("salt_form") and not (
                material.get("salt_form_evidence") and number(material.get("parent_stoichiometry"))
                and material["parent_stoichiometry"] > 0)):
        return material, "unresolved_multicomponent_or_salt_stoichiometry", True
    return resolved, None, False


def _primary_value_locator(locator):
    if isinstance(locator, dict):
        if locator.get("sheet") and (locator.get("row") or locator.get("cell") or locator.get("values")):
            return True
        if locator.get("asset") and (locator.get("row") or locator.get("line")):
            return True
        for label in ("figure", "fig", "table", "panel"):
            if value := locator.get(label):
                if re.fullmatch(r"[sS]?\d+[a-zA-Z]?", str(value)) or _primary_value_locator(value):
                    return True
        return _primary_value_locator(locator.get("location"))
    if not isinstance(locator, str):
        return False
    if re.search(r"\b(?:fig(?:ure)?\.?|table)\s+(?:s?\d+[a-z]?)\b|\bs\d+\s+fig\.?\s+[a-z]\b",
                 locator, re.I):
        return True
    return bool(re.search(r"\b(?:row|line|paragraph)\s+\d+\b|\b[A-Z]{1,4}\d+:[A-Z]{1,4}\d+\b",
                          locator, re.I))


def _source_complete(reading, source, *, inactive=False):
    if source.get("verified") is not True or not source.get("locator"):
        return False
    if not inactive and not readout(reading):
        return False
    doi = source.get("doi")
    direct = bool(isinstance(doi, str) and re.fullmatch(r"(?:https?://doi\.org/)?10\.\d{4,9}/\S+", doi, re.I))
    locator = source["locator"]
    direct = direct and _primary_value_locator(locator)
    if reading.get("basis") in {"figure_estimate", "digitized"}:
        methods = [source.get("estimation_rule"), reading.get("estimation_rule"),
                   locator.get("method") if isinstance(locator, dict) else None]
        evidence = reading.get("source_evidence") or source.get("evidence") or ()
        if isinstance(evidence, list):
            methods.extend(item.get("estimation_rule") or
                           (item.get("basis") if item.get("basis") != reading["basis"] else None)
                           for item in evidence)
        detail = reading.get("detail")
        if isinstance(detail, dict) and detail.get("method_status") == "estimated":
            methods.append(all(field in detail for field in ("x", "y", "palette_x", "rgb")))
        return direct and any(methods)
    assay = (source.get("aid") and (source.get("sid") or source.get("record_id"))) or (
        source.get("assay_id") and source.get("record_id"))
    return bool(direct or assay)


def _tested_cmax(candidate, value):
    if not number(value) or value <= 0:
        return False
    tested = candidate.get("cmax_is_tested")
    if tested is True or tested is False:
        return tested
    evidence = candidate.get("cmax_evidence") or {}
    if (isinstance(evidence, dict) and evidence.get("verified") is True
            and evidence.get("locator") and evidence.get("tested_uM") == value):
        return True
    # Older inactive rows link the fixed-dose observation and the exact
    # deposition column instead of storing cmax_is_tested.
    source = candidate.get("source") or {}
    locator = source.get("locator")
    members = candidate.get("members") or []
    if not (candidate.get("assay_inactive_support") and len(members) == 1
            and source.get("verified") is True and source.get("aid") and source.get("sid")
            and isinstance(locator, dict) and locator.get("row") and locator.get("column")):
        return False
    match = re.search(r"\bat\s+(\d+(?:\.\d+)?)\s*(nM|[µμu]M|mM)\b",
                      str(locator.get("header") or ""), re.I)
    dose = _dose(members[0].get("dose"), members[0])
    printed = _dose([float(match[1]), match[2]], {}) if match else None
    return bool(dose and printed and math.isclose(dose["uM"], value, rel_tol=1e-9)
                and math.isclose(printed["uM"], value, rel_tol=1e-9))


def _potency(candidate):
    if candidate["layer"] not in {"D1", "D2"} or len(candidate.get("members", ())) != 1:
        return None, None, None
    reading = candidate.get("reading", {})
    ref = candidate.get("normalization", {})
    metric = POTENCY.get(str(reading.get("metric", "")).casefold())
    method = ref.get("method")
    design = candidate.get("assay_design") or ref.get("assay_design")
    if not design and ref.get("inhibition_design_verified") is True:
        design = "inhibition_screen"
    if method == "assay_inactive" or (method is None and "cmax_uM" in candidate
                                       and candidate.get("activity_outcome") == "inactive"):
        method = "assay_inactive"
        cmax = candidate.get("cmax_uM")
        if (str(candidate.get("activity_outcome") or "").casefold() != "inactive"
                or design != "inhibition_screen"
                or not _tested_cmax(candidate, cmax) or cmax < 10):
            return method, None, "inactive_design_or_tested_upper_concentration_unverified"
        return method, {"potency_type": metric, "relation": ">", "assay_design": design,
                        "pAct": None, "pAct_upper_bound": 6 - math.log10(cmax),
                        "pAct_relation": "<=", "cmax_uM": cmax, "censored": True,
                        "censor_mask": True, "concentration_relation": ">"}, None
    if method != "assay_potency" and metric is None:
        return None, None, None
    concentration = molar_dose([reading.get("value"), reading.get("unit")], {})
    relation = reading.get("relation", "=")
    if (not readout(reading) or not metric or relation not in {"=", "<", "<=", ">", ">="}
            or not concentration or not 0 < concentration["uM"] < math.inf):
        return "assay_potency", None, "invalid_potency_metric_relation_or_units"
    if not design and metric in {"Ki", "KD"} and candidate.get("quality", {}).get("mode") == "cell_free":
        design = "binding"
    if not design and metric == "IC50":
        design = "inhibition_curve"
    c = concentration["uM"]
    p = 6 - math.log10(c)
    reversed_relation = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}[relation]
    return "assay_potency", {
        "potency_type": metric, "potency_uM": c, "relation": relation,
        "assay_design": design, "pAct": p if relation == "=" else None,
        "pAct_upper_bound": p if relation.startswith(">") else None,
        "pAct_lower_bound": p if relation.startswith("<") else None,
        "pAct_relation": reversed_relation, "censored": relation != "=", "censor_mask": relation != "=",
    }, None


def _dose(dose, material):
    result = molar_dose(dose, material)
    return result if result and 0 < result["uM"] < math.inf else None


def _viability(candidate, members, doses, potency, potency_record):
    quality = candidate.get("quality", {})
    if any(quality.get(k) for k in ("artifact", "cytotoxic", "counterscreen", "cytotoxicity_counterscreen",
                                    "cytotoxic_counterscreen", "is_counterscreen", "counter_screen")):
        return outcome("fail", "documented_interference_counterscreen_or_cytotoxicity", quality)
    for field in ("mode", "assay_type", "assay_role"):
        if str(quality.get(field, "")).casefold().replace("-", "_") in {
                "cytotoxic", "cytotoxicity", "counterscreen", "counter_screen", "cytotoxicity_counterscreen"}:
            return outcome("fail", "documented_interference_counterscreen_or_cytotoxicity", quality)
    phenotype = str(candidate.get("phenotype") or "").casefold()
    if phenotype in {"cytotoxic", "cytotoxicity", "artifact", "fluorescent", "fluorescence_quenching"}:
        return outcome("fail", "documented_interference_counterscreen_or_cytotoxicity", phenotype)
    points = quality.get("viability") or []
    if isinstance(points, dict):
        points = [points]
    concentrations = [dose["uM"] for dose in doses if dose]
    targets = [concentrations] if doses and len(concentrations) == len(doses) else []
    if potency_record:
        tested = potency_record.get("cmax_uM")
        if tested is None:
            tested = candidate.get("cmax_uM")
        if _tested_cmax(candidate, tested):
            targets = [[tested]]
        if not targets and candidate.get("dose_provenance", {}).get("status") == "reported":
            explicit = _dose(members[0].get("dose"), members[0])
            if explicit:
                targets = [[explicit["uM"]]]
    verified = []
    for point in points:
        if (point.get("same_system") is not True or not point.get("evidence")
                or not number(point.get("percent")) or point["percent"] < 0):
            continue
        tested = point.get("member_uM") or []
        applicable = any(len(tested) == len(target) and all(number(v) and v >= c
                         for v, c in zip(tested, target)) for target in targets)
        if potency and (point.get("same_assay_range") is True
                        or point.get("same_tested_concentration") is True):
            applicable = True
        if applicable:
            if point["percent"] < 80:
                return outcome("fail", "viability_below_80_percent", point)
            verified.append(point)
    if quality.get("mode") == "cell_free" and quality.get("method_evidence"):
        return outcome("not_applicable", "cell_free_no_viability_measure", quality)
    if potency and potency_record:
        return outcome("pass", "potency_curve_applicable", quality)
    if verified:
        return outcome("pass", "verified_viability_ge_80", verified)
    if not targets:
        return outcome("hold", "concentration_window_unresolved", quality)
    omics = (candidate["layer"] == "D4" and quality.get("structured_hts") is True
             and quality.get("published_nonlethal_omics") is True and quality.get("method_evidence"))
    limits = [200 if m.get("inchikey") == GLYCYRRHIZIN
              else 100 if omics else 50 for m in members]
    pure = all(m.get("inchikey") or _named_tool(m, candidate["layer"]) for m in members)
    if pure and all(c <= limit for c, limit in zip(concentrations, limits)):
        return outcome("pass", "assumed_nontoxic_low_uM", {"limits_uM": limits, "source": quality})
    return outcome("hold", "no_applicable_viability_measure", {"limits_uM": limits, "source": quality})


def _scale_labels(reading):
    source_scale = reading.get("scale_evidence") or {}
    return reading.get("unit"), reading.get("scale"), source_scale.get("unit")


def _declared_response_methods(labels):
    """Collect every explicit report scale before choosing a conversion."""
    fold_aliases = {
        "log2": "reported_log2fc", "log2fc": "reported_log2fc", "log2(foldchange)": "reported_log2fc",
        "ln": "reported_lnfc", "lnfc": "reported_lnfc", "ln(foldchange)": "reported_lnfc",
        "fold": "reported_fold", "foldchange": "reported_fold",
    }
    percent_patterns = {
        "signed_percent_change": r"%\s*(?:change|variation)\b|\b(?:percent|percentage)\s+change\b",
        "inhibition_percent": r"%\s*(?:of\s+)?inhibition\b|\b(?:percent|percentage)\s+inhibition\b",
        "percent_response": r"(?:%|percent(?:age)?)\s+of\s+(?:the\s+)?(?:lps|control|stimulus|vehicle)\b",
    }
    methods = set()
    for label in labels:
        text = str(label or "").casefold().strip()
        key = re.sub(r"[ _-]", "", text.replace("₂", "2"))
        if text in FOLD or text in PERCENT:
            methods.add(text)
        elif method := fold_aliases.get(key):
            methods.add(method)
        elif key.startswith(("log2normalized", "log2ratio")):
            methods.add("reported_log2fc")
        else:
            methods.update(method for method, pattern in percent_patterns.items() if re.search(pattern, text))
    return methods


def _control(reading, ref, method):
    evidence = ref.get("evidence")
    scale = reading.get("scale_evidence") or {}
    references = {value for value in (scale.get("reference_arm_id"), reading.get("comparator_arm_id"),
                                      ref.get("reference_arm_id")) if value}
    reference = reading_reference(reading) or ref.get("reference_arm_id")
    if len(references) > 1:
        return None, reference, scale
    if ref.get("same_batch") is True and evidence:
        return evidence, reference, scale
    # Some frozen panels have the control and its time/batch match in the source
    # scale definition. The boolean in the v1 ledger also required raw blanks.
    definition = str(scale.get("definition") or "").casefold()
    verified_definition = (
        re.search(r"time[ -]matched (?:dmso|vehicle)|(?:dmso|vehicle).*within each time", definition)
        or ("relative to" in definition and "stimulated" in definition
            and ("not treated" in definition or "untreated" in definition)))
    if (reference and scale.get("kind") == "reference_normalized" and scale.get("location")
            and verified_definition and (method in FOLD or method in PERCENT)):
        return scale, reference, scale
    return None, reference, scale


def _normalize_response(reading, ref):
    if not readout(reading):
        return None, "measured_value_unit_or_statistic_unresolved"
    labels = _scale_labels(reading)
    declared = _declared_response_methods(labels)
    if len(declared) > 1:
        return None, "reported_scale_conflicts_with_conversion"
    reported = next(iter(declared), None)
    method = ref.get("method") or reported
    # Historical adapters used this name for the entire reported-fold category.
    if method == "reported_log2fc" and reported in {"reported_lnfc", "reported_fold"}:
        method = reported
    percent_type = ref.get("percent_type")
    if method == "reported_percent":
        method = percent_type or reported
    elif method in PERCENT and percent_type and percent_type != method:
        return None, "reported_scale_conflicts_with_conversion"
    has_percent_units = bool(declared.intersection(PERCENT)) or any(
        re.search(r"%|\bpercent(?:age)?\b", str(label or "").replace("_", " "), re.I) for label in labels)
    if (reported and reported != method) or (method in FOLD and has_percent_units):
        return None, "reported_scale_conflicts_with_conversion"
    if method in PERCENT and not has_percent_units:
        return None, "reported_percent_units_unverified"
    evidence, reference, scale = _control(reading, ref, method)
    if not evidence:
        return None, "same_batch_or_time_matched_reference_not_verified"
    value = reading["value"]
    stimulus, blank = ref.get("stimulus_vehicle"), ref.get("vehicle")
    original = {"value": value, "unit": reading["unit"], "stimulus_vehicle": stimulus,
                "vehicle": blank, "reference_value": scale.get("reference_value")}
    result = {"original_value": value, "original_values": original, "reference_id": reference,
              "reference_evidence": evidence, "method": method, "scale": "log2fc",
              "original_scale": reading["unit"], "floored": False, "unsubtracted_basal": False}
    if method in FOLD:
        expected, form, formula = FOLD[method]
        if not reference and not (ref.get("stimulus_verified") is True or ref.get("vehicle_verified") is True):
            return None, "reported_fold_reference_unresolved"
        if any(v is not None and v != expected for v in (scale.get("reference_value"), stimulus)):
            return None, "reported_fold_reference_unresolved"
        try:
            ratio = math.exp2(value) if form == "log2" else math.exp(value) if form == "ln" else value
            effect = value if form == "log2" else value / math.log(2) if form == "ln" else math.log2(value)
        except (ValueError, OverflowError):
            return None, "reported_fold_outside_usable_range"
        if not 0 < ratio < math.inf or not number(effect):
            return None, "reported_fold_outside_usable_range"
        result.update(formula=formula)
    elif method in {"blank_corrected_log2fc", "raw_with_controls", "unsubtracted_basal"}:
        if not number(stimulus):
            return None, "stimulus_or_time_matched_vehicle_value_missing"
        if blank is not None and method != "unsubtracted_basal":
            if not number(blank) or stimulus - blank <= EPSILON:
                return None, "degenerate_stimulus_window"
            numerator = value - blank
            denominator = stimulus - blank
            ratio = numerator / denominator
            used_ratio = max(numerator, EPSILON) / denominator
            result.update(formula="max(treatment - blank, epsilon) / (stimulus - blank)",
                          floor_ratio=EPSILON / denominator, epsilon=EPSILON, floored=numerator < EPSILON)
        else:
            if method == "blank_corrected_log2fc" or stimulus <= 0 or value < 0:
                return None, "blank_missing_or_unsubtracted_denominator_unusable"
            ratio = value / stimulus
            used_ratio = max(ratio, FLOOR)
            result.update(formula="max(treatment / stimulus, 2 ** -6)", unsubtracted_basal=True,
                          floor_ratio=FLOOR, floored=ratio < FLOOR)
        if not number(ratio) or not 0 < used_ratio < math.inf:
            return None, "raw_response_outside_usable_range"
        effect = math.log2(used_ratio)
    elif method in PERCENT:
        expected, sign, formula = PERCENT[method]
        stated_ref = scale.get("reference_value")
        if (not (ref.get("stimulus_verified") is True or ref.get("percent_reference_verified") is True
                 or (reference and scale.get("definition") and stated_ref == expected))
                or any(v is not None and v != expected for v in (stated_ref, stimulus))):
            return None, "reported_percent_reference_unresolved"
        if method == "percent_response":
            ratio = value / 100
        else:
            ratio = 1 + sign * value / 100
        if ratio < 0:
            return None, "percent_implies_negative_remaining_response"
        effect = math.log2(max(ratio, FLOOR))
        result.update(formula=formula, floor_ratio=FLOOR, floored=ratio < FLOOR)
    else:
        return None, "normalization_inputs_or_applicable_scale_unresolved"
    direction = "increase" if effect > 0 else "decrease" if effect < 0 else "zero"
    return dict(result, R=ratio, log2fc=effect, direction=direction), None


def _potency_normalization(candidate, method, potency, error):
    ref = candidate.get("normalization", {})
    evidence = ref.get("evidence")
    if error:
        return None, error
    if not (evidence and (ref.get("assay_controls_verified") is True or
                          (ref.get("same_batch") is True and ref.get("potency_reference_verified") is True))):
        return None, "assay_reference_controls_unresolved"
    reading = candidate.get("reading", {})
    return {**potency, "method": method, "scale": "pAct", "reference_evidence": evidence,
            "original_value": reading.get("value"), "original_scale": reading.get("unit"),
            "formula": "6 - log10(concentration_uM)", "log2fc": None}, None


def _doi_value(doi):
    return re.sub(r"^https?://doi\.org/", "", str(doi).strip().casefold())


def _cross_study(candidate, single):
    study = candidate.get("condition", {}).get("study")
    single_study = single.get("condition", {}).get("study")
    combo_doi = candidate.get("source", {}).get("doi")
    single_doi = single.get("source", {}).get("doi")
    return bool((single_study and study and _doi_value(single_study) != _doi_value(study))
                or (combo_doi and single_doi and _doi_value(combo_doi) != _doi_value(single_doi)))


def _paired_control(candidate, single):
    cond, context = candidate.get("condition", {}), single.get("condition", {})
    same = all(cond.get(k) and cond[k] == context.get(k)
               for k in ("study", "experiment", "endpoint", "model", "time"))
    if cond.get("conflicting_source_conditions") or context.get("conflicting_source_conditions"):
        return False
    if _cross_study(candidate, single):
        return False
    verified = single.get("same_experiment_pairing_verified") is True
    first_plate, second_plate = cond.get("plate"), context.get("plate")
    if first_plate and second_plate and first_plate != second_plate:
        return False
    if not same or not (verified or (first_plate and first_plate == second_plate)):
        return False
    for field in ("stimulus", "fixed_background"):
        if cond.get(field) != context.get(field):
            return False
        if str(cond.get(field) or "").strip().casefold() in {"", "unreported", "unknown", "unresolved"} and not verified:
            return False
    return True


def _reference_options(candidate, member, normalized, combo_uM):
    reading = candidate.get("reading", {})
    ref = candidate.get("normalization", {})
    gathered, links = [], []
    for single in candidate.get("single_links", []):
        if single.get("member") != member["id"]:
            continue
        sr = single.get("reading", {})
        dose = _dose(single.get("dose"), member)
        comparison = single.get("normalization") or ref
        single_norm, _ = _normalize_response(sr, comparison)
        paired = _paired_control(candidate, single)
        first = (normalized or {}).get("reference_id")
        second = (single_norm or {}).get("reference_id")
        first_arm, second_arm = reading_reference(reading), reading_reference(sr)
        declared_single_ref = bool(single.get("normalization"))
        same_reference = ((first_arm and second_arm and first_arm == second_arm)
                          or (first and second and first == second and declared_single_ref)
                          or (not (first_arm or second_arm or first or second)
                              and declared_single_ref and comparison == ref))
        comparable = (normalized and single_norm and same_reference
                      and normalized["method"] == single_norm["method"]
                      and normalized["unsubtracted_basal"] == single_norm["unsubtracted_basal"]
                      and all(normalized["original_values"][key] == single_norm["original_values"][key]
                              for key in ("vehicle", "stimulus_vehicle"))
                      and comparable_reading(reading, sr, require_relative_reference=False))
        valid = bool(paired and comparable and dose and combo_uM and single.get("role") == "single"
                     and single.get("member_ids", [single.get("member")]) == [member["id"]]
                     and _source_complete(sr, single.get("source", {})))
        exact = bool(dose and combo_uM and math.isclose(dose["uM"], combo_uM, rel_tol=1e-9))
        audit_link = {"id": single.get("id"), "dose": single.get("dose"),
                      "dose_uM": dose["uM"] if dose else None, "same_context": paired,
                      "comparable_scale": bool(comparable), "comparable": valid,
                      "relation": "exact" if exact else "other" if dose else "unresolved"}
        links.append(audit_link)
        if valid:
            gathered.append({"id": single.get("id"), "dose": single.get("dose"),
                             "dose_uM": dose["uM"], "normalized": single_norm,
                             "value": single_norm["log2fc"], "source": single["source"],
                             "condition": single["condition"], "original_reading": sr, "exact": exact})
    gathered.sort(key=lambda point: (point["dose_uM"], str(point["id"])))
    return gathered, links


def _conflicting(points):
    return len({point["value"] for point in points}) > 1


def _member_pairing(candidate, member, dose, normalized):
    combo_uM = dose["uM"] if dose else None
    points, links = _reference_options(candidate, member, normalized, combo_uM)
    result = {"tier": "unresolved", "target_uM": combo_uM, "links": links}
    exact = [p for p in points if p["exact"]]
    if exact:
        if _conflicting(exact):
            return {**result, "reason": "conflicting_exact_readouts"}
        return {**result, "tier": "exact_dose", "value": exact[0]["value"], "evidence": exact[0]}
    if candidate["layer"] == "D4":
        return result
    if not points:
        return result
    lower = [p for p in points if p["dose_uM"] < combo_uM]
    upper = [p for p in points if p["dose_uM"] > combo_uM]
    if lower and upper:
        a, b = lower[-1], upper[0]
        for point in (a, b):
            same_dose = [p for p in points if math.isclose(p["dose_uM"], point["dose_uM"], rel_tol=1e-9)]
            if _conflicting(same_dose):
                return {**result, "reason": "conflicting_bracket_readouts"}
        weight = (math.log(combo_uM) - math.log(a["dose_uM"])) / (
            math.log(b["dose_uM"]) - math.log(a["dose_uM"]))
        return {**result, "tier": "interpolated_dose", "lower": a, "upper": b,
                "lower_uM": a["dose_uM"], "upper_uM": b["dose_uM"], "upper_weight": weight,
                "value": (1 - weight) * a["value"] + weight * b["value"],
                "algorithm": "linear log2 response on log concentration"}
    return {**result, "tier": "same_experiment_diff_dose", "anchors": points, "value": None}


def _named_tool(member, layer):
    evidence = member.get("evidence") or {}
    typ = str(member.get("material_type") or "").casefold()
    name = member.get("name")
    if not (isinstance(name, str) and name.strip() and evidence):
        return False
    if layer == "D4":
        return (member.get("named_tool_verified") is True
                or (typ in {"chemical", "compound", "pure_compound", "protein", "cytokine",
                            "tool_drug", "recombinant_protein", "small_molecule"}
                    and isinstance(evidence, dict) and (evidence.get("source_material") or
                                                        evidence.get("primary_material"))))
    return layer == "D3" and typ in {"pure_compound", "small_molecule", "compound"} and (
        member.get("pure_material_verified") is True or typ == "pure_compound")


def _identity_gate(candidate, members, seeds, pairing):
    layer = candidate["layer"]
    details, has_chem, hard_failure = [], [], False
    seed_keys = {seed["inchikey"] for seed in seeds.values() if seed.get("inchikey")}
    d3_core = any(m.get("inchikey") in seed_keys or (not seed_keys and m.get("seed_hint"))
                  or m.get("core_seed_verified") is True for m, error, _ in members if not error)
    d3_inner = layer == "D3" and bool(members) and all(
        not error and material.get("natural") and
        (material.get("family") or material.get("families") or material.get("seed_hint"))
        for material, error, _ in members)
    circle = ("inner" if d3_inner else "outer" if d3_core else None) if layer == "D3" else None
    for member, error, hard in members:
        possible = not error and member.get("has_chem") is not False
        available = possible and layer != "D4"
        neighbors = []
        if layer == "D1" and not error:
            neighbors = _neighbor(member, seeds)
            if not neighbors:
                error = "seed_proximity_not_verified"
                available = False
            elif not available:
                error = "d1_requires_chemical_branch"
        if layer == "D3" and not d3_inner:
            if not d3_core:
                error = error or "outer_circle_core_member_unverified"
                available = False
            elif not hard and (not error or _named_tool(member, layer)):
                if pairing.get(member["id"], {}).get("tier", "unresolved") != "unresolved":
                    error = None
                else:
                    error = error or "outer_circle_same_experiment_single_unverified"
        if (layer == "D4" and error and not hard and _named_tool(member, layer)
                and pairing.get(member["id"], {}).get("tier") == "exact_dose"):
            error = None
        hard_failure |= hard
        has_chem.append(bool(available))
        details.append({"member": member["id"], "inchikey": member.get("inchikey"),
                        "has_chem": bool(available), "reason": error, "neighbors": neighbors,
                        "material_evidence": member.get("evidence"),
                        "catalog_evidence": member.get("catalog_evidence"),
                        "original_salt": member.get("salt_form") or member.get("raw_smiles"),
                        "parent_stoichiometry": member.get("parent_stoichiometry")})
    if members and all(not row["reason"] for row in details):
        return outcome("pass", "required_material_identity_and_branch_verified", details), has_chem, circle
    return outcome("fail" if hard_failure else "hold", "material_identity_or_branch_unresolved",
                   details), has_chem, circle


def evaluate_calibrated(candidate, *, identity_catalog=None, seed_structures=None):
    layer = candidate["layer"]
    seed_structures = seed_structures or {}
    reading, ref = candidate.get("reading", {}), candidate.get("normalization", {})
    source = candidate.get("source", {})
    identities = [_material_identity(m, identity_catalog or {}) for m in candidate.get("members", [])]
    members = [m for m, _, _ in identities]
    potency_method, potency, potency_error = _potency(candidate)
    doses = [_dose(m.get("dose"), m) if not potency_method else None for m in members]
    if potency_method:
        normalized, error = _potency_normalization(candidate, potency_method, potency, potency_error)
        qc2 = outcome("hold" if potency_error else "pass", potency_error or potency_method, potency)
    else:
        normalized, error = _normalize_response(reading, ref)
        fixed = bool(doses) and all(dose is not None for dose in doses)
        qc2 = outcome("pass" if fixed else "hold",
                      "positive_molar_dose" if fixed else "dose_zero_missing_or_unconvertible", doses)
    paired = layer in {"D3", "D4"}
    pairing = {m["id"]: _member_pairing(candidate, m, dose, normalized)
               for m, dose in zip(members, doses)} if paired else {}
    tiers = {entry["tier"] for entry in pairing.values()}
    tier = None
    if paired:
        if len(pairing) == len(members) and pairing and "unresolved" not in tiers:
            tier = next(t for t in ("same_experiment_diff_dose", "interpolated_dose", "exact_dose") if t in tiers)
        else:
            cross_study = any(_cross_study(candidate, single) for single in candidate.get("single_links", []))
            tier = "formula_only" if cross_study or candidate.get("learning") == "formula_only" else "unresolved"
    usable_tier = tier in {"exact_dose", "interpolated_dose", "same_experiment_diff_dose"}
    qc1, has_chem, circle = _identity_gate(candidate, identities, seed_structures, pairing)
    traced = _source_complete(reading, source, inactive=potency_method == "assay_inactive")
    checks = {
        "QC-1": qc1,
        "QC-2": qc2,
        "QC-3": _viability(candidate, members, doses, potency_method, potency),
        "QC-4": outcome("hold" if error else "pass", error or "verified_explicit_reference", normalized or ref),
        "QC-5": outcome("pass" if usable_tier else "hold", tier, pairing) if paired else
                outcome("not_applicable", "single_agent"),
        "QC-6": outcome("pass" if traced else "hold",
                        "primary_value_linked" if traced else "primary_value_statistic_or_locator_unverified", source),
    }
    scope = candidate.get("scope_status", "eligible")
    if layer == "D1" and scope == "natural_or_semisynthetic_origin_unproved":
        scope = "eligible"
    if layer == "D3" and scope == "non_binary" and len(members) == 3:
        scope = "eligible"
    if layer == "D4" and candidate.get("endpoint", {}).get("immune_gene_or_protein") is False:
        scope = "endpoint_identity_unresolved"
    qualified = scope == "eligible" and all(item["status"] in PASS for item in checks.values())
    residual_available = qualified and tier in {"exact_dose", "interpolated_dose"}
    b1 = sum(p["value"] for p in pairing.values()) if residual_available else None
    return {"id": candidate["id"], "layer": layer, "qc_profile": PROFILE, "qc_version": QC_VERSION,
            "scope_status": scope, "qualified": qualified, "checks": checks, "dose_uM": doses,
            "normalization": normalized, "scale": normalized["scale"] if normalized else None,
            "potency_head": bool(potency_method), "censor_mask": bool((normalized or {}).get("censor_mask")),
            "pair_tier": tier, "pair_circle": circle, "has_chem": has_chem,
            "member_references": pairing, "b1_available": residual_available, "b1": b1,
            "residual_available": residual_available,
            "residual_label": normalized["log2fc"] - b1 if residual_available else None}
