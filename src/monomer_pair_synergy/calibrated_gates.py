"""Gate denominators calculated from reconciled v2 qualified observations."""

from collections import Counter, defaultdict
from statistics import stdev

from .audit import AXES, dump
from .qc_gate import number

FAMILY_LIMITS = {"analogs": 30, "axis_count": 2, "d1_records": 100}
ROLE_LIMITS = {"own_points": 5, "own_axes_for_anchor": 2, "d3_combinations_for_pair": 1}
COMBINATION_LIMITS = {"pairs": 15, "dose_stimulus_conditions": 50,
                      "combination_readouts": 120, "tier_ab_pairs": 5}
TIERS = {"exact_dose": "A", "interpolated_dose": "B", "same_experiment_diff_dose": "C",
         "formula_only": "formula_only", "unresolved": "no_reference"}
EXACT_TIERS = {"A", "B"}
LOW_LABELS = {"low potency", "weak potency", "low activity", "weakly active"}
ACTIVE_LABELS = {"active", "high potency", "medium potency", "high activity",
                 "moderately active", "equipotent"}


def potency_category(row):
    norm = row["qc"].get("normalization") or {}
    label = " ".join(str(row.get("activity_outcome") or "").casefold().replace("_", " ").split())
    if norm.get("method") == "assay_inactive" or label == "inactive":
        return "inactive"
    if row["qc"].get("censor_mask"):
        return "censored"
    if label in LOW_LABELS:
        return "source_explicit_low_potency"
    if label in ACTIVE_LABELS:
        return "source_active"
    return "unknown"


def family_gate(row_ids, structures, axes, categories, continuous):
    """Use exact lower/upper bounds and sample SD over uncensored pAct values."""
    records = len(row_ids)
    labels = Counter(categories)
    negative = labels["inactive"] + labels["censored"] + labels["source_explicit_low_potency"]
    unknown = labels["unknown"]
    lo, hi = (negative / records, (negative + unknown) / records) if records else (None, None)
    sd = stdev(continuous) if len(continuous) >= 2 else None
    proportion = records > 0 and lo >= .10 and hi <= .90
    dispersion = sd is not None and sd >= .35
    actual = {"analogs": len(structures), "axis_count": len(axes), "d1_records": records}
    failures = [key for key, minimum in FAMILY_LIMITS.items() if actual[key] < minimum]
    if not (proportion or dispersion):
        failures.append("dynamic_range")
    return {**actual, "gate1": not failures, "failed_criteria": failures,
            "analog_structures": sorted(structures), "d1_record_ids": sorted(row_ids),
            "d1_axes": sorted(axes), "labels": dict(sorted(labels.items())), "unknown_reads": unknown,
            "negative_reads": negative, "possible_negative_fraction": [lo, hi],
            "passes_negative_fraction": proportion, "passes_pAct_sd": dispersion,
            "pAct_sample_sd": sd, "pAct_sample_count": len(continuous),
            "passed_dynamic_range_by": [key for key, passed in (
                ("source_labels_conservative_interval", proportion), ("continuous_pAct_sample_sd", dispersion)) if passed]}


def circles(row, seed_keys):
    """Recheck both circles on verified parent structures, independently of the QC circle hint."""
    members = row["members"]
    references = row["qc"]["member_references"]
    keys = [m.get("verified_parent_key") for m in members]
    if len(keys) not in {2, 3} or not all(keys) or len(set(keys)) != len(keys):
        return []
    result = []
    if all(m.get("natural") is True for m in members):
        result.append("inner")
    if seed_keys.intersection(keys) and all(
            TIERS.get(references.get(member["id"], {}).get("tier")) in {"A", "B", "C"}
            for member in members):
        result.append("outer")
    return result


def combination_keys(members):
    """Preserve the association between each mother structure and its molar concentration."""
    parts = tuple(sorted((m["stable_key"], format(m["dose_uM"], ".12g")) for m in members))
    return tuple(k for k, _ in parts), tuple(c for _, c in parts)


def statistics(rows):
    eligible = [r for r in rows if r["stimulus_countable"]]
    totals = {
        "pairs": len({tuple(r["combination_key"]) for r in rows}),
        "dose_stimulus_conditions": len({r["dose_stimulus_key"] for r in eligible}),
        "combination_readouts": len({r["measurement_key"] for r in rows}),
        "tier_ab_pairs": len({tuple(r["combination_key"]) for r in rows if r["tier"] in EXACT_TIERS}),
    }
    return {**totals,
            "independent_experiment_conditions": len({r["experiment_condition_key"] for r in rows}),
            "tier_readouts": dict(sorted(Counter(r["tier"] for r in rows).items())),
            "exact_reference_readouts": sum(r["exact_residual_eligible"] for r in rows),
            "rows_missing_stimulus_key": len(rows) - len(eligible)}


def gate_three(d3):
    rows = []
    seen = set()
    for row in d3:
        identity = row["measurement_key_v2"]
        if row["layer"] != "D3" or not row["circles"] or row["tier"] not in {"A", "B", "C"} or identity in seen:
            continue
        seen.add(identity)
        combo, doses = combination_keys(row["members"])
        c = row["condition"]
        stimulus = c.get("stimulus")
        countable = bool(stimulus) and (not isinstance(stimulus, str) or stimulus.casefold().strip()
                        not in {"documented", "unreported", "unknown", "unresolved"})
        # A specific source-backed stimulus may have been canonically spelled in assembly.
        coarse_key = dump((combo, doses, stimulus)) if countable else None
        condition_key = dump((combo, doses, *(c.get(k) for k in
                             ("study", "experiment", "plate", "model", "time", "stimulus", "fixed_background"))))
        rows.append({"id": row["id"], "combination_key": combo, "dose_uM": [float(d) for d in doses],
                    "member_count": len(combo), "circles": row["circles"], "tier": row["tier"],
                    "exact_residual_eligible": row["exact_residual_eligible"], "B1_eligible": row["B1_eligible"],
                    "original_key": row["original_measurement_key"], "measurement_key": identity,
                    "dose_stimulus_key": coarse_key, "stimulus_countable": countable,
                    "experiment_condition_key": condition_key, "condition": c,
                    "source": {k: row["source"].get(k) for k in ("doi", "locator", "assay_id", "aid", "record_id")}})
    totals = statistics(rows)
    gaps = {key: max(0, minimum - totals[key]) for key, minimum in COMBINATION_LIMITS.items()}
    return {**totals, "thresholds": COMBINATION_LIMITS, "difference_to_threshold": gaps,
            "reaches_threshold": not any(gaps.values()), "rows": rows,
            "by_circle": {k: statistics([r for r in rows if k in r["circles"]]) for k in ("inner", "outer")},
            "dual_circle_readouts": sum(len(r["circles"]) == 2 for r in rows),
            "by_arity": {k: statistics([r for r in rows if predicate(r["member_count"])])
                         for k, predicate in (("binary", lambda n: n == 2), ("low_order", lambda n: n > 2))}}


def roles_for_seed(seed, family_pass, near_ids, own, participation):
    key = seed["inchikey"]
    axes = sorted({r["axis"] for r in own if r["axis"] in AXES})
    point_ids = sorted(r["id"] for r in own)
    points = len(point_ids)
    structure_anchor = bool(key and seed["smiles"] and points)
    paired = sorted({tuple(r["combination_key"]) for r in participation})
    pair_failures = []
    anchor_failures = []
    if not key:
        pair_failures.append("seed_parent_unverified")
        anchor_failures.append("seed_parent_unverified")
    if not (family_pass or structure_anchor):
        pair_failures.append("no_qualified_family_or_own_structure_anchor")
    if not near_ids:
        anchor_failures.append("no_qualified_d1_near_neighbor")
    if points < ROLE_LIMITS["own_points"]:
        pair_failures.append("fewer_than_five_own_points")
        anchor_failures.append("fewer_than_five_own_points")
    if len(axes) < ROLE_LIMITS["own_axes_for_anchor"]:
        anchor_failures.append("fewer_than_two_own_measured_axes")
    if len(paired) < ROLE_LIMITS["d3_combinations_for_pair"]:
        pair_failures.append("no_qualified_d3_combination")
    return {"seed_id": seed["seed_id"], "name": seed["name"], "inchikey": key, "family": seed["family"],
            "smiles": seed["smiles"], "family_gate1": family_pass, "own_structure_anchor": structure_anchor,
            "own_d1_d2_points": points, "own_point_ids": point_ids,
            "own_d1_d2_original_keys": sorted(r["measurement_key"] for r in own),
            "own_measured_axes": axes, "qualified_d1_neighbor_record_ids": sorted(near_ids),
            "participating_d3_row_ids": sorted(r["id"] for r in participation), "participating_combinations": paired,
            "pair_eval_core": not pair_failures, "pair_eval_core_unavailable": pair_failures,
            "anchor_predict_core": not anchor_failures, "anchor_predict_core_unavailable": anchor_failures,
            "zero_d3_extrapolation": not anchor_failures and not paired}


def family_and_roles(qualified, seeds, combination_rows):
    family_rows, seed_neighbors, own, combinations = (defaultdict(dict), defaultdict(set),
                                                       defaultdict(dict), defaultdict(list))
    by_seed = {s["seed_id"]: s for s in seeds}
    for row in (*qualified["D1"], *qualified["D2"]):
        parent = row["members"][0]["verified_parent_key"]
        axis = row["endpoint"].get("axis")
        own[parent].setdefault(row["measurement_key_v2"], {
            "measurement_key": row["measurement_key_v2"], "id": row["id"], "axis": axis})
        if row["layer"] != "D1":
            continue
        for near in row["neighbors"]:
            seed = by_seed[near["seed_id"]]
            if parent == seed["inchikey"]:
                continue
            seed_neighbors[seed["seed_id"]].add(row["id"])
            if seed["family"]:
                family_rows[seed["family"]][row["measurement_key_v2"]] = row
    families = []
    for family in sorted({s["family"] for s in seeds if s["family"]}):
        rows = family_rows[family].values()
        axes = {r["endpoint"]["axis"] for r in rows if r["endpoint"].get("axis") in AXES}
        continuous = [p for r in rows if not r["qc"]["censor_mask"] and
                      number(p := (r["qc"].get("normalization") or {}).get("pAct"))]
        families.append({"family": family, **family_gate(
            [r["id"] for r in rows], {r["members"][0]["verified_parent_key"] for r in rows}, axes,
            [potency_category(r) for r in rows], continuous)})
    passing = {f["family"] for f in families if f["gate1"]}
    for row in combination_rows:
        for key in row["combination_key"]:
            combinations[key].append(row)
    roles = [roles_for_seed(seed, seed["family"] in passing, seed_neighbors[seed["seed_id"]],
                            list(own[seed["inchikey"]].values()), combinations[seed["inchikey"]])
             for seed in seeds]
    return families, roles
