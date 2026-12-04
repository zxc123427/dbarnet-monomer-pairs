"""Replay signed v4 folds for exploratory forecasts and interaction factor projections."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from itertools import islice, product
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, pstdev
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import v4_audit, v4_metrics, v4_training
from .audit import jsonl, tagged, write_table
from .calibrated_ranking import CONFLUENCES
from .calibrated_training import _feature_sets, load_checkpoint
from .dataset import Member, P9, _category, _fingerprints, _hours, _json, _known, _number, _sha
from .reconciled_ranking import coerce_fold
from .tanimoto_kpca import tanimoto_kernel
from .training import TrainingConfig

MODEL = "M-Main"
AXES = ("PGE2_COX2", "NO_INOS", "TNF", "IL1B", "IL6", "NFKB")
MODES = ("bio_assisted", "chem_only")
HUANGQIN = ("BAICALIN", "BAICALEIN", "WOGONIN", "WOGONOSIDE", "OROXYLIN-A")
SHENGDI = ("CATALPOL", "ACTEOSIDE")
DOSES = (1., 5., 20.)
RATIOS = {"1:1": (1., 1.), "1:3": (.5, 1.5), "3:1": (1.5, .5)}
MANIFEST = "ranking_manifest.json"
TABLE = "huangqin_shengdi_forecast.tsv"
SCOPE = "ranking_scope.json"
FACTORS = "interaction_factors_ensemble.json"
EVIDENCE = "forecast_folds.jsonl"
RESULTS = (TABLE, SCOPE, FACTORS)
FILES = (*RESULTS, EVIDENCE, MANIFEST)
MASTER = Path("results/牙龈病网络药理学/master.tsv")
MASTER_SHA = "2cfd494c12cc80d1ae852deae5f1a147439b7f2d7f15fed8ed649dd0ca8ab2a8"
QC3_LIMIT = 50.
MAX_DOSE_FOLD = 2.5
MAX_TIME_GAP_H = 18.
MOUSE_MACROPHAGES = {"raw264.7", "j774a-1", "j774.1"}
MASTER_TARGET_ALIASES = {
    ("P14174", "HGNC:7097"): "MIF", ("P37231", "HGNC:9236"): "PPARG",
}
AXIS_TARGETS = {
    "ALARMIN": ("HMGB1", "MIF"), "NFKB": ("RELA", "NFKBIA"),
    "TNF": ("TNF",), "IL1B": ("IL1B", "NLRP3", "CASP1"), "IL6": ("IL6",),
    "CHEMOKINE": ("CXCL8", "CCL2"), "OX_NRF2": ("NFE2L2", "HMOX1", "PPARG", "NR1H3"),
    "PGE2_COX2": ("PTGS2", "PGE2"), "NO_INOS": ("NOS2", "NO"),
}


@dataclass(frozen=True)
class Treatment:
    kind: str
    keys: tuple
    doses: tuple
    nominal: float
    ratio: str

    @property
    def id(self):
        return tagged("rx", self.keys, self.doses)


def candidates(data):
    roles = {row["seed_id"]: row for row in data.roles}
    selected = {}
    for name in (*HUANGQIN, *SHENGDI):
        row = roles[f"CMP-{name}"]
        key = row["inchikey"]
        if not (row["anchor_predict_core"] and key and row["smiles"]) or key in selected:
            raise ValueError(f"missing or duplicate forecast seed: {name}")
        selected[key] = row
    return selected


def dose_grid(roles):
    keys = {r["seed_id"].removeprefix("CMP-"): key for key, r in roles.items()}
    combinations = [
        *[("core_binary", pair) for pair in product(HUANGQIN, SHENGDI)],
        *[("internal_reference", ("BAICALEIN", partner))
          for partner in ("WOGONIN", "BAICALIN", "OROXYLIN-A")],
        *[("representative_trio", ("BAICALEIN", h, s))
          for h, s in product(("BAICALIN", "WOGONIN"), SHENGDI)],
    ]
    grid = []
    for kind, names in combinations:
        ratios = RATIOS if kind == "core_binary" else ("1:1",)
        for dose, ratio in product(DOSES, ratios):
            multipliers = RATIOS[ratio] if len(names) == 2 else (1., 1., 1.)
            ordered = sorted((keys[name], dose * scale)
                             for name, scale in zip(names, multipliers, strict=True))
            members, doses = zip(*ordered, strict=True)
            if len(set(members)) != len(members):
                raise ValueError("duplicated chemical identity within forecast combination")
            grid.append(Treatment(kind, members, doses, dose, ratio if len(names) == 2 else "1:1:1"))
    if len(grid) != 111 or len({t.id for t in grid}) != len(grid):
        raise ValueError("forecast dose grid lost registered keys")
    return grid


def _label(value):
    return str(value).strip().casefold().replace("μ", "µ") if _known(value) else None


def _match_time(value):
    hours = _hours(value)
    if hours is not None:
        return hours
    # Only strip a documented immediate description of the duration.
    match = re.fullmatch(r"(\d+(?:\.\d+)?\s*h)\s*(?:treatment|\(Griess assay protocol\))",
                         str(value).strip(), flags=re.I)
    return _hours(match[1]) if match else None


def context_key(condition):
    return (_label(condition.get("model")), _label(condition.get("stimulus")),
            _label(condition.get("fixed_background")), _match_time(condition.get("time")))


def _species(condition):
    recorded = _label(condition.get("species"))
    if recorded:
        return {"mus musculus": "mouse", "murine": "mouse", "homo sapiens": "human"}.get(recorded, recorded)
    if _label(condition.get("model")) in MOUSE_MACROPHAGES:
        return "mouse"
    return None


def _condition(row):
    c = row.raw["condition"]
    return {k: c.get(k) for k in ("model", "stimulus", "fixed_background", "species", "time")}


def _anchor_candidate(row, allowed_keys):
    return (row.layer == "D2" and row.axis in P9 and not row.potency
            and len(row.members) == 1 and row.keys[0] in allowed_keys
            and row.members[0].chemical_allowed and row.members[0].dose_uM > 0)


def select_context(data, roles, train_ids):
    """Select the highest-frequency supported LPS macrophage condition with target D2 anchors."""
    by_context = defaultdict(list)
    for rid in sorted(train_ids):
        row = data.observations[rid]
        condition = _condition(row)
        key = context_key(condition)
        if row.layer in {"D2", "D3"} and row.axis in AXES and key[0] and key[1]:
            by_context[key].append(row)
    choices = []
    for key, rows in by_context.items():
        anchors = [r for r in rows if _anchor_candidate(r, roles) and not r.scale.inverse_reason]
        if not anchors:
            continue
        independent = {row.original_key for row in rows}
        exact_slots = {(r.keys[0], r.axis, r.members[0].dose_uM) for r in anchors}
        lps_macrophage = key[0] in MOUSE_MACROPHAGES and key[1].startswith("lps")
        score = (-int(lps_macrophage), -len(independent), -len(exact_slots), _json(key))
        choices.append((score, key, rows, anchors))
    if not choices:
        raise ValueError("no signed inflammatory context with D2 coverage")
    choices.sort(key=lambda choice: choice[0])
    _, key, rows, anchors = choices[0]
    # Use exact recorded categorical tokens for the trained context encoder.
    exemplar = min(rows, key=lambda row: (_hours(_condition(row)["time"]) is None, row.id))
    condition = _condition(exemplar)
    recorded_species = condition["species"]
    condition["species"] = _species(condition)
    condition["time"] = f"{key[-1]:g} h" if key[-1] is not None else "unspecified"
    support = {axis: {
        "independent_observations": len({r.original_key for r in rows if r.axis == axis}),
        "observation_ids": [r.id for r in rows if r.axis == axis],
        "target_d2_ids": [r.id for r in anchors if r.axis == axis],
    } for axis in AXES}
    return condition, {
        "condition_id": tagged("forecast-context", key, condition["species"]),
        "condition": condition,
        "representative_observation_id": exemplar.id,
        "documented_species_value": recorded_species,
        "species_basis": "reported" if recorded_species else "recognized_cell_line" if condition["species"] else "unspecified",
        "time_bucket": condition["time"],
        "time_basis": "unspecified_no_parsed_duration" if key[-1] is None else "documented_duration",
        "original_time_values": [{"observation_id": r.id, "time": _condition(r)["time"],
                                  "basis": "measured_duration" if _hours(_condition(r)["time"]) is not None
                                  else "duration_in_protocol_label" if key[-1] is not None else "unspecified"}
                                 for r in rows],
        "axis_support": support,
        "selection_candidates": [{"key": k, "lps_macrophage": score[0] < 0,
                                  "independent_observations": -score[1], "target_d2_slots": -score[2]}
                                 for score, k, _, _ in choices],
    }


def _match_context(source, target):
    left, right = context_key(source), context_key(target)
    if left == right and _species(source) == _species(target):
        return 0, 0.
    same_cell = left[0] == right[0]
    if left[2] != right[2] or _species(source) != _species(target):
        return None
    if left[-1] is None or right[-1] is None:
        return None  # An unspecified duration is not a measured time difference.
    gap = abs(left[-1] - right[-1])
    if gap > MAX_TIME_GAP_H:
        return None
    same_lps_system = (
        all(k[1] and k[1].startswith("lps") for k in (left, right))
        and all("+" not in k[1] for k in (left, right))
    )
    if same_cell and left[1] == right[1]:
        return 1, gap
    if same_cell and same_lps_system:
        return 2, gap
    if same_lps_system and left[0] in MOUSE_MACROPHAGES and right[0] in MOUSE_MACROPHAGES:
        return 3, gap
    return None


def _signature(row):
    endpoint = row.raw["endpoint"]
    return (row.endpoint.casefold(), tuple(sorted(endpoint.get("measurement_layers") or ())),
            _label(endpoint.get("method")), _label(row.scale.unit), row.scale.method)


def _anchor_source(row, target, dose):
    c = _condition(row)
    hours, target_hours = _match_time(c["time"]), _match_time(target["time"])
    source_dose = row.members[0].dose_uM
    return {
        "observation_id": row.id, "original_measurement_key": row.original_key,
        "axis": row.axis, "condition": c, "source": row.raw["source"],
        "time_gap_h": abs(hours - target_hours) if hours is not None and target_hours is not None else None,
        "dose_uM": source_dose, "dose_gap_uM": source_dose - dose, "dose_fold": source_dose / dose,
        "scale_signature": _signature(row), "log2fc": row.scale.value,
    }


def choose_anchor(rows, target, dose):
    """Select a fold-visible D2 point or a bounded, same-series log-dose interpolation."""
    groups = defaultdict(list)
    rejected = Counter()
    for row in rows:
        source = _condition(row)
        matched = _match_context(source, target)
        if matched is None:
            rejected["incomparable_cell_stimulus_or_time"] += 1
            continue
        if row.scale.inverse_reason or not math.isfinite(row.scale.value) or not row.scale.unit:
            rejected["clipped_censored_or_unusable_response"] += 1
            continue
        amount = row.members[0].dose_uM
        gap = abs(math.log(amount / dose))
        if gap > math.log(MAX_DOSE_FOLD) + 1e-12:
            rejected["outside_dose_bound"] += 1
            continue
        groups[matched].append((amount, gap, row))

    options = defaultdict(list)
    for (family, time_gap), points in groups.items():
        series = defaultdict(list)
        for amount, gap, row in points:
            category = "exact" if family == 0 and gap <= 1e-12 else "observed_point"
            if category == "exact":
                order = (family, 0, time_gap, 0.)
            else:
                order = (family, 1 if gap <= 1e-12 else 3, time_gap, round(gap, 10))
            options[order].append((category, row.scale.value, (row,)))
            c = row.raw["condition"]
            normalization = row.raw.get("qc_normalized", {})
            reference = normalization.get("reference_id")
            if not _known(reference):
                reference = row.raw.get("reading", {}).get("comparator_arm_id")
            if isinstance(reference, str) and _known(reference):
                series[(row.study, c.get("experiment"), c.get("batch"), c.get("plate"),
                        context_key(c), reference.strip(), _signature(row))].append((amount, row))
        for entries in series.values():
            lower = max((amount for amount, _ in entries if amount < dose), default=None)
            upper = min((amount for amount, _ in entries if amount > dose), default=None)
            if lower is None or upper is None:
                continue
            lower_rows = [r for amount, r in entries if amount == lower]
            upper_rows = [r for amount, r in entries if amount == upper]
            low_values = {r.scale.value for r in lower_rows}
            high_values = {r.scale.value for r in upper_rows}
            frac = math.log(dose / lower) / math.log(upper / lower)
            order = (family, 2, time_gap, round(math.log(upper / lower), 10))
            for low, high in product(sorted(low_values), sorted(high_values)):
                picked = tuple(r for r in lower_rows if r.scale.value == low) + tuple(
                    r for r in upper_rows if r.scale.value == high)
                options[order].append(("interpolated_log_dose", (1 - frac) * low + frac * high, picked))

    if not options:
        return {"match": "masked", "reason": "no_compatible_fold_visible_d2", "excluded": dict(rejected)}
    order = min(options)
    selected = options[order]
    readings = {row.id: row for _, _, option in selected for row in option}
    sources = [_anchor_source(row, target, dose) for _, row in sorted(readings.items())]
    signatures = {_signature(row) for row in readings.values()}
    values = [value for _, value, _ in selected]
    if len(signatures) != 1 or max(values) - min(values) > 1e-8:
        return {"match": "masked",
                "reason": "incomparable_response_signatures" if len(signatures) != 1 else "same_priority_response_conflict",
                "sources": sources}
    match = selected[0][0]
    return {
        "match": match, "value": fmean(values), "sources": sources,
        "context_level": ("exact", "same_cell_same_stimulus", "same_cell_lps_concentration_transfer",
                          "same_species_lps_macrophage_cell_transfer")[order[0]],
        "time_transfer": any(bool(s["time_gap_h"]) for s in sources),
        "dose_transfer": match != "interpolated_log_dose" and any(
            not math.isclose(s["dose_fold"], 1., abs_tol=1e-12) for s in sources),
        "interpolated_dose": match == "interpolated_log_dose",
    }


def _ordered_doses(keys, doses):
    return tuple(sorted(zip(keys, doses, strict=True)))


def _same_context(source, target):
    return context_key(source) == context_key(target) and _species(source) == _species(target)


def _qc_conflicts(root, run, roles, condition):
    relevant = []
    for row in jsonl(run / "audit" / "qc_ledger_v4.jsonl"):
        check = row["checks"]["QC-3"]
        if check["status"] != "fail" or not row["member_keys"] or set(row["member_keys"]) - roles.keys():
            continue
        coord = json.loads(row["coordinate_key"])
        source_condition = dict(zip(("model", "species", "time", "stimulus", "fixed_background"), coord[3:8],
                                    strict=True))
        if _label(source_condition["model"]) != _label(condition["model"]):
            continue
        source_path = root / row["input_path"]
        with source_path.open(encoding="utf-8") as handle:
            candidate = json.loads(next(islice(handle, row["input_line"] - 1, row["input_line"])))
        quality = candidate.get("quality", {})
        relevant.append({
            "observation_id": row["id"], "layer": row["layer"],
            "members": _ordered_doses(row["member_keys"], row["dose_uM"]),
            "condition": source_condition, "same_standard_context": _same_context(source_condition, condition),
            "axis": row["endpoint_axis"], "reason": check["reason"], "source": row["source"],
            "source_record": {"path": row["input_path"], "line": row["input_line"]},
            "source_flags": {key: quality[key] for key in ("cytotoxic", "artifact", "mode") if key in quality},
            "viability": quality.get("viability"),
        })
        if len(row["member_keys"]) > 1:
            relevant[-1]["viability_member_order"] = row["member_keys"]
    return relevant


def dose_evidence(treatment, condition, direct, conflicts):
    requested = tuple(zip(treatment.keys, treatment.doses, strict=True))
    applicable = []
    other_dose_measurements = []
    for row in direct:
        if not _same_context(_condition(row), condition):
            continue
        qc3 = row.raw["qc"]["checks"]["QC-3"]
        if qc3["reason"] != "verified_viability_ge_80":
            continue
        for item in qc3.get("evidence") or ():
            tested = _ordered_doses(row.keys, item["member_uM"])
            observation = {"id": row.id, "condition": _condition(row), "tested_member_uM": tested,
                           "percent": item["percent"], "source": item["evidence"]}
            if all(have >= want for (_, have), (_, want) in zip(tested, requested, strict=True)):
                applicable.append(observation)
            else:
                other_dose_measurements.append(observation)
    warnings = []
    measured_in_conflict_at_requested_dose = False
    for row in conflicts:
        if not row["same_standard_context"]:
            continue
        observed = tuple(row["members"])
        if tuple(key for key, _ in observed) == treatment.keys:
            exact_measured_point = False
            points = row.get("viability") or ()
            if isinstance(points, dict):
                points = (points,)
            for point in points:
                doses = point.get("member_uM") or ()
                percent = point.get("percent")
                if (point.get("same_system") is not True or not point.get("evidence")
                        or not _number(percent) or percent < 0
                        or len(doses) != len(requested) or not all(_number(d) and d > 0 for d in doses)):
                    continue
                order = row.get("viability_member_order", treatment.keys)
                tested = _ordered_doses(order, doses)
                if tested == requested:
                    exact_measured_point = True
                else:
                    other_dose_measurements.append({
                        "id": row.get("observation_id"), "condition": row.get("condition", condition),
                        "tested_member_uM": tested, "percent": percent, "source": point["evidence"],
                        "qc3_reason": row["reason"],
                    })
            if observed == requested or exact_measured_point:
                warnings.append(row | {"dose_relation": "exact_combination_dose"})
                measured_in_conflict_at_requested_dose |= exact_measured_point
        elif len(observed) == 1 and observed[0][0] in treatment.keys:
            key, tested = observed[0]
            target = dict(requested)[key]
            if tested is not None and (target == tested or
                    target > tested and (row.get("source_flags", {}).get("cytotoxic") is True
                                         or row["reason"] == "viability_below_80_percent")):
                warnings.append(row | {"dose_relation": "exact_member_dose" if target == tested else
                                       "lower_dose_member_cytotoxicity_warning"})
    combo_failure = any(row["dose_relation"] == "exact_combination_dose" for row in warnings)
    combo_measured = bool(applicable) or measured_in_conflict_at_requested_dose
    if warnings:
        status = "documented_combo_conflict" if combo_failure else "member_qc_conflict_combo_unknown"
    elif applicable:
        status = "verified_viability_ge_80"
    elif all(dose <= QC3_LIMIT for dose in treatment.doses):
        status = "assumed_nontoxic_low_uM_combo_unknown"
    else:
        status = "no_applicable_viability_measure"
    return {
        "dose_evidence_status": status, "dose_evidence_source": "synthetic_grid_and_reconciled_QC-3",
        "qc3_low_dose_limit_uM_per_member": QC3_LIMIT,
        "applicable_combo_viability_measured": combo_measured,
        "same_combo_cell_condition_viability_measured": bool(other_dose_measurements) or combo_measured,
        "combo_viability_support": applicable, "other_combo_viability_in_context": other_dose_measurements,
        "qc3_conflicts": warnings,
    }


def combination_evidence(treatment, condition, by_combo):
    direct = by_combo.get(treatment.keys, ())
    matched = [row.id for row in direct if _same_context(_condition(row), condition)]
    label = "zero_d3_extrapolation"
    if direct:
        label = "direct_d3_context_support" if matched else "direct_d3_other_context_only"
    return {
        "d3_evidence_status": label,
        "qualified_full_combination_d3_ids": [r.id for r in direct],
        "qualified_full_combination_context_d3_ids": matched,
        "direct_d3_conditions": [{"id": r.id, "condition": _condition(r),
                                  "doses_uM": _ordered_doses(r.keys, (m.dose_uM for m in r.members))}
                                 for r in direct],
    }


def gate_label(eligibility):
    # The qualifying model may differ from the one actually used for these forecasts.
    eligible = eligibility["by_model"][MODEL]["rank_eligible"]
    if not isinstance(eligible, bool):
        raise ValueError("M-Main qualification must be Boolean")
    return "formal_qualified" if eligible else "exploratory_mechanism_forecast"


def d3_domain(member_keys, d3_rows, bits):
    # D3 identity presence uses the partition's rows; similarity needs verified fingerprintable structures.
    incidence = defaultdict(list)
    members = {}
    for row in d3_rows:
        for member in row.members:
            incidence[member.key].append(row.id)
            if member.chemical_allowed:
                members[member.key] = member
    keys = sorted(members)
    for key in keys:
        if key not in bits:
            bits[key] = _fingerprints([members[key]])[0]
    if not keys:
        raise ValueError("no structured D3 members in fold training")
    scores = tanimoto_kernel(np.stack([bits[key] for key in member_keys]), np.stack([bits[k] for k in keys]))
    result = {}
    for key, similarities in zip(member_keys, scores, strict=True):
        options = [(float(similarity), other) for other, similarity in zip(keys, similarities, strict=True)
                   if other != key]
        score, neighbor = min(options, key=lambda item: (-item[0], item[1]))
        result[key] = {"nearest_key": neighbor, "tanimoto": score,
                       "nearest_d3_observation_ids": sorted(incidence[neighbor]),
                       "same_identity_in_training_d3": key in incidence,
                       "same_identity_training_d3_ids": sorted(incidence[key])}
    return result, keys


def fold_anchors(data, features, roles, grid, condition):
    allowed = set(roles) - set(features.fold.blind_keys)
    observed = defaultdict(list)
    for rid in features.fit_ids:
        row = data.observations[rid]
        if _anchor_candidate(row, allowed):
            observed[(row.keys[0], row.axis)].append(row)
    slots = sorted({slot for treatment in grid for slot in zip(treatment.keys, treatment.doses, strict=True)})
    return {key: {format(dose, "g"): {
        axis: choose_anchor(observed[(key, axis)], condition, dose) for axis in P9
    } for member, dose in slots if member == key} for key in sorted(roles)}


def model_inputs(treatments, chemistry, features, condition, mode, *, anchors=None):
    width = max(len(t.keys) for t in treatments)
    count = len(treatments)
    chemical = np.zeros((count, width, features.chem_dim), dtype=np.float32)
    values = np.zeros((count, width, len(P9)), dtype=np.float32)
    measured = np.zeros_like(values, dtype=bool)
    doses = np.zeros((count, width), dtype=np.float32)
    valid = np.zeros_like(doses, dtype=bool)
    for i, treatment in enumerate(treatments):
        for j, (key, dose) in enumerate(zip(treatment.keys, treatment.doses, strict=True)):
            chemical[i, j], doses[i, j], valid[i, j] = chemistry[key], dose, True
            if mode == "bio_assisted":
                for col, axis in enumerate(P9):
                    anchor = anchors[key][format(dose, "g")][axis]
                    if anchor["match"] != "masked":
                        values[i, j, col] = anchor["value"]
                        measured[i, j, col] = True
    return {
        "x_chem": torch.from_numpy(chemical), "has_chem": torch.from_numpy(valid.copy()),
        "s_bio": torch.from_numpy(values), "m_bio": torch.from_numpy(measured),
        "dose_uM": torch.from_numpy(doses), "valid_mask": torch.from_numpy(valid),
        "ctx_vec": torch.from_numpy(np.tile(features.context_vector(condition), (count, 1))),
    }


@torch.no_grad()
def fold_forecast(features, model, members, condition, grid, anchors):
    chemistry = {key: features._chem(member) for key, member in members.items()}
    if any(value is None for value in chemistry.values()):
        raise ValueError(f"candidate lacks fold chemistry: {features.fold.id}")
    predictions = defaultdict(dict)
    by_width = {n: [t for t in grid if len(t.keys) == n] for n in (2, 3)}
    for mode in MODES:
        for treatments in by_width.values():
            # The chemistry mode never takes measured responses, even as unused tensor values.
            inputs = model_inputs(treatments, chemistry, features, condition, mode,
                                  anchors=anchors if mode == "bio_assisted" else None)
            outputs = model(**inputs, eval_mode=mode)
            expected = (len(treatments), len(P9))
            for field in ("y_comb", "delta_y_pred"):
                if outputs[field].shape != expected or not torch.isfinite(outputs[field]).all():
                    raise ValueError(f"invalid {field} from fold {features.fold.id}")
            torch.testing.assert_close(outputs["delta_y_pred"], outputs["y_comb"] - outputs["y_add_pred"],
                                       rtol=0, atol=0)
            masks = inputs["m_bio"].tolist()
            for i, treatment in enumerate(treatments):
                for j, (key, dose) in enumerate(zip(treatment.keys, treatment.doses, strict=True)):
                    expected_mask = (
                        [anchors[key][format(dose, "g")][axis]["match"] != "masked" for axis in P9]
                        if mode == "bio_assisted" else [False] * len(P9)
                    )
                    if masks[i][j] != expected_mask:
                        raise ValueError("inference mask differs from audited anchor evidence")
                predictions[treatment.id][mode] = {
                    "y_comb": outputs["y_comb"][i].tolist(),
                    "delta_y_pred": outputs["delta_y_pred"][i].tolist(),
                    "input_bio_mask": masks[i],
                }
    return predictions


def project(matrix):
    return [{name: fmean(abs(row[P9.index(axis)]) for axis in axes) for name, axes in CONFLUENCES.items()}
            for row in matrix]


def _network_master(path):
    if _sha(path) != MASTER_SHA:
        raise ValueError(f"network master SHA256 differs from the frozen input: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    evidence = {}
    for axis, targets in AXIS_TARGETS.items():
        matches = {target: [] for target in targets}
        for line, row in enumerate(rows, 2):
            raw_target = row["target_original"]
            target = MASTER_TARGET_ALIASES.get((raw_target, row["hgnc_id"]), raw_target)
            if target in matches:
                matches[target].append({key: row[key] for key in (
                    "master_id", "compound_id", "compound_inchikey", "phenotype_id", "mechanism_id",
                    "hgnc_id", "target_original", "pathway_id", "joint_evidence_ids", "gap_id", "row_scope",
                )} | {"line": line})
        evidence[axis] = {"matches": matches, "missing_targets": [target for target in targets if not matches[target]]}
    return {
        "path": str(path), "sha256": MASTER_SHA, "rows": len(rows), "axis_evidence": evidence,
        "match_rule": "Exact target_original symbol or explicitly identified accession and HGNC pair; "
                      "original row scope and gap ID retained.",
        "accession_hgnc_aliases": [{"accession": accession, "hgnc_id": hgnc, "target": symbol}
                                   for (accession, hgnc), symbol in MASTER_TARGET_ALIASES.items()],
    }


def factor_summary(folds, network):
    matrices = np.array([record["raw_matrix"] for record in folds], dtype=float)
    if matrices.shape != (len(folds), 4, len(P9)) or not np.isfinite(matrices).all():
        raise ValueError("invalid M-Main 4×9 raw factors")
    magnitudes = np.abs(matrices)
    fold_axis_magnitudes = magnitudes.mean(axis=1)
    axis_magnitudes = dict(zip(P9, fold_axis_magnitudes.mean(axis=0).tolist(), strict=True))
    fold_projections = np.array([[fmean(row[name] for row in record["confluence_projection"])
                                  for name in CONFLUENCES] for record in folds])
    return {
        "schema": "monomer_pair_interaction_factors_v4", "model": MODEL, "axis_order": P9,
        "network_confluences": CONFLUENCES, "network_master": network, "folds": folds,
        "alignment": "None. Fold-local factor indices and signs are unidentified across fits.",
        "projection": "Arithmetic mean of absolute coefficients over the axes of each confluence for each "
                      "fold-local factor. Each fold then averages its four factor magnitudes.",
        "ensemble_mean_absolute_coefficient_by_axis": axis_magnitudes,
        "ensemble_mean_absolute_coefficient_by_confluence": dict(zip(
            CONFLUENCES, fold_projections.mean(axis=0).tolist(), strict=True)),
        "ensemble_population_sd_of_fold_confluence_magnitude": dict(zip(
            CONFLUENCES, fold_projections.std(axis=0).tolist(), strict=True)),
        "interpretation": "The raw matrix is the learned symmetric product projection. Absolute, "
                          "permutation-invariant summaries compare factor loadings with the mapped evidence groups. "
                          "They do not identify pathway direction, target engagement or causal effects.",
    }


def _domain_summary(treatment, folds):
    result = {}
    for key in treatment.keys:
        domains = [fold["d3_domain"][key] for fold in folds]
        similarities = [record["tanimoto"] for record in domains]
        result[key] = {
            "min_tanimoto": min(similarities), "mean_tanimoto": fmean(similarities),
            "max_tanimoto": max(similarities),
            "nearest_key_fold_counts": dict(Counter(record["nearest_key"] for record in domains)),
            "same_identity_fold_count": sum(record["same_identity_in_training_d3"] for record in domains),
        }
    return result


def _summarize(grid, condition, scope, folds, by_combo, roles, conflicts, label, threshold):
    rows = []
    for treatment in grid:
        domain = _domain_summary(treatment, folds)
        min_similarity = min(record["min_tanimoto"] for record in domain.values())
        combination = combination_evidence(treatment, condition, by_combo)
        base = {
            "treatment_id": treatment.id, "combination_kind": treatment.kind,
            "members": treatment.keys, "member_names": [roles[key]["name"] for key in treatment.keys],
            "member_seed_ids": [roles[key]["seed_id"] for key in treatment.keys],
            "member_evidence_roles": [{role: roles[key][role] for role in (
                "anchor_predict_core", "pair_eval_core", "zero_d3_extrapolation"
            )} for key in treatment.keys],
            "nominal_dose_uM": treatment.nominal, "total_dose_uM": sum(treatment.doses),
            "doses_uM": treatment.doses, "ratio": treatment.ratio,
            "condition_id": scope["condition_id"], "condition": condition,
            "forecast_status": label, "model": MODEL, **combination,
            **dose_evidence(treatment, condition, by_combo.get(treatment.keys, ()), conflicts),
            "member_d3_domain": domain, "min_member_nearest_tanimoto": min_similarity,
            "low_confidence_extrapolation": min_similarity < threshold,
            "effective_fold_count": len(folds),
            "seed_fold_counts": dict(Counter(fold["seed"] for fold in folds)),
        }
        matched_ids = set(combination["qualified_full_combination_context_d3_ids"])
        base["direct_context_training_fold_count"] = sum(
            bool(matched_ids.intersection(fold["train_d3_ids"])) for fold in folds)
        evidence = [fold["predictions"][treatment.id] for fold in folds]
        for mode in MODES:
            entries = [s[mode] for s in evidence]
            mode_changes = [any(abs(a - b) > 1e-7 for a, b in zip(
                rec["bio_assisted"]["y_comb"], rec["chem_only"]["y_comb"], strict=True)) for rec in evidence]
            for axis in AXES:
                col = P9.index(axis)
                absolute = [entry["y_comb"][col] for entry in entries]
                delta = [entry["delta_y_pred"][col] for entry in entries]
                axis_folds = sum(any(member[col] for member in entry["input_bio_mask"]) for entry in entries)
                any_folds = sum(any(any(member) for member in entry["input_bio_mask"]) for entry in entries)
                rows.append(base | {
                    "mode": mode, "endpoint": axis, "scale": "log2_response_vs_stimulus_control",
                    "predicted_log2fc": fmean(absolute), "predicted_log2fc_sd": pstdev(absolute),
                    "predicted_residual_log2fc": fmean(delta), "predicted_residual_log2fc_sd": pstdev(delta),
                    "axis_input_anchor_fold_count": axis_folds, "any_input_anchor_fold_count": any_folds,
                    "bio_changed_prediction_fold_count": sum(mode_changes) if mode == "bio_assisted" else 0,
                    "bio_changed_axis_fold_count": sum(abs(rec["bio_assisted"]["y_comb"][col] -
                                                          rec["chem_only"]["y_comb"][col]) > 1e-7
                                                       for rec in evidence) if mode == "bio_assisted" else 0,
                    "anchor_status": ("chemistry_only" if mode == "chem_only" else
                                      "assisted_across_folds" if any_folds == len(entries) else
                                      "partially_assisted" if any_folds else "chemical_fallback_no_compatible_d2"),
                })
    return rank_rows(rows)


def rank_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition_id"], row["nominal_dose_uM"], row["mode"], row["endpoint"])].append(row)
    ordered = []
    for _, group in sorted(groups.items()):
        group.sort(key=lambda row: (row["predicted_log2fc"], row["members"], row["doses_uM"]))
        previous = None
        for i, row in enumerate(group, 1):
            score = row["predicted_log2fc"]
            if score != previous:
                rank = i
            previous = score
            row["model_effect_rank"] = rank
        ordered.extend(group)
    return ordered


def _ensemble(data, records, protocol, output, receipts, roles, condition, grid):
    planned, _ = v4_training._plan(data)
    canonical = {(fold.seed, fold.id): fold for fold in planned if fold.strategy == "split-1"}
    scoped = [record for record in records if record["fold"]["strategy"] == "split-1"]
    if len(scoped) != len(canonical):
        raise ValueError("saved Split-1 fold count differs from canonical reconstruction")
    members = {key: Member(row["seed_id"], key, 0., True, {"smiles": row["smiles"]})
               for key, row in roles.items()}
    bits = dict(zip(members, _fingerprints(members.values()), strict=True))
    config = TrainingConfig(**protocol["config"])
    factors, folds, omitted = [], [], []
    available, seen, context_seen = set(), set(), set()
    for record in sorted(scoped, key=lambda r: (r["fold"]["seed"], r["fold"]["id"])):
        saved = coerce_fold(record["fold"])
        identity = saved.seed, saved.id
        fold = canonical[identity]
        if identity in seen or _json(vars(saved)) != _json(vars(fold)):
            raise ValueError(f"unexpected saved Split-1 fold: {identity}")
        seen.add(identity)
        summary = record["models"][MODEL]
        if summary["status"] != "trained":
            omitted.append({"seed": fold.seed, "fold": fold.id, "status": summary["status"],
                            "reasons": summary.get("reasons", ())})
            continue
        features = _feature_sets(data, fold)["shared"]
        context_seen.update(features.fit_ids)
        name = summary["checkpoint"]
        if Path(name).parent != Path("checkpoints") or name in available:
            raise ValueError(f"invalid or repeated M-Main checkpoint registration: {name}")
        path = output / name
        digest = receipts["files"][name]
        if _sha(path) != digest:
            raise ValueError(f"checkpoint digest changed before load: {name}")
        available.add(name)
        model = load_checkpoint(path, features, MODEL, config, synthetic=False)
        source = {"seed": fold.seed, "fold": fold.id, "model": MODEL,
                  "checkpoint": name, "checkpoint_sha256": digest}
        matrix = model.interaction_factors().tolist()
        if model.concept_axes != P9 or len(matrix) != 4 or any(len(row) != len(P9) for row in matrix):
            raise ValueError(f"unexpected interaction factor axes: {fold.id}")
        factors.append(source | {"raw_matrix": matrix, "confluence_projection": project(matrix)})

        d3_ids = [rid for rid in fold.train if data.observations[rid].layer == "D3"]
        domains, domain_keys = d3_domain(tuple(members), (data.observations[r] for r in d3_ids), bits)
        anchors = fold_anchors(data, features, roles, grid, condition)
        predictions = fold_forecast(features, model, members, condition, grid, anchors)
        support_ids = [rid for rid in features.fit_ids if
                       _same_context(_condition(data.observations[rid]), condition)]
        folds.append(source | {
            "condition_vector": features.context_vector(condition).tolist(),
            "standard_context_training_observation_ids": support_ids,
            "train_d3_ids": d3_ids, "fingerprintable_d3_keys": domain_keys,
            "d3_domain": domains, "d2_anchors": anchors, "predictions": predictions,
        })
    expected = {name for name in receipts["files"] if re.fullmatch(
        r"checkpoints/\d+-split-1-.+-M-Main\.pt", name)}
    if available != expected or set(s for s, _ in seen) != set(protocol["protocol"]["seeds"]):
        raise ValueError("forecast did not replay all signed Split-1 M-Main weights")
    if not folds or {fold["seed"] for fold in folds} != set(protocol["protocol"]["seeds"]):
        raise ValueError("no loadable Split-1 forecasts for a registered seed")
    return folds, factors, omitted, context_seen


def _rank_stage(data, root, run, output, stage, receipts, protocol, eligibility, network):
    records = v4_training._load(output / "fold_training.json")
    roles = candidates(data)
    grid = dose_grid(roles)
    # Reconstruct from the signed definitions before outcome-based inference.
    train_ids = {rid for record in records if record["fold"]["strategy"] == "split-1" and
                 record["models"][MODEL]["status"] == "trained" for rid in record["fold"]["train"]}
    condition, standard = select_context(data, roles, train_ids)
    folds, factors, omitted, context_seen = _ensemble(data, records, protocol, output, receipts,
                                                     roles, condition, grid)
    if any(set(axis["observation_ids"]) - context_seen for axis in standard["axis_support"].values()):
        raise ValueError("standard context support is outside the trained fold features")
    by_combo = defaultdict(list)
    cross_family = []
    for row in data.observations.values():
        if row.layer == "D3":
            by_combo[tuple(sorted(row.keys))].append(row)
            if {member.id for member in row.members} == {"CMP-BAICALEIN", "CMP-GENIPIN"}:
                cross_family.append(row.id)
    for observations in by_combo.values():
        observations.sort(key=lambda row: row.id)
    if any(t.keys in by_combo for t in grid if t.kind != "internal_reference"):
        raise ValueError("frozen v4 zero-D3 scope diverged from the signed direct-combination inventory")
    if not cross_family:
        raise ValueError("Baicalein/Genipin evidence absent in signed audit")
    conflicts = _qc_conflicts(root, run, roles, condition)
    label = gate_label(eligibility)
    threshold = protocol["protocol"]["nearest_neighbor_threshold"]
    rows = _summarize(grid, condition, standard, folds, by_combo, roles, conflicts, label, threshold)
    expected_keys = {(t.id, axis, mode) for t, axis, mode in product(grid, AXES, MODES)}
    actual_keys = {(row["treatment_id"], row["endpoint"], row["mode"]) for row in rows}
    if actual_keys != expected_keys or len(rows) != len(expected_keys):
        raise ValueError("incomplete or duplicate forecast grid")
    if not any(row["axis_input_anchor_fold_count"] and row["bio_changed_axis_fold_count"] for row in rows):
        raise ValueError("no observed matching D2 effect on forecasts")
    write_table(stage / TABLE, rows, tuple(rows[0]))
    with (stage / EVIDENCE).open("w", encoding="utf-8") as handle:
        for fold in folds:
            handle.write(_json(fold) + "\n")
    v4_training._save(stage / FACTORS, factor_summary(factors, network))
    scope = {
        "schema": "monomer_pair_ranking_scope_v4", "run_id": run.name, "model": MODEL,
        "status": label, "strict_rank_eligible": eligibility["by_model"][MODEL]["rank_eligible"],
        "eligibility": {"source": "eligibility.json", "path": "by_model.M-Main.rank_eligible"},
        "condition": standard, "target_axes": AXES, "input_axis_order": P9, "modes": MODES,
        "combination_dose_count": len(grid), "row_count": len(rows),
        "fold_count": len(folds), "seed_fold_counts": dict(Counter(fold["seed"] for fold in folds)),
        "unavailable_folds": omitted, "fold_evidence": EVIDENCE,
        "fold_evidence_use": "Each line is a seed/fold. Join predictions by treatment_id and mode, "
                             "D2 inputs by InChIKey and member dose formatted with g, "
                             "and endpoint values and masks by P9 index.",
        "context_policy": "LPS macrophage preference, then descending independent D2/D3 observation "
                          "count, descending unique target D2 member/axis/dose slots, then stable context key. "
                          "Species missing for recognized mouse cell lines is inferred only for interpretation "
                          "and matching. Unparseable time remains unspecified; no missing time is promoted to 24 h.",
        "dose_policy": "Nominal dose is per member at equality. Unequal core ratios are Huangqin:Shengdi at "
                       "fixed total 2× nominal; actual member doses are sorted with their InChIKeys. "
                       "QC-3 50 µM material-level threshold is an assumption when combination viability is "
                       "unmeasured. QC conflicts retain actual observed concentrations, including lower-dose "
                       "single-member cytotoxicity warnings as the queried dose increases. Member measurements "
                       "do not establish combination toxicity or viability. Same-combination and same-context "
                       "viability measured at a different dose is retained separately from evidence applicable "
                       "to the requested dose.",
        "known_context_qc3_conflicts": conflicts,
        "anchor_policy": {
            "precedence": "Exact condition, same cell/same stimulus, same cell/different LPS dose, "
                          "then same-species LPS macrophage line transfer. Within each tier prefer exact dose, "
                          "same-series bounded log-dose interpolation, then nearest measured dose, "
                          "then smallest time gap and dose distance/bracket width. Stimulus mixtures and "
                          "orthogonal stimuli do not transfer. Missing time matches only the same unspecified bucket.",
            "max_dose_fold_difference": MAX_DOSE_FOLD, "max_measured_time_gap_h": MAX_TIME_GAP_H,
            "interpolation": "Bounded by observations in one study/experiment/batch/plate with the same "
                             "condition, comparator ID and endpoint, layer, method, source unit and "
                             "normalization signature.",
            "conflicts": "Incomparable signatures, differing tied values, unusable responses and missing "
                         "fold-visible anchors are masked. No lower-priority response is substituted for conflicts.",
            "fallback": "Masked axes are zero-valued with false input masks. A member without D2 axes uses "
                        "the chemical branch. chem_only receives zero biology values and false masks.",
        },
        "domain_policy": {"fingerprint": "Morgan radius 2, 2048 binary bits", "similarity": "Tanimoto",
                          "denominator": "structured members of qualified D3 training rows in each fold",
                          "tie_order": "highest similarity, then lexicographically smallest distinct InChIKey",
                          "self_identity": "excluded from neighbors and reported separately",
                          "low_similarity_threshold": threshold},
        "combination_evidence": {
            "scope": "Exact full InChIKey combination versus signed qualified D3; context counts do not "
                     "assert exact assay, dose, mechanism, or clinical validation.",
            "cross_family_example": {"members": ["Baicalein", "Genipin"], "observation_ids": sorted(cross_family),
                                     "direct_for_catalpol_or_acteoside": False},
            "internal_references": [combination_evidence(t, condition, by_combo) | {"keys": t.keys}
                                    for t in grid if t.kind == "internal_reference" and t.nominal == DOSES[0]],
        },
        "ranking": {"groups": ["condition_id", "nominal_dose_uM", "mode", "endpoint"],
                    "direction": "ascending mean model y_comb (lower predicted normalized response)",
                    "ties": "equal unrounded means share competition rank; then sorted by InChIKeys and doses",
                    "meaning": "Model order within the grid, including unmeasured/extrapolated and caution rows. "
                               "RAW in-vitro stimulus assays, with chemical fallback and sparse axis support, "
                               "do not validate gingival tissue or clinical effects."},
        "outputs": {
            "scale": "normalized log2 response relative to stimulus control in the training representation",
            "effect": "y_comb", "interaction_residual": "delta_y_pred = y_comb - y_add_pred; "
                           "y_add_pred is the sum of model single-member readouts, not measured B1 or Bliss",
            "uncertainty": "unweighted arithmetic mean and population SD over loaded folds; SD is "
                           "fold dispersion, not an independent interval or a clinical confidence measure",
        },
    }
    v4_training._save(stage / SCOPE, scope)
    return scope


def _inputs(root, run, output, master):
    _, receipts, inputs = v4_metrics._verified_inputs(root, run, output)
    protocol = v4_training._load(output / "protocol.json")
    if protocol["synthetic"] or _json(protocol) != _json(v4_training._protocol()):
        raise ValueError("active forecast environment or production protocol diverges from training")
    eligibility_file, receipt_file = (output / name for name in ("eligibility.json", "candidate_publication.json"))
    receipt = v4_training._load(receipt_file)
    matches = [e for e in receipt["entries"] if e["source_file"] == str(eligibility_file)]
    if receipt["source_run"] != run.name or len(matches) != 1 or _sha(eligibility_file) != matches[0]["sha256"]:
        raise ValueError("prediction eligibility differs from metric publication receipt")
    if any(_sha(Path(item["path"])) != item["sha256"] for item in matches[0]["code_fingerprints"]):
        raise ValueError("signed modeling or evaluation source has changed")
    inputs.update({eligibility_file: matches[0]["sha256"], receipt_file: _sha(receipt_file), master: MASTER_SHA})
    for name, digest in receipts["files"].items():
        if name.startswith("checkpoints/") and "-split-1-" in name and name.endswith("-M-Main.pt"):
            inputs[output / name] = digest
    return receipts, protocol, v4_training._load(eligibility_file), inputs, _network_master(master)


def _manifest(root, run, output, stage, inputs, receipts, scope):
    fingerprints = v4_metrics._fingerprints(inputs)
    source_receipts = [item for item in fingerprints if item["path"].endswith(
        ("training_manifest.json", v4_audit.MANIFEST, "candidate_publication.json"))]
    code_paths = {root / name: digest for name, digest in receipts["code"].items()}
    for module in (__file__, v4_metrics.__file__):
        path = Path(module)
        code_paths[path] = _sha(path)
    code = v4_metrics._fingerprints(code_paths)
    files = {name: _sha(stage / name) for name in FILES if name != MANIFEST}
    reports = root / ".agent-workflow/coding/runs" / run.name / "tasks"
    base = {
        "source_run": run.name, "source_manifests": source_receipts, "input_fingerprints": fingerprints,
        "code_fingerprints": code, "acceptance_report": None,
        "acceptance_report_directory": str(reports / "B003-T001/tester"),
        "upstream_acceptance_report": str(reports / "B002-T002/tester/attempt-0.md"),
        "publication_state": "candidate_ready_for_selection",
    }
    return base | {
        "schema": "monomer_pair_ranking_manifest_v4", "files": files,
        "entries": [base | {
            "source_file": str(output / name), "sha256": files[name],
            "proposed_result": str(root / "results/黄芩生地合入显式通路瓶颈实训" / name),
            "use": ("python3.12 -B scripts/train_monomer_pair_model_v4.py verify-forecast "
                    f"--run runs/{run.name}; read published TSV or JSON as UTF-8"),
        } for name in RESULTS],
        "rows": scope["row_count"], "folds": scope["fold_count"], "forecast_status": scope["status"],
        "retention": "Keep the full source calculation and signed weights to reproduce the forecast and "
                     "loadings. Keep the run-only fold evidence, logs and historical files under the source run.",
    }


def run_forecast(root, run_id, *, master=None, verify_only=False):
    """Verify signed inputs, replay all predictions, then install or verify the named candidates."""
    root = Path(root).resolve(strict=True)
    run = v4_audit._run_directory(root, run_id)
    output = run / "modeling/v4"
    if output.is_symlink() or not output.is_dir():
        raise ValueError("missing or unsafe signed modeling directory")
    if master is None:
        candidates = (root / MASTER, root.parent.parent / MASTER)
        master = next((path for path in candidates if path.is_file()), candidates[0])
    master = Path(master).resolve(strict=True)
    # Verify-only stages in the system temp area and takes no write lock.
    fd = None
    if not verify_only:
        fd = os.open(output, os.O_RDONLY)
        flock(fd, LOCK_EX)
    try:
        receipts, protocol, eligibility, inputs, network = _inputs(root, run, output, master)
        data = v4_audit.load_v4_audit(root, run.name)
        if data.versions != receipts["audit"] or not data.training_permitted:
            raise ValueError("signed audit is closed or differs from the training provenance")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with TemporaryDirectory(prefix="v4-forecast-", dir=None if verify_only else run / "logs") as temp:
            stage = Path(temp)
            scope = _rank_stage(data, root, run, output, stage, receipts, protocol, eligibility, network)
            manifest = _manifest(root, run, output, stage, inputs, receipts, scope)
            v4_training._save(stage / MANIFEST, manifest)
            v4_metrics._assert_unchanged(inputs)
            # Check the whole set before installing any of it. The manifest is the last commit.
            for name in FILES:
                dest = output / name
                if dest.is_symlink() or ((dest.exists() or verify_only) and
                        (not dest.is_file() or _sha(dest) != _sha(stage / name))):
                    raise ValueError(f"forecast differs from the stored artifact: {name}")
            if not verify_only:
                for name in FILES:
                    dest = output / name
                    if not dest.exists():
                        os.replace(stage / name, dest)
    finally:
        if fd is not None:
            os.close(fd)
    return {"run_id": run_id, "status": scope["status"], "rows": scope["row_count"],
            "fold_count": scope["fold_count"], "seed_fold_counts": scope["seed_fold_counts"],
            "manifest": str(output / MANIFEST), "verify_only": verify_only}
