"""Independent group-level GCF to SBI/BOP calibration from frozen source relations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
import unicodedata

import numpy as np
from scipy.optimize import lsq_linear


CONDITION_SHA256 = "5b1a441aa3854f07ae79dfae5867135affc15290ba0f0b2bfaf022f1d5ab0a94"
MEDIATORS = ("IL1B", "IL6", "PGE2", "TNF")
PROTOCOL = {"alpha": 1.0, "prediction_interval_level": .8, "minimum_studies": 6,
            "empirical_interval": "training-only leave-one-study-out maximum absolute errors",
            "clinical_direction": "(treated baseline - treated followup) - (control baseline - control followup)",
            "gcf_direction": "same difference-in-differences divided by positive control baseline",
            "unit_strata": "BOP percentage points or SBI points by explicit score range",
            "group_weight": "each study has equal total fit and evaluation weight",
            "source_numeric_bases": ["table_numeric", "text_numeric", "supplement_numeric"]}


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _index(rows, field):
    indexed = {}
    for row in rows:
        key = row[field]
        if key in indexed:
            raise ValueError(f"duplicate clinical source key: {key}")
        indexed[key] = row
    return indexed


def _label(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold().replace("α", "alpha").replace("β", "beta")
    return re.sub(r"[^\w]+|_", "", value)


def _axis(observation):
    endpoint = observation["original_endpoint"]
    names = {_label(endpoint.get(key)).removeprefix("gcf") for key in ("analyte", "name")}
    for axis, aliases in {
        "IL1B": {"il1b", "il1beta", "interleukin1beta", "白细胞介素1beta"},
        "IL6": {"il6", "interleukin6"},
        "PGE2": {"pge2", "pge2printedpeg2", "prostaglandine2"},
        "TNF": {"tnf", "tnfa", "tnfalpha", "tumornecrosisfactoralpha"},
    }.items():
        if names & aliases:
            return axis
    return None


def _outcome(observation):
    endpoint = observation["original_endpoint"]
    name = _label(endpoint["name"])
    reading = observation["reading"]
    if (name in {"bop", "bleedingonprobing", "probingbleeding", "探诊出血率"} or name.startswith("bleedingonprobing")):
        if reading["unit"] in {"%", "percent", "percentage points"}:
            label = str(endpoint.get("name", "")).casefold()
            sites = "selected_sites" if any(term in label for term in ("sampled", "selected", "index sites")) else "reported_sites"
            return ("BOP", "percentage_points", sites)
    if name in {"sbi", "sulcularbleedingindex", "sulcusbleedingindex", "龈沟出血指数"}:
        if reading["unit"] not in {"index points", "points", "points as printed", "score", "分"}:
            return None
        scale = re.search(r"(?<!\d)0\s*[-–—~～至]\s*(\d+)(?![\d.])", str(endpoint.get("definition") or ""))
        if not scale:
            return ("SBI", "index_points", "unverified_scale")
        return ("SBI", "index_points", "0-" + scale.group(1))
    return None


def _evidence_ok(evidence):
    return any(item.get("location") and (item.get("url") or item.get("path")) for item in evidence or ())


def _exact(reading):
    value = reading.get("value")
    if (reading.get("basis") in PROTOCOL["source_numeric_bases"] and type(value) in (int, float)
            and math.isfinite(value) and reading.get("unit") and reading.get("location")
            and not reading.get("normalization") and reading.get("scale") in {"mean", "median"}):
        return float(value)
    return None


def _baseline_references(path, wanted):
    """Stream the pretty-printed related array of the frozen baseline archive."""
    if not wanted:
        return {}
    found, visible, buffer = {}, False, None
    with path.open(encoding="utf8") as source:
        for line in source:
            if not visible:
                visible = line.rstrip() == '  "related": ['
                continue
            if line.strip() in ("]", "],") and buffer is None:
                break
            if line.rstrip() == "    {":
                buffer = []
            if buffer is not None:
                buffer.append(line)
                if line.rstrip() in ("    },", "    }"):
                    row = json.loads("".join(buffer).rstrip().removesuffix(","))
                    buffer = None
                    rid = row["id"]
                    if rid in wanted:
                        if rid in found:
                            raise ValueError(f"duplicate frozen reference: {rid}")
                        found[rid] = row
    if not visible:
        raise ValueError("frozen related-reference section missing")
    return found


def _linked_observations(condition, edge, observations):
    for name in ("study_id", "local_window", "clinical_window"):
        if edge[name] != condition[name]:
            raise ValueError(f"inconsistent condition relation: {edge['edge_id']}")
    if edge["paired_treatment_condition_key"] != condition["condition_key"]:
        raise ValueError(f"mislinked clinical edge: {edge['edge_id']}")
    if edge["population"] != "same_group_aggregate" or edge["disposition"] != "measured_group_pair":
        return None, "not_documented_measured_group_pair"
    if edge["timing"] != "same_visit":
        return None, "edge_same_visit_not_verified"
    result = []
    for side, field in (("intermediate", "intermediate_input_keys"), ("clinical", "clinical_input_keys")):
        ref = edge[side]
        obs = observations.get(ref["observation_id"]) if ref["reference_kind"] == "observation" else None
        if obs is None:
            return None, "measured_observation_missing"
        for name in ("study_id", "experiment_id", "treatment_arm_id"):
            if obs[name] != ref[name] or obs[name] != condition[name]:
                return None, "arm_study_or_experiment_mismatch"
        if (obs["input_key"] not in condition[field] or obs["input_key"] != ref["input_key"]
                or obs["visit"] != ref["visit"] or obs["original_endpoint"]["name"] != ref["endpoint"]):
            return None, "observation_input_visit_or_endpoint_mismatch"
        if not _evidence_ok(obs["source_evidence"]):
            return None, "observed_source_locator_missing"
        result.append(obs)
    return result, None


def _reference_set(obs, related):
    reading = obs["reading"]
    target = obs["original_endpoint"]
    aliases = {_label(target[key]) for key in ("name", "analyte") if target.get(key)}
    result = defaultdict(list)
    for rid in obs["related_ids"]:
        ref = related.get(rid)
        if not ref:
            continue
        rr = ref["reading"]
        arm = ref["arm"]
        if (ref["study_id"] != obs["study_id"] or ref["experiment_id"] != obs["experiment_id"]
                or _label(ref["endpoint"]) not in aliases or arm is None
                or (rr["unit"], rr["scale"]) != (reading["unit"], reading["scale"])
                or _exact(rr) is None or not _evidence_ok(rr.get("source_evidence"))):
            continue
        if ref["role"] == "baseline" and _label(ref["time"]) in {"baseline", "day0", "week0", "month0"}:
            result[arm, "baseline"].append(ref)
        elif (ref["role"] in {"comparison", "control", "vehicle", "placebo", "single"}
              and arm != obs["treatment_arm_id"] and _label(ref["time"]) == _label(obs["visit"])):
            result[arm, "followup"].append(ref)
    return {key: refs[0] for key, refs in result.items() if len(refs) == 1}


def _pack(obs, refs, arm):
    reading = obs["reading"]
    refs = [refs[obs["treatment_arm_id"], "baseline"], refs[arm, "baseline"], refs[arm, "followup"]]
    tb, cb, cf = (_exact(ref["reading"]) for ref in refs)
    tf = _exact(reading)
    return {"measured_id": obs["observation_id"], "reference_ids": [item["id"] for item in refs],
            "source": obs["source_evidence"], "references": [r["reading"]["source_evidence"] for r in refs],
            "treated_baseline": tb, "treated_followup": tf, "control_baseline": cb,
            "control_followup": cf, "improvement": (tb - tf) - (cb - cf),
            "unit": reading["unit"], "scale": reading["scale"]}


def build_records(conditions, edges, observations, related):
    """Return independently auditable gates and condition-level estimation rows."""
    gates, exclusions, eligible = Counter(), [], []
    stratum_counts = defaultdict(lambda: defaultdict(set))
    for condition in conditions:
        key = condition["condition_key"]
        passed, issues = {"indexed_conditions"}, Counter()
        candidates = defaultdict(dict)

        def record_gate(name, stratum):
            passed.add(name)
            stratum_counts[stratum][name].add(key)
        if condition["local_window"] != condition["clinical_window"] or condition["timing"] != "same_visit":
            issues["different_followup_windows"] += 1
        else:
            passed.add("same_window")
            for eid in condition["relationship_ids"]:
                pair, reason = _linked_observations(condition, edges[eid], observations)
                if reason:
                    issues[reason] += 1
                    continue
                local, clinical = pair
                passed.add("verified_same_window_same_arm")
                endpoint = _outcome(clinical)
                if not endpoint:
                    issues["sbi_or_bop_percent_not_verified"] += 1
                    continue
                record_gate("sbi_or_bop_percent", endpoint)
                matrix = (local["sample"].get("original_matrix"), local["original_endpoint"].get("matrix"))
                if {_label(value) for value in matrix}.isdisjoint({"gcf", "gingivalcrevicularfluid", "龈沟液"}):
                    issues["gcf_matrix_not_verified"] += 1
                    continue
                record_gate("with_gcf", endpoint)
                axis = _axis(local)
                if axis is None:
                    issues["not_frozen_gcf_mediator"] += 1
                    continue
                record_gate("with_specific_mediator", endpoint)
                if any(_exact(obs["reading"]) is None for obs in pair):
                    issues["exact_measured_values_missing"] += 1
                    continue
                record_gate("exact_observed_values", endpoint)
                ref_local, ref_clinical = (_reference_set(obs, related) for obs in pair)
                treatments = ((local["treatment_arm_id"], "baseline"), (clinical["treatment_arm_id"], "baseline"))
                if treatments[0] in ref_local and treatments[1] in ref_clinical:
                    record_gate("both_treatment_baselines", endpoint)
                else:
                    issues["treatment_baselines_missing"] += 1
                    continue
                arms = {arm for arm, time in ref_local.keys() & ref_clinical.keys() if time == "followup"}
                if not arms:
                    issues["matched_followup_control_missing"] += 1
                    continue
                record_gate("same_followup_comparator_arm", endpoint)
                controls = {arm for arm in arms if (arm, "baseline") in ref_local and (arm, "baseline") in ref_clinical}
                if len(controls) != 1:
                    issues["control_baselines_missing_or_ambiguous_arm"] += 1
                    continue
                arm = next(iter(controls))
                mediator, outcome = _pack(local, ref_local, arm), _pack(clinical, ref_clinical, arm)
                if mediator["control_baseline"] <= 0:
                    issues["nonpositive_control_mediator_baseline"] += 1
                    continue
                record_gate("complete_matched_values", endpoint)
                candidates[endpoint, arm, clinical["observation_id"]].setdefault(axis, {})[local["observation_id"]] = {
                    "edge": eid, "mediator": mediator, "outcome": outcome}
        for (endpoint, control, clinical_id), media in sorted(candidates.items()):
            unique = [axis for axis in MEDIATORS if axis in media and len(media[axis]) == 1]
            if not unique:
                issues["ambiguous_mediator_rows"] += 1
                continue
            if endpoint[-1] == "unverified_scale":
                issues["sbi_score_range_unverified"] += 1
                continue
            detail = {axis: next(iter(media[axis].values())) for axis in unique}
            outcome = detail[unique[0]]["outcome"]
            upper = 100 if endpoint[0] == "BOP" else float(endpoint[-1][2:])
            if any(not 0 <= outcome[field] <= upper for field in
                   ("treated_baseline", "treated_followup", "control_baseline", "control_followup")):
                issues["bleeding_value_outside_reported_scale"] += 1
                continue
            features = {axis: detail[axis]["mediator"]["improvement"] /
                        detail[axis]["mediator"]["control_baseline"] for axis in unique}
            eligible.append({"condition": key, "row": f"{key}/{clinical_id}/{control}",
                             "study": condition["study_id"], "group": endpoint, "control": control,
                             "window": condition["clinical_window"], "arm": condition["treatment_arm_id"],
                             "baseline": outcome["treated_baseline"], "outcome": outcome["improvement"],
                             "features": features, "evidence": detail})
            record_gate("retained_condition", endpoint)
        gates.update(passed)
        exclusions.append({"condition": key, "study": condition["study_id"], "window": condition["clinical_window"],
                           "local_window": condition["local_window"], "passed": sorted(passed),
                           "issues_by_edge": dict(issues)})
    gate_names = ("indexed_conditions", "same_window", "verified_same_window_same_arm", "sbi_or_bop_percent",
                  "with_gcf", "with_specific_mediator", "exact_observed_values", "both_treatment_baselines",
                  "same_followup_comparator_arm", "complete_matched_values", "retained_condition")
    return {"condition_counts": {name: gates[name] for name in gate_names}, "conditions": exclusions,
            "eligible": eligible, "bleeding_stratum_conditions": [
                {"group": group, "gate_counts": {name: len(values[name]) for name in gate_names[3:]}}
                for group, values in sorted(stratum_counts.items())]}


def _design(rows, features):
    x = np.array([[r["baseline"], *(r["features"][axis] for axis in features)] for r in rows], dtype=float)
    y = np.asarray([r["outcome"] for r in rows], dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("clinical calibration requires finite group-level values")
    return x, y


@dataclass(frozen=True)
class Ridge:
    intercept: float
    coefficients: tuple

    def predict(self, x):
        return self.intercept + x @ np.asarray(self.coefficients)


def _fit(rows, features, alpha):
    x, y = _design(rows, features)
    counts = Counter(r["study"] for r in rows)
    weight = np.asarray([1 / counts[r["study"]] for r in rows])
    center = np.average(x, weights=weight, axis=0)
    scale = np.sqrt(np.average((x - center) ** 2, weights=weight, axis=0))
    if len(rows) <= x.shape[1] + 1 or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("insufficient or constant training design")
    z = (x - center) / scale
    design = np.column_stack((np.ones(len(rows)), z))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("rank-deficient clinical training design")
    w = np.sqrt(weight)
    penalty = np.pad(np.eye(x.shape[1]) * np.sqrt(alpha), ((0, 0), (1, 0)))
    lhs = np.vstack((design * w[:, None], penalty))
    rhs = np.r_[y * w, np.zeros(x.shape[1])]
    lower = [-np.inf, -np.inf] + [0] * len(features)
    result = lsq_linear(lhs, rhs, bounds=(lower, np.inf), tol=1e-12)
    if not result.success:
        raise ValueError("constrained ridge failed to converge")
    coeff = result.x[1:] / scale
    return Ridge(float(result.x[0] - coeff @ center), tuple(map(float, coeff)))


def calibrate(rows, features, *, protocol=PROTOCOL):
    """LOSO within one prespecified outcome and mediator panel, evaluated in the original units."""
    features = tuple(features)
    if not 1 <= len(features) <= 4 or len(set(features)) != len(features) or not set(features) <= set(MEDIATORS):
        raise ValueError("one to four unique prespecified mediators required")
    groups = {tuple(row["group"]) for row in rows}
    if len(groups) > 1 or len({row["row"] for row in rows}) != len(rows):
        raise ValueError("calibration requires unique rows of one bleeding measurement stratum")
    cases = sorted([row for row in rows if set(features) <= set(row["features"])],
                   key=lambda row: (row["study"], row["row"]))
    studies = sorted({r["study"] for r in cases})
    info = {"features": features, "group": next(iter(groups), None), "parameters": len(features) + 2,
            "rows": len(cases), "studies": studies}
    if len(studies) < protocol["minimum_studies"]:
        return info | {"status": "insufficient", "reason": "insufficient_independent_studies_for_LOSO_intervals"}
    folds = []
    try:
        for held in studies:
            train = [r for r in cases if r["study"] != held]
            test = [r for r in cases if r["study"] == held]
            model = _fit(train, features, protocol["alpha"])
            baseline = _fit(train, (), 0.0)
            nested_max = {}
            for inner in sorted({r["study"] for r in train}):
                inner_fit = [r for r in train if r["study"] != inner]
                inner_test = [r for r in train if r["study"] == inner]
                nested = _fit(inner_fit, features, protocol["alpha"])
                x, y = _design(inner_test, features)
                nested_max[inner] = float(np.abs(nested.predict(x) - y).max())
            level = protocol["prediction_interval_level"]
            rank = math.ceil((len(nested_max) + 1) * level)
            if rank < 1 or rank > len(nested_max):
                raise ValueError("insufficient training studies for finite interval")
            half_width = sorted(nested_max.values())[rank - 1]
            x, y = _design(test, features)
            guesses = model.predict(x)
            reference = baseline.predict(x[:, :1])
            folds.append({"held_study": held, "train_studies": sorted(nested_max),
                          "fit_ids": [r["row"] for r in train], "intercept": model.intercept,
                          "coefficients": dict(zip(("baseline", *features), model.coefficients)),
                          "baseline_fit": {"intercept": baseline.intercept, "coefficient": baseline.coefficients[0]},
                          "training_max_abs_errors": nested_max, "interval_level": level,
                          "mae": float(np.abs(guesses - y).mean()),
                          "baseline_mae": float(np.abs(reference - y).mean()),
                          "predictions": [{"row": r["row"], "truth": float(t), "prediction": float(p),
                                           "interval": [float(p - half_width), float(p + half_width)],
                                           "baseline_prediction": float(b)}
                                          for r, t, p, b in zip(test, y, guesses, reference, strict=True)]})
    except ValueError as error:
        return info | {"status": "insufficient", "reason": str(error), "folds_completed": folds}
    mae, baseline_mae = (fmean(f[key] for f in folds) for key in ("mae", "baseline_mae"))
    return info | {"status": "supported_against_baseline" if mae < baseline_mae else "baseline_not_beaten",
                   "mae": mae, "baseline_mae": baseline_mae, "folds": folds}


def evaluate_snapshot(workspace, snapshot, *, upstream_oof=False):
    root, snapshot = Path(workspace).resolve(), Path(snapshot).resolve()
    if not snapshot.is_relative_to(root):
        raise ValueError("clinical snapshot must be inside workspace")
    manifest_path = snapshot / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = _index(manifest["items"], "destination")
    inputs = {manifest_path.name: _sha(manifest_path)}
    files = {}
    for name in ("paired_treatment_conditions.jsonl", "intermediate_clinical_pairs.jsonl",
                 "observations_review.jsonl", "source_references.json"):
        path = (snapshot / name).resolve()
        if not path.is_relative_to(snapshot) or path.name != name:
            raise ValueError(f"clinical input escaped snapshot: {name}")
        expected = entries[str(path.relative_to(root))]["sha256"]
        if name == "paired_treatment_conditions.jsonl" and expected != CONDITION_SHA256:
            raise ValueError("clinical condition index differs from planned freeze")
        actual = _sha(path)
        if actual != expected:
            raise ValueError(f"clinical snapshot fingerprint mismatch: {name}")
        files[name], inputs[name] = path, actual
    conditions = _index(_lines(files["paired_treatment_conditions.jsonl"]), "condition_key")
    if len(conditions) != 113:
        raise ValueError("clinical condition index count differs from planned freeze")
    edges = _index(_lines(files["intermediate_clinical_pairs.jsonl"]), "edge_id")
    selected = [edges[key] for row in conditions.values() if row["local_window"] == row["clinical_window"]
                for key in row["relationship_ids"]]
    obs_ids = {edge[name]["observation_id"] for edge in selected for name in ("intermediate", "clinical")}
    observations = _index((row for row in _lines(files["observations_review.jsonl"])
                           if row["observation_id"] in obs_ids), "observation_id")
    refs = json.loads(files["source_references.json"].read_text())
    relative = refs["baseline_lookup"]["path"]
    baseline = (root / relative).resolve()
    if not baseline.is_relative_to(root):
        raise ValueError("frozen baseline escaped workspace")
    inputs[relative] = _sha(baseline)
    if inputs[relative] != refs["baseline_lookup"]["sha256"]:
        raise ValueError("frozen clinical baseline fingerprint mismatch")
    related = refs["related"]
    wanted = {rid for obs in observations.values() for rid in obs["related_ids"]} - set(related)
    related.update(_baseline_references(baseline, wanted))
    result = build_records(conditions.values(), edges, observations, related)
    groups = defaultdict(list)
    for row in result["eligible"]:
        groups[tuple(row["group"])].append(row)
    fits = []
    for stratum in result["bleeding_stratum_conditions"]:
        group = tuple(stratum["group"])
        fits.extend(calibrate(groups[group], (axis,)) | {"group": group} for axis in MEDIATORS)
    statuses = {fit["status"] for fit in fits}
    clinical_status = ("supported_for_some_prespecified_strata" if "supported_against_baseline" in statuses else
                       "baseline_not_beaten" if "baseline_not_beaten" in statuses else
                       "insufficient_independent_study_support")
    return result | {"input_sha256": inputs, "protocol": PROTOCOL, "models": fits,
                     "group_level_only": True, "individual_level_pairs": 0,
                     "source_totals": {"conditions": len(conditions), "all_relationships": len(edges),
                                       "same_window_relationships": len(selected),
                                       "linked_observations": len(observations), "unresolved_references": len(wanted - set(related))},
                     "clinical_status": clinical_status,
                     "pair_to_bleeding_status": ("independent_interface_requires_compatible_gcf_and_calibration"
                                                 if upstream_oof else "unavailable_no_real_pair_oof"),
                     "current_inference_limit": "local_gingival_inflammatory_mediators"}
