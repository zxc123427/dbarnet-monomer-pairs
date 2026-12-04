"""Convert audited observations to fold-local DBAR inputs and supervision."""

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .tanimoto_kpca import TanimotoKPCA, morgan_fingerprints


LAYERS = ("D1", "D2", "D3", "D4")
P9 = ("TNF", "IL1B", "IL6", "CHEMOKINE", "PGE2_COX2", "NO_INOS",
      "NFKB", "OX_NRF2", "ALARMIN")
GATE_LIMITS = {"pairs": 15, "dose_stimulus_conditions": 60, "combination_readouts": 150}
CONTEXT_FIELDS = ("model", "stimulus", "fixed_background")
UNKNOWN = "<unknown>"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _known(value):
    return bool(value) and str(value).strip().casefold() not in {
        "", "unknown", "unreported", "unresolved", "not reported", "documented", "n/a", "none",
    }


def _ids(items):
    return {str(item) for item in items if isinstance(item, (str, int)) and _known(item)}


@dataclass(frozen=True)
class Scale:
    method: str
    unit: str
    original: float
    value: float
    vehicle: float | None = None
    denominator: float | None = None
    epsilon: float | None = None
    censored: bool = False
    ratio: float | None = None

    @property
    def inverse_reason(self):
        if self.censored:
            return "potency_censored"
        if self.method == "blank_corrected_log2fc" and self.original - self.vehicle <= self.epsilon:
            return "epsilon_clipped_source"
        return None

    def inverse(self, prediction):
        """Map a prediction back to this observation's original units, if identifiable."""
        if self.inverse_reason or not _number(prediction):
            return None
        try:
            if self.method == "assay_potency":
                from .qc_gate import molar_dose
                return 10 ** (6.0 - prediction) / molar_dose([1, self.unit], {})["factor"]
            ratio = 2.0 ** prediction
        except OverflowError:
            return None
        value = {
            "blank_corrected_log2fc": lambda: self.vehicle + ratio * self.denominator,
            "percent_response": lambda: 100 * ratio,
            "signed_percent_change": lambda: 100 * (ratio - 1),
            "inhibition_percent": lambda: 100 * (1 - ratio),
        }[self.method]()
        return value if math.isfinite(value) else None


def _scale(reading, comparison, normalized):
    method = normalized.get("formula")
    raw, unit = reading.get("value"), reading.get("unit")
    if not _number(raw) or not unit or method != comparison.get("method"):
        return None
    if method == "blank_corrected_log2fc":
        base, stimulus = comparison.get("vehicle"), comparison.get("stimulus_vehicle")
        epsilon = normalized.get("epsilon")
        if (not all(map(_number, (base, stimulus, epsilon, normalized.get("log2fc"))))
                or not 0 < epsilon < stimulus - base):
            return None
        return Scale(method, unit, raw, normalized["log2fc"], base, stimulus - base,
                     epsilon, ratio=(raw - base) / (stimulus - base))
    if method in {"percent_response", "signed_percent_change", "inhibition_percent"}:
        score = normalized.get("inhibition_score")
        if not _number(score) or 1 - score <= 0:
            return None
        return Scale(method, unit, raw, math.log2(1 - score), ratio=1 - score)
    if method in {"assay_potency", "assay_inactive"} and _number(normalized.get("pIC50")):
        return Scale(method, unit, raw, normalized["pIC50"], censored=normalized.get("censored") is True)
    return None


@dataclass(frozen=True)
class Member:
    id: str
    key: str
    dose_uM: float
    chemical_allowed: bool
    material: dict


@dataclass(frozen=True)
class Reference:
    member_key: str
    tier: str
    value: float
    inhibition: float | None
    resources: tuple
    source_records: tuple


@dataclass(frozen=True)
class Observation:
    id: str
    layer: str
    original_key: str
    members: tuple
    study: str
    experiment: str
    batch: str
    axis: str | None
    endpoint: str
    panel: tuple
    scale: Scale
    references: tuple
    resources: tuple
    raw: dict

    @property
    def keys(self):
        return tuple(member.key for member in self.members)

    @property
    def residual_target(self):
        return self.scale.value - sum(ref.value for ref in self.references) if self.references else None

    @property
    def potency(self):
        return self.scale.method in {"assay_potency", "assay_inactive"}


@dataclass(frozen=True)
class Dataset:
    observations: dict
    excluded: dict
    core_keys: tuple
    chemical_keys: tuple
    anchor_keys: tuple
    aux_endpoints: tuple
    training_permitted: bool
    stop_reason: str | None
    versions: dict
    gate_counts: dict


def _measurement_resources(row):
    keys = _ids((row.get("id"), row.get("observed_id"), row.get("original_id"),
                 row.get("original_measurement_key"))) | _ids(row.get("source_keys") or ())
    keys |= _ids(row.get("source_aliases") or ())
    return {("measurement", key) for key in keys}


def _control_resources(row, context):
    reading = row.get("reading") or {}
    scale = reading.get("scale_evidence") or {}
    arms = _ids((reading.get("comparator_arm_id"), scale.get("reference_arm_id")))
    resource_ids = _ids(row.get("reference_arms") or ())
    comparison = row.get("normalization") or {}
    evidence = comparison.get("evidence") or {}
    if isinstance(evidence, dict):
        for reference in evidence.get("reference_arms") or ():
            if isinstance(reference, dict):
                resource_ids |= _ids((reference.get("id"), reference.get("source_id")))
                arms |= _ids((reference.get("arm"),))
    return ({("measurement", key) for key in resource_ids}
            | {("control_arm", context["study"], context["experiment"], key) for key in arms})


def _references(row, members, doses):
    from .qc_gate import normalized, pair_links

    qc = row["qc"]
    evidence = qc["checks"]["QC-5"].get("evidence") or {}
    if qc.get("pair_tier") not in {"exact_dose", "interpolated_dose"}:
        return (), "pair_tier_ineligible"
    replayed = dict(pair_links(row, doses))
    verified = []
    for member in members:
        pairing = evidence.get(member.id) or {}
        valid = replayed.get(member.id) or {}
        tier = pairing.get("tier")
        if tier != valid.get("tier") or tier not in {"exact_dose", "interpolated_dose"}:
            return (), "single_reference_mismatch"
        fields = ("evidence",) if tier == "exact_dose" else ("lower", "upper")
        endpoints = tuple(pairing.get(key) for key in fields)
        if any(not record or record != valid.get(key) or not _known(record.get("id"))
               for key, record in zip(fields, endpoints)):
            return (), "single_source_unresolved"
        if tier == "interpolated_dose":
            weight = valid["upper_weight"]
            raw = (1 - weight) * endpoints[0]["reading"]["value"] + weight * endpoints[1]["reading"]["value"]
        else:
            raw = endpoints[0]["reading"]["value"]
        reading = dict(endpoints[0]["reading"], value=raw)
        result, _ = normalized({**row, "reading": reading})
        scale = _scale(reading, row["normalization"], result or {})
        if scale is None:
            return (), "single_reference_scale_unusable"
        resources = set().union(*(_measurement_resources(ref) | _control_resources(ref, ref["condition"])
                                   for ref in endpoints))
        inhibition = 1 - scale.ratio if 0 <= scale.ratio <= 1 else None
        verified.append(Reference(member.key, tier, scale.value, inhibition,
                                  tuple(sorted(resources)), endpoints))
    return tuple(verified), None


def _convert(row, chemical_keys, admitted_neighbors):
    layer = row["layer"]
    qc = row.get("qc") or {}
    checks = qc.get("checks") or {}
    if (qc.get("qualified") is not True or any(checks.get(f"QC-{i}", {}).get("status")
            not in {"pass", "not_applicable"} for i in range(1, 7))):
        return None, "audit_qc_not_qualified"
    members = row.get("members") or []
    doses = qc.get("dose_uM") or []
    size_ok = len(members) == {"D1": 1, "D2": 1, "D3": 2}.get(layer, len(members))
    if len(members) != len(doses) or not size_ok or (layer == "D4" and len(members) < 2):
        return None, "member_or_dose_count_invalid"
    if any(not dose or not _number(dose.get("uM")) or dose["uM"] <= 0 for dose in doses):
        return None, "canonical_dose_missing"
    roster = []
    for material, dose in zip(members, doses):
        key, mid = material.get("inchikey"), material.get("id")
        if not _known(key) or not _known(mid):
            return None, "member_identity_missing"
        chem = layer != "D4" and material.get("chemical_branch_eligible") is not False
        if layer == "D2":
            chem = chem and key in chemical_keys
        elif layer == "D3":
            chem = chem and (key in chemical_keys or material.get("natural") is True)
        elif layer == "D1":
            chem = chem and (key in chemical_keys or row["id"] in admitted_neighbors)
        roster.append(Member(mid, key, dose["uM"], chem and bool(material.get("smiles")
                             or material.get("fingerprint_on_bits")), material))
    roster.sort(key=lambda m: (m.key, m.id))
    if len({member.key for member in roster}) != len(roster):
        return None, "duplicate_structure_within_treatment"
    comparison = row.get("normalization") or {}
    reading = row.get("reading") or {}
    from .qc_gate import molar_dose, normalized

    if any((canonical := molar_dose(material.get("dose"), material)) is None
           or canonical["uM"] != dose["uM"] for material, dose in zip(members, doses)):
        return None, "audited_canonical_dose_mismatch"
    replay, _ = normalized(row)
    if replay is None or replay != qc.get("normalization"):
        return None, "audited_normalization_mismatch"
    scale = _scale(reading, comparison, replay)
    if not scale:
        return None, "target_scale_unusable"
    potency = scale.method in {"assay_potency", "assay_inactive"}
    context = row.get("condition") or {}
    if not _known(context.get("study")) or not _known(context.get("experiment")):
        return None, "study_or_experiment_missing"
    if not potency and (not all(_known(context.get(k)) for k in ("stimulus", "time", "model"))
                        or context.get("conflicting_source_conditions")):
        return None, "fixed_effect_conditions_unresolved"
    endpoint = row.get("endpoint") or {}
    axis = endpoint.get("axis")
    target = endpoint.get("canonical_endpoint") or endpoint.get("name") or context.get("endpoint")
    if not _known(target) or (layer != "D4" and axis not in P9) or (potency and layer != "D1"):
        return None, "endpoint_or_target_channel_unavailable"
    if layer == "D4" and (not endpoint.get("immune_gene_or_protein") or row.get("learning") != "same_dose"):
        return None, "d4_panel_or_dose_not_qualified"
    target = str(target)
    resources = _measurement_resources(row) | _control_resources(row, context)
    refs = ()
    if layer in {"D3", "D4"}:
        refs, error = _references(row, roster, doses)
        if error:
            return None, error
        resources.update(resource for ref in refs for resource in ref.resources)
    study, experiment = str(context["study"]), str(context["experiment"])
    batch = _json([study, experiment, context.get("batch"), context.get("plate")])
    panel = (layer, batch, _json([context.get(field) for field in (*CONTEXT_FIELDS, "time")]),
             tuple((member.key, float(format(member.dose_uM, ".12g"))) for member in roster))
    if context.get("input_key"):
        panel += (str(context["input_key"]),)
        resources.add(("panel", _json(panel[1:])))
    elif layer in {"D1", "D2"} and _known(row.get("treatment_arm")):
        panel += (str(row["treatment_arm"]),)
        resources.add(("panel", _json(panel[1:])))
    else:
        panel += (row["id"],)
    original = row.get("original_measurement_key") or min(_ids(row.get("source_keys") or ()),
                                                          default=row.get("observed_id") or row["id"])
    return Observation(row["id"], layer, original, tuple(roster), study, experiment, batch,
                       axis, target, panel, scale, refs, tuple(sorted(resources)), row), None


def adapt_qualified(layers, gate, seeds, *, versions=None, auxiliary_endpoints=None):
    """In-memory engineering interface; use load_audit for a research run."""
    seeds = tuple(seeds)
    by_seed = {seed["seed_id"]: seed for seed in seeds}
    if len(by_seed) != len(seeds):
        raise ValueError("duplicate seed IDs")

    def seed_keys(field):
        ids = gate[field]
        if len(set(ids)) != len(ids) or any(mid not in by_seed or not _known(
                by_seed[mid].get("inchikey")) for mid in ids):
            raise ValueError(f"unresolved {field}")
        return {by_seed[mid]["inchikey"] for mid in ids}

    core = seed_keys("formal_core_ids")
    chemical = seed_keys("chemical_branch_eligible_ids")
    anchors = seed_keys("anchor_only_ids")
    if not core <= chemical or anchors & chemical:
        raise ValueError("inconsistent gate pool memberships")
    allowed_seeds = gate["chemical_branch_eligible_ids"]
    admitted_neighbors = {rid for mid in allowed_seeds for rid in by_seed[mid].get("d1_record_ids", ())}
    allowed_d3 = {row["id"]: row for row in gate["gate3"]["rows"]}
    if len(allowed_d3) != len(gate["gate3"]["rows"]):
        raise ValueError("duplicate gate3 row IDs")
    observations, excluded, seen = {}, {}, set()
    for layer in LAYERS:
        for row in layers[layer]:
            rid = row.get("id")
            if not isinstance(rid, str) or not _known(rid) or rid in seen:
                raise ValueError(f"duplicate or missing observation ID: {rid!r}")
            seen.add(rid)
            if row.get("layer") != layer:
                raise ValueError(f"{rid}: layer disagrees with qualified export")
            reason = None
            if layer == "D3" and rid not in allowed_d3:
                reason = "outside_gate3_rows"
            if layer == "D1" and rid not in admitted_neighbors and not any(
                    member.get("inchikey") in chemical for member in row.get("members", ())):
                reason = "outside_gate1_chemical_pool"
            if layer == "D2" and not any(member.get("inchikey") in core | anchors
                                         for member in row.get("members", ())):
                reason = "outside_anchored_pool"
            obs = None
            if reason is None:
                obs, reason = _convert(row, chemical, admitted_neighbors)
            if obs is not None and layer == "D3":
                gate_row = allowed_d3[rid]
                if (not core.intersection(obs.keys) or tuple(gate_row["pair"]) != obs.keys
                        or tuple(gate_row["dose_uM"]) != tuple(
                            float(format(member.dose_uM, ".12g")) for member in obs.members)
                        or gate_row["original_key"] != obs.original_key
                        or gate_row["condition"] != row["condition"]):
                    raise ValueError(f"{rid}: inconsistent gate3 membership, dose or provenance")
            if obs is None:
                excluded[rid] = {"reason": reason, "layer": layer, "qc": row.get("qc"),
                                 "condition": row.get("condition"), "source": row.get("source")}
            else:
                observations[rid] = obs
    if set(allowed_d3) - seen:
        raise ValueError("gate3 references missing qualified observations")
    actual_aux = {obs.endpoint for obs in observations.values() if obs.layer == "D4"}
    aux = tuple(sorted(actual_aux)) if auxiliary_endpoints is None else tuple(auxiliary_endpoints)
    if len(set(aux)) != len(aux) or not actual_aux <= set(aux):
        raise ValueError("D4 auxiliary schema has duplicate or missing endpoint columns")
    return Dataset(dict(sorted(observations.items())), dict(sorted(excluded.items())), tuple(sorted(core)),
                   tuple(sorted(chemical)), tuple(sorted(anchors)), aux,
                   gate["training_permitted"] is True, gate.get("stop_reason"), versions or {},
                   {name: gate["gate3"].get(name) for name in GATE_LIMITS})


def _gate3_counts(rows):
    return {"pairs": len({tuple(row["pair"]) for row in rows}),
            "dose_stimulus_conditions": len({(tuple(row["pair"]), tuple(row["dose_uM"]),
                  _json(row["condition"]["stimulus"])) for row in rows}),
            "combination_readouts": len(rows)}


def load_audit(audit_dir):
    """Verify the B001 files consumed by adaptation, then apply the recorded decision."""
    root = Path(audit_dir).resolve()
    manifest = _read(root / "manifest.json")
    if manifest.get("version") != 1 or manifest.get("run_id") != root.parent.name:
        raise ValueError("audit manifest version or run ID mismatch")
    outputs = manifest["records"]["outputs"]
    records = {Path(r["path"]).resolve(): r["sha256"] for r in outputs}
    if len(records) != len(outputs):
        raise ValueError("ambiguous audit output manifest paths")
    versions = {"manifest.json": _sha(root / "manifest.json")}

    def checked(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path not in records or _sha(path) != records[path]:
            raise ValueError(f"audit output absent, outside audit or changed: {name}")
        versions[name] = records[path]
        return path

    gate = _read(checked("gate_decision.json"))
    if gate.get("schema_version") != 1 or gate.get("run_id") != manifest["run_id"]:
        raise ValueError("gate schema version or run ID mismatch")
    seeds = _read(checked("analog_coverage.json"))["seeds"]
    if any(set(gate[field]) != {row["seed_id"] for row in seeds if eligible(row)}
           for field, eligible in (
               ("formal_core_ids", lambda row: row["formal_core"]),
               ("chemical_branch_eligible_ids", lambda row: row["gate1"]),
               ("anchor_only_ids", lambda row: row["gate2"] and not row["gate1"]))):
        raise ValueError("gate memberships disagree with analog coverage")
    gate3 = gate["gate3"]
    rows = gate3["rows"]
    original_keys = [row["original_key"] for row in rows]
    if len(set(original_keys)) != len(original_keys):
        raise ValueError("duplicate gate3 original observations")
    actual = _gate3_counts(rows)
    threshold = all(actual[k] >= limit for k, limit in GATE_LIMITS.items())
    permit = gate.get("training_permitted")
    if (actual != {key: gate3.get(key) for key in actual}
            or gate3.get("thresholds") != GATE_LIMITS
            or gate.get("thresholds", {}).get("gate3") != GATE_LIMITS
            or gate3.get("reaches_threshold") is not threshold
            or type(permit) is not bool
            or (permit and (not threshold or not gate["formal_core_ids"] or gate.get("stop_reason")
                           or gate.get("counts_are") != "reviewed_counts"
                           or gate.get("coverage_execution_complete_for_documented_scope") is not True))
            or (not permit and not _known(gate.get("stop_reason")))):
        raise ValueError("gate3 counts, absolute thresholds or permission inconsistent")
    if set(gate["qualified_paths"]) != set(LAYERS):
        raise ValueError("missing or unexpected qualified layers")
    paths = {layer: checked(gate["qualified_paths"][layer]) for layer in LAYERS}
    if len(set(paths.values())) != len(LAYERS):
        raise ValueError("qualified layer paths must be distinct")
    layers = {layer: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
              for layer, path in paths.items()}
    dataset = adapt_qualified(layers, gate, seeds, versions=versions)
    if permit:
        retained = [row for row in rows if row["id"] in dataset.observations]
        usable = _gate3_counts(retained)
        if any(usable[key] < limit for key, limit in GATE_LIMITS.items()):
            return replace(dataset, training_permitted=False,
                           stop_reason="model_usable_combination_counts_below_thresholds")
    return dataset


@dataclass(frozen=True)
class FrozenVectors:
    vectors: dict
    dimension: int
    provenance: dict

    @classmethod
    def load(cls, manifest_path):
        path = Path(manifest_path).resolve()
        manifest = _read(path)
        if (manifest.get("schema_version") != 1 or manifest.get("frozen") is not True
                or not _known(manifest.get("encoder")) or not _known(manifest.get("encoder_revision"))
                or not re.fullmatch(r"[0-9a-f]{64}", manifest.get("encoder_sha256", ""))):
            raise ValueError("frozen encoder provenance is incomplete")
        vectors_path = (path.parent / manifest["vectors_path"]).resolve()
        if (not vectors_path.is_relative_to(path.parent)
                or _sha(vectors_path) != manifest.get("vectors_sha256")):
            raise ValueError("frozen vector file absent, outside manifest root or changed")
        dimension = manifest.get("dimension")
        if type(dimension) is not int or dimension < 1:
            raise ValueError("invalid frozen embedding dimension")
        vectors = {}
        for line in vectors_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            key, vector = record["inchikey"], record["vector"]
            if (not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key)
                    or key in vectors or len(vector) != dimension or not all(map(_number, vector))):
                raise ValueError(f"invalid or duplicate frozen embedding: {key}")
            array = np.asarray(vector, dtype=np.float64)
            array.setflags(write=False)
            vectors[key] = array
        if not vectors:
            raise ValueError("empty frozen vector file")
        return cls(vectors, dimension, {**manifest, "manifest_sha256": _sha(path)})


def _fingerprints(members):
    from .identity import structure

    recorded = []
    for member in members:
        if member.material.get("smiles"):
            molecular = structure(member.material["smiles"])
            if molecular["inchikey"] != member.key:
                raise ValueError(f"fingerprint identity mismatch: {member.key}")
            bits = molecular["fingerprint_on_bits"]
            declared = member.material.get("fingerprint_on_bits")
            if declared is not None and set(bits) != set(declared):
                raise ValueError(f"fingerprint contents disagree with parent structure: {member.key}")
        else:
            bits = member.material["fingerprint_on_bits"]
        recorded.append(bits)
    return morgan_fingerprints(recorded)


def _category(value):
    return _json(value) if _known(value) else UNKNOWN


def _hours(value):
    if not isinstance(value, str):
        return None
    matched = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(min(?:utes?)?|h(?:ours?)?|hr|d(?:ays?)?|s(?:ec)?)\s*",
                           value.casefold())
    if not matched:
        return None
    amount, unit = matched.groups()
    return float(amount) * {"m": 1 / 60, "h": 1, "d": 24, "s": 1 / 3600}[unit[0]]


def _center_scale(values):
    values = np.asarray(values, dtype=np.float64)
    constant = np.all(values == values[0], axis=0)
    center = np.where(constant, values[0], values.mean(axis=0))
    scale = np.where(constant, 1, values.std(axis=0))
    return center, scale


def _matched_values(items, getter):
    """Keep a value per measured slot only when the source readings agree."""
    grouped = defaultdict(set)
    for item in items:
        for slot, value in getter(item):
            grouped[slot].add(value)
    return {slot: next(iter(values)) for slot, values in grouped.items() if len(values) == 1}


@dataclass(frozen=True)
class InputBatch:
    ids: tuple
    layers: tuple
    members: tuple
    inputs: dict
    unavailable: dict

    def tensors(self, *, device=None):
        """The seven keyword arguments accepted by DBARNet.forward."""
        import torch

        return {name: torch.as_tensor(value, device=device) for name, value in self.inputs.items()}


@dataclass(frozen=True)
class ScoreReference:
    additive: float | None
    bliss: float | None
    residual: float | None
    b1_unavailable: str | None
    reference_members: tuple

    @property
    def b1(self):
        return self.additive if self.b1_unavailable is None else None


class FoldFeatures:
    """Bind all fit statistics and later materialization to a verified fold."""

    def __init__(self, dataset, fold, *, chemistry="C1", frozen_vectors=None, fit_ids=None):
        from .splits import verify_fold

        verify_fold(dataset, fold)
        if fold.status != "ready":
            raise ValueError(f"fold is ineligible: {fold.reasons}")
        if chemistry not in {"C1", "C2", "Morgan"}:
            raise ValueError("unknown chemistry encoding")
        if chemistry == "C2" and not isinstance(frozen_vectors, FrozenVectors):
            raise ValueError("C2 requires locally frozen vectors and a verified provenance manifest")
        self.dataset, self.fold, self.chemistry = dataset, fold, chemistry
        self.frozen_vectors = frozen_vectors
        train = self._side_rows("train", fit_ids)
        self.fit_ids = tuple(row.id for row in train)
        fit = {member.key: member for row in train for member in row.members
               if member.chemical_allowed and member.key not in fold.validation_molecules}
        self.missing_fit_keys = tuple(sorted(set(fit) - set(frozen_vectors.vectors))) if chemistry == "C2" else ()
        self.fit_keys = tuple(sorted(set(fit) - set(self.missing_fit_keys)))
        self.kpca = None
        self.vector_center = self.vector_scale = None
        if chemistry == "C1":
            self.chem_dim = 128
            if self.fit_keys:
                self.kpca = TanimotoKPCA().fit(self.fit_keys, _fingerprints(fit[key] for key in self.fit_keys))
        elif chemistry == "C2":
            self.chem_dim = frozen_vectors.dimension
            if self.fit_keys:
                self.vector_center, self.vector_scale = _center_scale(
                    [frozen_vectors.vectors[key] for key in self.fit_keys])
        else:
            self.chem_dim = 2048
        self.categories = {}
        for field in CONTEXT_FIELDS:
            values = {_category(row.raw["condition"].get(field)) for row in train} - {UNKNOWN}
            self.categories[field] = (UNKNOWN, *sorted(values))
        fit_times = [hours for row in train if (hours := _hours(row.raw["condition"].get("time"))) is not None]
        self.time_center, self.time_scale = (tuple(map(float, _center_scale(fit_times)))
                                             if fit_times else (0.0, 1.0))
        self.context_dim = sum(map(len, self.categories.values())) + 2
        self.biology_dim = len(P9)
        self.aux_dim = len(dataset.aux_endpoints)
        self._lookup = {}
        self._panels = {}

    def _rows(self, ids):
        return [self.dataset.observations[key] for key in ids]

    def _side_rows(self, side, ids=None):
        if side not in {"train", "validation", "test"}:
            raise ValueError("side must be train, validation or test")
        partition = getattr(self.fold, side)
        requested = tuple(partition if ids is None else ids)
        if len(set(requested)) != len(requested) or not set(requested) <= set(partition):
            raise ValueError(f"requested rows not unique or outside {side}")
        return self._rows(requested)

    def _side_panels(self, side):
        if side not in self._panels:
            panels = defaultdict(list)
            for row in self._side_rows(side):
                panels[row.panel].append(row)
            self._panels[side] = panels
        return self._panels[side]

    def _chem(self, member):
        if not member.chemical_allowed:
            return None
        if member.key in self._lookup:
            return self._lookup[member.key]
        result = None
        if self.chemistry == "C2":
            vector = self.frozen_vectors.vectors.get(member.key)
            if vector is not None and self.vector_center is not None:
                result = (vector - self.vector_center) / self.vector_scale
        elif self.chemistry == "Morgan" or self.kpca is not None:
            bits = _fingerprints([member])
            result = (bits if self.chemistry == "Morgan" else self.kpca.transform(bits))[0]
        self._lookup[member.key] = result
        return result

    def state_dict(self):
        """JSON-compatible transforms and the exact observation and molecule fit IDs."""
        c1 = self.kpca.state_dict() if self.kpca else None
        return {"fold_id": self.fold.id, "chemistry": self.chemistry, "fit_ids": self.fit_ids,
                "fit_molecule_keys": self.fit_keys, "missing_fit_molecule_keys": self.missing_fit_keys,
                "validation_molecules": self.fold.validation_molecules,
                "mask_only_molecules": self.fold.blind_keys,
                "categories": self.categories, "time_center": self.time_center, "time_scale": self.time_scale,
                "p9": P9, "aux_endpoints": self.dataset.aux_endpoints,
                "kpca": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c1.items()} if c1 else None,
                "c2_provenance": self.frozen_vectors.provenance if self.chemistry == "C2" else None,
                "c2_center": self.vector_center.tolist() if self.vector_center is not None else None,
                "c2_scale": self.vector_scale.tolist() if self.vector_scale is not None else None}

    def comparison_status(self, side, ids=None):
        rows = self._side_rows(side, ids)
        missing = {row.id: tuple(member.key for member in row.members if self._chem(member) is None)
                   for row in rows if row.layer != "D4"}
        missing = {key: values for key, values in missing.items() if values}
        return {"eligible": bool(rows) and not missing and not self.missing_fit_keys and bool(self.fit_keys),
                "missing_by_observation": missing, "missing_fit_molecules": self.missing_fit_keys}

    def panel_groups(self, side, ids=None):
        """Group original panels without averaging repeated outputs or merging targets."""
        grouped = defaultdict(list)
        for row in self._side_rows(side, ids):
            grouped[row.panel].append(row)
        result = []
        for _, panel in sorted(grouped.items()):
            packets = []
            counts = defaultdict(int)
            for row in sorted(panel, key=lambda o: o.id):
                slot = self._target_slot(row)
                index = counts[slot]
                counts[slot] += 1
                if index == len(packets):
                    packets.append([])
                packets[index].append(row.id)
            result.extend(tuple(packet) for packet in packets)
        return tuple(result)

    def _bio(self, row, panel, mode):
        if mode == "chem_only":
            return {}
        if row.layer in {"D3", "D4"}:
            return _matched_values(panel, lambda o: (
                ((r.member_key, P9.index(o.axis)), r.value) for r in o.references
                if o.axis in P9 and r.member_key not in self.fold.blind_keys))
        return _matched_values(panel, lambda o: (
            [((o.keys[0], P9.index(o.axis)), o.scale.value)]
            if o.axis in P9 and o.axis != row.axis and not o.potency
            and o.keys[0] not in self.fold.blind_keys else []))

    def batch(self, side, groups, *, mode, single_alignment=False):
        """Build forward inputs without labels, reference scores or fitting."""
        if mode not in {"chem_only", "bio_assisted", "train_dropout"}:
            raise ValueError("unknown modality mode")
        if mode == "train_dropout" and side != "train":
            raise ValueError("training modality routing only applies to train rows")
        groups = self._groups(side, groups)
        if single_alignment and (side == "test" or mode != "chem_only" or any(
                group[0].layer not in {"D1", "D2"} for group in groups)):
            raise ValueError("single alignment requires a train/validation single-only chemical forward")
        panels = self._side_panels(side)
        size = len(groups)
        width = max((len(group[0].members) for group in groups), default=1)
        chem = np.zeros((size, width, self.chem_dim), dtype=np.float32)
        shape = (size, width)
        has_chem = np.zeros(shape, dtype=bool)
        valid = np.zeros(shape, dtype=bool)
        dose = np.zeros(shape, dtype=np.float32)
        bio = np.zeros((*shape, len(P9)), dtype=np.float32)
        bio_mask = np.zeros(bio.shape, dtype=bool)
        context = np.zeros((size, self.context_dim), dtype=np.float32)
        unavailable = {}
        for i, group in enumerate(groups):
            row = group[0]
            measured = self._bio(row, panels[row.panel], mode)
            if single_alignment:
                # DBARNet ignores s_bio for chemical predictions and uses it only for alignment.
                measured = _matched_values(panels[row.panel], lambda o: (
                    [((o.keys[0], P9.index(o.axis)), o.scale.value)] if not o.potency else []))
            elif row.layer in {"D1", "D2"}:
                # One batched single may supervise several P9 axes.
                target_axes = {P9.index(o.axis) for o in group if o.axis in P9}
                measured = {slot: value for slot, value in measured.items() if slot[1] not in target_axes}
            failures = []
            for j, member in enumerate(row.members):
                vector = self._chem(member)
                if vector is not None:
                    chem[i, j] = vector
                    has_chem[i, j] = True
                valid[i, j] = True
                dose[i, j] = member.dose_uM
                for k in range(len(P9)):
                    if (member.key, k) in measured:
                        bio[i, j, k] = measured[member.key, k]
                        bio_mask[i, j, k] = True
                if not has_chem[i, j] and (mode == "chem_only" or not bio_mask[i, j].any()):
                    failures.append(member.key)
            if failures:
                unavailable[tuple(o.id for o in group)] = {"reason": "required_member_modality_unavailable",
                                                            "members": tuple(failures)}
            context[i] = self.context_vector(row.raw["condition"])
        return InputBatch(tuple(tuple(o.id for o in group) for group in groups),
                          tuple(group[0].layer for group in groups),
                          tuple(group[0].keys for group in groups),
                          dict(x_chem=chem, has_chem=has_chem, s_bio=bio, m_bio=bio_mask,
                               dose_uM=dose, valid_mask=valid, ctx_vec=context), unavailable)

    def context_vector(self, condition):
        context = np.zeros(self.context_dim, dtype=np.float32)
        offset = 0
        for field, categories in self.categories.items():
            category = _category(condition.get(field))
            context[offset + (categories.index(category) if category in categories else 0)] = 1
            offset += len(categories)
        hours = _hours(condition.get("time"))
        if hours is None:
            context[offset + 1] = 1
        else:
            context[offset] = (hours - self.time_center) / self.time_scale
        return context

    def _groups(self, side, groups):
        definitions = tuple((group,) if isinstance(group, str) else tuple(group) for group in groups)
        if any(not group for group in definitions):
            raise ValueError("empty batch panel")
        self._side_rows(side, [rid for group in definitions for rid in group])
        result = tuple(self._rows(group) for group in definitions)
        for rows in result:
            if any(row.panel != rows[0].panel for row in rows):
                raise ValueError("batch group spans multiple original treatment panels")
        return result

    def _target_slot(self, row):
        if row.potency:
            return "potency", P9.index(row.axis)
        if row.layer == "D4" or (row.layer == "D3" and row.axis is None):
            return "aux", self.dataset.aux_endpoints.index(row.endpoint)
        return ("combined" if row.layer == "D3" else "single"), P9.index(row.axis)

    def supervision(self, side, groups, *, device=None):
        """Return stage-specific targets and masks, separately from model inputs."""
        import torch

        if side == "test":
            raise ValueError("use scoring for test observations")
        groups = self._groups(side, groups)
        specs = {"single": len(P9), "combined": len(P9), "aux": self.aux_dim, "core_residual": len(P9),
                 "aux_residual": self.aux_dim, "potency": len(P9)}
        values = {key: np.zeros((len(groups), width), dtype=np.float64) for key, width in specs.items()}
        masks = {key: np.zeros(value.shape, dtype=bool) for key, value in values.items()}
        for i, group in enumerate(groups):
            visited = set()
            for row in group:
                channel, col = self._target_slot(row)
                if (channel, col) in visited:
                    raise ValueError(f"duplicate supervision slot: {row.id}; batch distinct observations separately")
                visited.add((channel, col))
                values[channel][i, col] = row.scale.value
                masks[channel][i, col] = True
                if (target := row.residual_target) is not None:
                    residual = "aux_residual" if channel == "aux" else "core_residual"
                    values[residual][i, col] = target
                    masks[residual][i, col] = True
        tensors = {key: (torch.as_tensor(values[key], device=device), torch.as_tensor(masks[key], device=device))
                   for key in specs if key != "potency"}
        members = max((len(group[0].members) for group in groups), default=1)
        potency_shape = (len(groups), members, len(P9))
        potency_values = np.zeros(potency_shape, dtype=np.float64)
        potency_masks = np.zeros(potency_shape, dtype=bool)
        potency_values[:, 0] = values["potency"]
        potency_masks[:, 0] = masks["potency"]
        tensors["potency"] = (torch.as_tensor(potency_values, device=device),
                              torch.as_tensor(potency_masks, device=device))
        return tensors

    def scoring(self, side, ids=None, *, mode):
        """Scoring-only truth and B1 reference with explicit forward eligibility."""
        if mode not in {"bio_assisted", "chem_only"}:
            raise ValueError("scoring mode must be bio_assisted or chem_only")
        result = {}
        for row in self._side_rows(side, ids):
            refs = row.references
            reason = ("no_qc_matched_references" if not refs else
                      "heldout_monomer_biological_reference_blinded"
                      if set(row.keys).intersection(self.fold.blind_keys) else
                      "biological_inputs_not_permitted_in_chem_only" if mode == "chem_only" else None)
            add = sum(ref.value for ref in refs) if refs else None
            bliss = (1 - math.prod(1 - ref.inhibition for ref in refs)
                     if refs and all(ref.inhibition is not None for ref in refs) else None)
            result[row.id] = {"observation": row, "truth": row.scale.value,
                              "reference": ScoreReference(add, bliss,
                              row.scale.value - add if add is not None else None,
                              reason, tuple(ref.member_key for ref in refs))}
        return result
