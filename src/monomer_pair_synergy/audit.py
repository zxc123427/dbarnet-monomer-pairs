"""Offline reconciliation for the frozen local monomer-pair inventory."""

import csv
from collections import Counter, defaultdict
import hashlib
import json
import gzip
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile
from xml.etree import ElementTree as ET

from rdkit import rdBase

from .endpoint_identity import DEFAULT_REGISTRY, NON_GENE_ANALYTES, POLICY_VERSION, EndpointRegistry, normalized_text
from .identity import PARAMETERS, catalogs, name_key, structure
from .qc_gate import QC_VERSION, comparable_reading, dose_relation, evaluate, molar_dose, number, readout, reading_reference

LAYERS = ("D1", "D2", "D3", "D4")
BATCH = "20261123T024028-e37649"
SNAPSHOT = "snapshot-3a62f9f2143c6ef79aca3783"
AXES = {
    "TNF": r"\btnf\s*(?:-?\s*(?:alpha|α))?\b",
    "IL1B": r"\bil\s*-?\s*1\s*-?\s*(?:b|beta)\b",
    "IL6": r"\bil\s*-?\s*6\b",
    "CHEMOKINE": r"\b(?:cxcl8|ccl2|il\s*-?\s*8|mcp\s*-?\s*1)\b",
    "PGE2_COX2": r"\b(?:pge[2₂]|ptgs2|cox\s*-?\s*2)\b",
    "NO_INOS": r"\b(?:inos|nos2|nitrite|nitric oxide|griess)\b|\bNO\s+(?:release|production)",
    "NFKB": r"\b(?:rela|nfkbia|nf\s*-?\s*[κk]\s*b(?:\s*p65)?)\b",
    "OX_NRF2": r"\b(?:nrf2|nfe2l2|hmox1|ros|are reporter)\b",
    "ALARMIN": r"\b(?:mif|hmgb1)\b",
}
D4_LAYERS = {"rna", "total_protein", "secreted_protein", "extracellular_protein",
             "phosphorylation", "enzyme_activity", "localized_protein", "protein"}
D4_CATEGORIES = {"inflammatory_mediator", "gingival_local_inflammation", "upstream_signaling",
                 "immune_cell_signaling", "innate_immune_response"}
KNOWN_IMMUNE = {"c3", "cd38", "cd44", "cd58", "cd83", "cd86", "cd80", "cd14", "tlr2", "tlr4",
                "myd88", "stat1", "stat3", "socs1", "socs3", "irf1", "irf7", "irf9",
                "nos2", "ptgs2", "hmgb1", "mif", "tnfaip3", "nfe2l2", "hmox1", "nlrp3"}
AXIS_TARGETS = {
    "tnf": "TNF", "il1b": "IL1B", "il6": "IL6", "cxcl8": "CHEMOKINE", "ccl2": "CHEMOKINE",
    "pge2": "PGE2_COX2", "ptgs2": "PGE2_COX2", "nos2": "NO_INOS", "nitrite": "NO_INOS",
    "no": "NO_INOS", "nitricoxide": "NO_INOS", "rela": "NFKB", "nfkbia": "NFKB",
    "nfe2l2": "OX_NRF2", "hmox1": "OX_NRF2", "ros": "OX_NRF2", "hmgb1": "ALARMIN", "mif": "ALARMIN",
}
MODEL = re.compile(r"PBMC|THP[- ]?1|RAW\s*264\.?7|J774A\.?1|\bHGF\b|\bHGEK\b|\bhPDLC\b|"
                   r"primary (?:human )?macrophage|gingival fibroblast|gingival epithelial|"
                   r"periodontal ligament cell|3D human gingiv|牙龈成纤维|牙龈上皮|牙周膜细胞", re.I)
STIMULUS = re.compile(r"(?:P\.\s*gingivalis[- ]*)?\bLPS\b|Pam3CSK4|\bR848\b|"
                      r"IL[- ]?1[βb]|TNF[- ]?(?:α|alpha)|\bCpG\b|FSL-1|(?:poly\(I:C\))", re.I)


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2 ** 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as handle:
        for row in handle:
            if row.strip():
                yield json.loads(row)


def table(path, delimiter="\t"):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_table(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: dump(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def tagged(key, *parts):
    return key + "-" + hashlib.sha256(dump(parts).encode()).hexdigest()[:24]


def member_uM_at_least(member, threshold):
    dose = molar_dose(member.get("dose"), member)
    return bool(dose and dose["uM"] >= threshold)


def measurement(reading):
    return {**reading, "reported_statistic": reading.get("scale"),
            "reported_variability": reading.get("variability"),
            "reported_variability_type": reading.get("variability_type"),
            "reported_n": reading.get("n"),
            "statistics_status": {field: "reported" if reading.get(field) is not None else "not_reported"
                                  for field in ("scale", "variability", "variability_type", "n")}}


def endpoint_info(endpoint, reading, endpoint_id=None, layers=(), categories=(), registry=DEFAULT_REGISTRY):
    text = " ".join(normalized_text(endpoint.get(k)) for k in ("name", "analyte", "definition"))
    analyte = endpoint.get("analyte") or endpoint.get("name")
    canonical, identity = registry.resolve(endpoint, reading)
    axis = AXIS_TARGETS.get(canonical)
    if not axis and not canonical:
        axis = next((name for name, pattern in AXES.items() if re.search(pattern, text.replace("_", " "), re.I)), None)
    scope = bool(canonical not in NON_GENE_ANALYTES and set(layers) & D4_LAYERS and
                 (set(categories) & D4_CATEGORIES or canonical in KNOWN_IMMUNE or axis
                  or re.fullmatch(r"(?:il|cxcl|ccl|ccr|tlr)\d+[a-z]?", canonical or "")))
    return {"id": endpoint_id or endpoint.get("id") or tagged("endpoint", endpoint),
            "analyte": analyte, "name": endpoint.get("name"),
            "method": endpoint.get("method"), "matrix": endpoint.get("matrix"),
            "unit": reading.get("unit") or endpoint.get("unit"), "axis": axis,
            "canonical_endpoint": canonical, "endpoint_identity": identity, "immune_scope_candidate": scope,
            "measurement_layers": list(layers), "mechanism_categories": list(categories),
            "immune_gene_or_protein": bool(scope and canonical), "definition": endpoint.get("definition"),
            **{k: endpoint[k] for k in ("gene_id", "ensembl_gene_id", "hgnc_id", "uniprot_id", "feature") if k in endpoint}}


class Inputs:
    def __init__(self, root, upstream):
        self.root = root
        self.upstream = upstream
        self.used = {}
        self.urls = defaultdict(list)
        self.resolved = {}
        self.s04 = {}
        self.s04_method = None
        self.endpoint_registry = DEFAULT_REGISTRY

    def record(self, path, purpose):
        path = path.resolve()
        record = self.used.get(path)
        if record is None:
            record = {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size, "purposes": []}
            self.used[path] = record
        if purpose not in record["purposes"]:
            record["purposes"].append(purpose)
        return record

    def resolve(self, item):
        path = item.get("path") or item.get("file")
        wanted = item.get("sha256")
        url = item.get("url")
        memo = (path, wanted, url)
        if memo in self.resolved:
            return self.resolved[memo]
        options = []
        if path:
            options.extend((self.root / path, self.upstream / path,
                            self.upstream / "runs/20261123T002922-e4daaf/pool_transfer" / path,
                            self.upstream / "runs/20261123T235157-681f9e/inputs" / path))
        if url:
            options.extend(self.urls.get(url, []))
        for candidate in dict.fromkeys(options):
            if candidate.is_file():
                if candidate.suffix == ".docx":
                    try:
                        with ZipFile(candidate) as archive:
                            if "word/document.xml" not in archive.namelist():
                                continue
                    except BadZipFile:
                        continue
                frozen = self.record(candidate, "primary_source_asset")
                if not wanted or frozen["sha256"] == wanted:
                    result = {"local_path": frozen["path"], "sha256": frozen["sha256"],
                              "asset_status": "local_hash_verified" if wanted else "local_asset_at_indexed_url"}
                    self.resolved[memo] = result
                    return result
        result = {"asset_status": "missing_or_hash_mismatch"}
        self.resolved[memo] = result
        return result

    def source(self, study, reading, locator=()):
        evidence = []
        for record in list(reading.get("source_evidence") or []) + list(locator or []):
            if not isinstance(record, dict):
                continue
            enriched = {**record, **self.resolve(record)}
            if enriched not in evidence:
                evidence.append(enriched)
        location = reading.get("location")
        doi = study if study and re.match(r"^10\.\d{4,9}/", study) else None
        asset = next((r for r in evidence if r.get("local_path") and location and r.get("location") == location),
                     None)
        # A primary file merely cited in Methods does not establish the printed endpoint value.
        verification = "hash_and_legacy_original_extraction"
        if study == "10.1002/mnfr.201400799" and location:
            coords = re.search(r"Table S([123]), row (\d+).*?column (\d+)", location)
            if coords:
                key = tuple(map(int, coords.groups()))
                cell = self.s04.get(key)
                if cell:
                    numbers = re.findall(r"\d+(?:\.\d+)?", cell)
                    signed = -1 if "↓" in cell else 1
                    correct = (len(numbers) >= 2 and signed * float(numbers[0]) == reading.get("value")
                               and float(numbers[1]) == reading.get("variability"))
                    verification = "matched_primary_table_value_and_sd" if correct else "primary_table_value_disagrees"
                    if not correct:
                        asset = None
                else:
                    asset = None
        return {"doi": doi, "locator": location, "evidence": evidence, "verification": verification,
                "verified": bool(asset and doi), "verified_asset": asset}

    def read(self, path, purpose):
        self.record(path, purpose)
        return json.loads(path.read_text(encoding="utf-8"))

    def index_assets(self, doc, base):
        if isinstance(doc, dict):
            url = doc.get("url") or doc.get("final_url")
            raw = doc.get("path") or doc.get("file") or doc.get("local_name")
            if isinstance(url, str) and isinstance(raw, str):
                options = (self.root / raw, self.upstream / raw, base / raw, base / "originals" / raw)
                for path in options:
                    if path.is_file() and path not in self.urls[url]:
                        self.urls[url].append(path)
            for value in doc.values():
                if isinstance(value, (dict, list)):
                    self.index_assets(value, base)
        elif isinstance(doc, list):
            for row in doc:
                self.index_assets(row, base)


class Reconcile:
    def __init__(self, inputs, materials, material_evidence, seeds, molecules, history, singles,
                 references, experiment_lookup):
        self.inputs = inputs
        self.materials = materials
        self.material_evidence = material_evidence
        self.seeds = {s["inchikey"]: s for s in seeds if s["inchikey"]}
        self.seed_names = {name_key(alias): s for s in seeds for alias in [s["name"], *s["aliases"]]}
        self.molecules = molecules
        self.history = {row["observation_id"]: row for row in history}
        self.history_keys = {(row["canonical_study_id"], row["key"]["combination_observation_id"]): row for row in history}
        self.history_singles = list(singles.values())
        self.references = {**singles, **references}
        self.experiments = experiment_lookup
        self.source_ids = defaultdict(list)
        self.observation_ids = set()
        self.coverage = defaultdict(Counter)
        self.d4_groups = defaultdict(lambda: {"raw_endpoint_ids": set(), "prescreen_endpoint_ids": set(),
                                               "prescreen_endpoints": set(), "qc_endpoints": set(),
                                               "prescreen_unresolved_endpoint_ids": set(),
                                               "rows": 0, "qc_rows": 0, "study": None, "experiment": None})
        self.d4_count = Counter()
        self.raw_training = Counter()
        self.all_snapshot_endpoints = defaultdict(set)
        self.material_cache = {}
        self.d4_materials = {}
        self.reference_context = defaultdict(list)
        for ref in self.references.values():
            if ref.get("role") in {"comparison", "baseline", "negative_control"}:
                key = (ref.get("study_id"), ref.get("experiment_id"), ref.get("endpoint"), ref.get("time"))
                self.reference_context[key].append(ref)

    def material(self, member_id, dose, study=None):
        key = member_id, study
        if key not in self.material_cache:
            self.material_cache[key] = self.resolve_material(member_id, study)
        return {**self.material_cache[key], "dose": dose}

    def resolve_material(self, member_id, study):
        original = self.materials.get(member_id) or {}
        name = original.get("name", member_id)
        audit = self.material_evidence.get(member_id)
        hint = self.seed_names.get(name_key(name)) or self.seed_names.get(name_key(member_id))
        if member_id == "sodium-ferulate":
            hint = self.seed_names.get(name_key("trans-Ferulic acid"))
        material_type = original.get("kind") or original.get("type")
        structure_hint = original.get("structure_id") or {}
        if isinstance(structure_hint, str):
            structure_hint = {"value": structure_hint}
        explicitly_linked = bool(hint and structure_hint.get("source_locators") and hint.get("inchikey"))
        if not audit and explicitly_linked:
            molecule = self.molecules[hint["inchikey"]]
            audit = {k: molecule[k] for k in ("inchikey", "smiles", "parent_mw", "raw_smiles",
                                             "raw_inchikey", "raw_structure_mw", "removed_fragments")}
            audit.update(identity_status="verified", evidence={"source_material": original,
                         "seed_id": hint["id"]}, natural=True, family=hint["family"])
        excluded = material_type in {"extract", "whole_herb", "botanical", "formula", "fraction"}
        if not audit:
            audit = {"identity_status": "excluded" if excluded else "hold",
                     "evidence": {"source_material": original, "structure_status": "no verified reagent structure"}}
        # Historical structure parent/linkage and weighed salt form are independent claims.
        weighed_mass = {}
        if (member_id == "sodium-ferulate" and audit.get("identity_status") == "verified"):
            evidence_rows = audit["evidence"].get("actual_material_evidence", [])
            for row in evidence_rows:
                if (row.get("publication_id") == study
                        and re.search(r"dihydrate|二水合", row.get("finding", ""), re.I)):
                    weighed_mass = {"weighed_mw": audit["raw_structure_mw"], "parent_stoichiometry": 1,
                                    "weighed_mw_evidence": row}
                    break
        if (audit.get("identity_status") == "verified" and audit.get("raw_structure_mw")
                and not audit.get("removed_fragments") and explicitly_linked):
            weighed_mass = {"weighed_mw": audit["raw_structure_mw"], "parent_stoichiometry": 1,
                            "weighed_mw_evidence": structure_hint}
        evidence = audit.get("evidence") or {}
        return {**audit, **weighed_mass, "id": member_id, "name": name, "material_type": material_type,
                "seed_hint": hint.get("id") if hint else None,
                "saponin_evidence": bool((hint or {}).get("name") == "Glycyrrhizin" and evidence),
                "chemical_branch_eligible": audit.get("identity_status") == "verified" and audit.get("natural", False)}

    def refs(self, ids):
        return [self.references[rid] for rid in dict.fromkeys(ids) if rid in self.references]

    def quality(self, condition, members):
        if (self.inputs.s04_method and condition["study"] == "10.1002/mnfr.201400799"):
            ids = {m["id"] for m in members}
            return {"mode": "cellular", "method_evidence": self.inputs.s04_method,
                    "viability": {"same_system": False, "evidence": self.inputs.s04_method,
                                  "limitations": "24 h WST-1: 5–50 µM stated unaffected; raw rates unreported. "
                                                 "100 µM reductions in quercetin and naringenin. "
                                                 "Cannot infer a numeric viability rate for each treated arm."},
                    "cytotoxic": len(members) == 1 and bool(ids & {"que", "nar"})
                                 and member_uM_at_least(members[0], 100)}
        return {"mode": "cellular_or_unresolved"}

    def condition(self, row, endpoint, experiment):
        raw = row.get("treatment_condition") or {}
        model = raw.get("model") or experiment.get("model") or endpoint.get("matrix")
        sample = row.get("sample") or {}
        stimulus = sample.get("experimental_challenge") or experiment.get("stimulus")
        if stimulus in (None, "unknown", "unreported"):
            stimulus = None
            for field in (raw.get("source_condition"), raw.get("fixed_background"),
                          endpoint.get("normalization"), model):
                if field and (matched := STIMULUS.search(str(field))):
                    stimulus = matched.group(0).upper()
                    break
        return {"study": row["study_id"], "experiment": row["experiment_id"],
                "endpoint": endpoint.get("name"), "time": row.get("visit") or raw.get("time"),
                "model": model, "stimulus": stimulus, "input_key": row.get("input_key"),
                "plate": (row["reading"].get("detail") or {}).get("plate")
                if isinstance(row["reading"].get("detail"), dict) else None,
                "fixed_background": raw.get("fixed_background"),
                "sample": sample if sample else None}

    def single_record(self, ref, material, condition, comparator, history_status=None):
        ref_exp = self.experiments.get(ref.get("experiment_id"), {})
        same_experiment = (ref.get("experiment_id") == condition["experiment"]
                           and ref.get("study_id") == condition["study"])
        source = self.inputs.source(ref.get("study_id"), ref["reading"])
        reading_detail = ref["reading"].get("detail")
        direct = ref.get("condition") or ref.get("context") or {}
        sample = ref.get("sample") or {}
        detail = reading_detail if isinstance(reading_detail, dict) else {}
        context = {"study": ref.get("study_id"), "experiment": ref.get("experiment_id"),
                   "endpoint": ref.get("endpoint"), "time": ref.get("time")}
        declarations = {
            "model": (ref.get("model"), direct.get("model"), detail.get("model")),
            "stimulus": (ref.get("stimulus"), sample.get("experimental_challenge"),
                         direct.get("stimulus"), detail.get("stimulus")),
            "fixed_background": (ref.get("fixed_background"), direct.get("fixed_background"),
                                 detail.get("fixed_background")),
            "plate": (ref.get("plate"), direct.get("plate"), detail.get("plate")),
        }
        conflicts = {}
        for field, values in declarations.items():
            informative = [v for v in values if v and v not in ("unknown", "unreported")]
            if informative:
                context[field] = informative[0]
                if any(v != informative[0] for v in informative[1:]):
                    conflicts[field] = informative
            elif field != "plate":
                context[field] = condition.get(field) if same_experiment else ref_exp.get(field)
        if conflicts:
            context["conflicting_source_conditions"] = conflicts
        own_comparator = reading_reference(ref["reading"]) or ref.get("comparator_arm_id")
        reference_member = ref.get("member_ids", [])
        return {"id": ref["id"], "member": material["id"], "role": ref.get("role"),
                "member_ids": reference_member, "arm": ref.get("arm"),
                "dose": (ref.get("regimen") or {}).get("member_doses", {}).get(
                    reference_member[0] if len(reference_member) == 1 else material["id"]),
                "condition": context, "reading": {
                    **measurement(ref["reading"]), "comparator_arm_id": own_comparator}, "source": source,
                "individually_reported_dose_status": history_status,
                "original_id": ref.get("source_id"),
                "same_experiment_pairing_verified": bool(
                    same_experiment and own_comparator and own_comparator == comparator)}

    def normalized_context(self, reading, comparisons, condition):
        scale = reading.get("scale_evidence") or {}
        method = {"% change from vc": "signed_percent_change",
                  "% response vs lps control": "percent_response"}.get(str(reading.get("unit")).casefold())
        reference = scale.get("reference_arm_id")
        matched = [r for r in comparisons if r.get("arm") == reference
                   and r.get("experiment_id") == condition["experiment"] and
                   r.get("time") == condition["time"] and r.get("endpoint") == condition["endpoint"]]
        definition = (scale.get("definition") or "").casefold()
        observed = [r for r in matched if readout(r["reading"])]
        vehicle = "dmso" in definition or "solvent" in definition or "vehicle" in definition
        stimulant = bool(STIMULUS.search(definition))
        if (method == "signed_percent_change" and self.inputs.s04_method
                and condition["study"] == "10.1002/mnfr.201400799" and reference
                and stimulant and vehicle
                and self.inputs.source(condition["study"], reading)["verified"]):
            # The primary Methods identifies the 0.1% DMSO comparison and the supplement prints
            # signed changes from that stimulated vehicle. No unreported blank value is estimated.
            return {"same_batch": True, "method": method, "stimulus_vehicle": scale.get("reference_value"),
                    "vehicle_verified": True, "stimulus_verified": True,
                    "evidence": {"primary_method": self.inputs.s04_method, "source_scale": scale}}
        if method and observed:
            observed_vehicle = any(re.search(r"vehicle|dmso|solvent", r.get("arm_name") or "", re.I)
                                   for r in observed)
            return {"same_batch": True, "method": method, "stimulus_vehicle": scale.get("reference_value"),
                    "vehicle_verified": vehicle or observed_vehicle, "stimulus_verified": stimulant,
                    "evidence": {"source_scale": scale, "reference_arms": observed}}
        paired_refs = defaultdict(list)
        for ref in comparisons:
            if (ref.get("experiment_id") != condition["experiment"] or ref.get("time") != condition["time"]
                    or ref.get("endpoint") != condition["endpoint"] or ref.get("member_ids")
                    or not readout(ref["reading"]) or ref["reading"]["unit"] != reading.get("unit")):
                continue
            label = " ".join(str(ref.get(k) or "") for k in ("arm_name", "arm")).lower()
            if re.search(r"unstimulated|blank vehicle|basal vehicle|vehicle only|no stimulus", label):
                paired_refs["vehicle"].append(ref)
            elif re.search(r"lps only|lps plus vehicle|lps[- +]+vehicle|stimulus plus vehicle|stimulus control", label):
                paired_refs["stimulus_vehicle"].append(ref)
        if all(len(paired_refs[key]) == 1 for key in ("vehicle", "stimulus_vehicle")):
            verified = {k: refs[0] for k, refs in paired_refs.items()}
            attached = {k: self.inputs.source(condition["study"], ref["reading"]) for k, ref in verified.items()}
            if all(x["verified"] for x in attached.values()):
                return {"same_batch": True, "method": "blank_corrected_log2fc",
                        **{k: ref["reading"]["value"] for k, ref in verified.items()},
                        "evidence": attached}
        return {"same_batch": False, "evidence": {"source_scale": scale, "linked_comparisons": [
            {"id": r["id"], "role": r.get("role"), "arm": r.get("arm"), "arm_name": r.get("arm_name")}
            for r in comparisons]}}

    def reconcile(self, row, origin, *, d4_scan=False):
        observation_id = row["observation_id"]
        cover = self.coverage[origin]
        cover["observations"] += 1
        history = self.history.get(observation_id)
        if history is None:
            history = next((h for x in row.get("source_keys", [])
                            if (h := self.history_keys.get((row["study_id"], x.get("source_id"))))), None)
        if history:
            cover["history_mirror_rows"] += 1
        if d4_scan:
            self.raw_training[row["learning"]] += 1
            self.all_snapshot_endpoints[row["input_key"]].add(row["endpoint_id"])
        seen = observation_id in self.observation_ids
        if seen and not d4_scan:
            cover["mirrored_observations"] += 1
            return
        self.observation_ids.add(observation_id)
        endpoint = row["original_endpoint"]
        reading = row["reading"]
        comparator = reading_reference(reading) or row.get("comparator_reference_arm_id")
        if comparator:
            reading = {**reading, "comparator_arm_id": comparator}
        experiment = self.experiments.get(row["experiment_id"], {})
        condition = self.condition(row, endpoint, experiment)
        point = endpoint_info(endpoint, reading, row.get("endpoint_id"),
                              row.get("measurement_layers", []), row.get("mechanism_categories", []),
                              registry=self.inputs.endpoint_registry)
        treatment = row.get("treatment_condition") or {}
        doses = (treatment.get("regimen") or {}).get("member_doses", {})
        members = [self.material(member, doses.get(member), row["study_id"])
                   for member in row["formula_member_ids"]]
        has_seed = any(member.get("seed_hint") or member.get("inchikey") in self.seeds for member in members)
        exact_container = d4_scan and row["learning"] == "same_dose" and len(members) >= 2
        is_d4 = exact_container and point["immune_scope_candidate"] and readout(reading)
        if exact_container:
            self.d4_count["raw_exact_rows"] += 1
            raw_group = self.d4_groups[row["input_key"]]
            raw_group["raw_endpoint_ids"].add(point["id"])
            raw_group["study"] = row["study_id"]
            raw_group["experiment"] = row["experiment_id"]
            if not is_d4:
                self.d4_count["not_quantitative_immune_gene_or_protein"] += 1
        refs = self.refs(row.get("related_ids", [])) if is_d4 or has_seed or history else []
        missing_refs = [i for i in row.get("related_ids", []) if i not in self.references]
        single_refs = [r for r in refs if r.get("role") == "single"]
        comparisons = [r for r in refs if r.get("role") != "single"]
        attempts = defaultdict(list)
        for member in members:
            mid = member["id"]
            history_links = {}
            if history:
                history_links = {x["ref"]: x for x in history.get("member_inputs", {}).get(mid, {}).get("single_links", [])}
            options = self.refs(history_links)
            for ref in {r["id"]: r for r in single_refs + options}.values():
                reported_members = ref.get("member_ids", [])
                if reported_members != [mid]:
                    if ref["id"] not in history_links:
                        continue
                    if reported_members and reported_members != [mid]:
                        continue
                if not ref.get("reading"):
                    continue
                audited = self.single_record(ref, member, condition, comparator, history_links.get(ref["id"]))
                attempts[mid].append(audited)
        source = None
        if (has_seed and len(members) >= 2) or is_d4:
            source = self.inputs.source(row["study_id"], reading, row.get("source_evidence"))
        if has_seed and len(members) >= 2:
            cover["D3"] += 1
            yield self.combo("D3", row, condition, point, reading, members, attempts, comparisons,
                             source, origin, missing_refs, history)
        for member in members:
            key = member.get("inchikey")
            analog = self.molecules.get(key, {}).get("near_seeds", [])
            if not attempts[member["id"]]:
                continue
            if point["axis"] and (analog or member.get("seed_hint")):
                for ref in attempts[member["id"]]:
                    if ref["role"] != "single" or ref["member_ids"] != [member["id"]]:
                        continue
                    for layer in (["D1"] if analog else []) + (["D2"] if key in self.seeds or member.get("seed_hint") else []):
                        cover[layer] += 1
                        yield self.single(layer, ref, member, point, analog, comparisons, origin)
        if is_d4:
            exact_members = all(any(
                r["role"] == "single" and r["member_ids"] == [m["id"]] and
                all(r["condition"].get(k) == condition[k] for k in ("study", "experiment", "endpoint", "time"))
                and not r["condition"].get("conflicting_source_conditions")
                and all(not (r["condition"].get(k) and condition.get(k)) or r["condition"][k] == condition[k]
                        for k in ("model", "stimulus", "fixed_background", "plate"))
                and comparable_reading(reading, r["reading"], require_relative_reference=False) and
                dose_relation(m.get("dose"), r["dose"], m) in {"exact", "exact_as_reported_molar_unresolved"}
                for r in attempts[m["id"]]) for m in members)
            group = self.d4_groups[row["input_key"]]
            if exact_members:
                group["prescreen_endpoint_ids"].add(point["id"])
                if point["immune_gene_or_protein"]:
                    group["prescreen_endpoints"].add(point["canonical_endpoint"])
                else:
                    group["prescreen_unresolved_endpoint_ids"].add(point["id"])
                    self.d4_count["prescreen_rows_with_unconfirmed_endpoint"] += 1
                group["rows"] += 1
                self.d4_count["prescreen_rows"] += 1
            else:
                self.d4_count["missing_same_dose_member_link"] += 1
            cover["D4"] += 1
            bio_members = [{**m, "chemical_branch_eligible": False,
                            "synthetic_or_unconfirmed": not m.get("natural")} for m in members]
            for member in bio_members:
                self.d4_materials[member["id"]] = {k: member.get(k) for k in (
                    "name", "inchikey", "chemical_branch_eligible", "synthetic_or_unconfirmed", "identity_status")}
            combo = self.combo("D4", row, condition, point, reading, bio_members, attempts, comparisons,
                               source, origin, missing_refs, history)
            combo["prescreen_exact"] = exact_members
            if not exact_members:
                combo["scope_status"] = "same_dose_link_unproved"
            elif not point["immune_gene_or_protein"]:
                combo["scope_status"] = "endpoint_identity_unresolved"
            yield combo

    def standalone(self, ref, origin):
        if ref.get("role") != "single" or len(ref.get("member_ids", [])) != 1:
            return
        mid = ref["member_ids"][0]
        material = self.material(mid, None, ref.get("study_id"))
        key = material.get("inchikey")
        analog = self.molecules.get(key, {}).get("near_seeds", [])
        if not (analog or material.get("seed_hint")):
            return
        reading = ref["reading"]
        exp = self.experiments.get(ref.get("experiment_id"), {})
        point = endpoint_info({"name": ref["endpoint"], "analyte": ref["endpoint"],
                               "method": exp.get("method"), "matrix": exp.get("model"),
                               "normalization": reading.get("normalization")}, reading)
        if not point["axis"]:
            return
        row = {"study_id": ref["study_id"], "experiment_id": ref["experiment_id"],
               "visit": ref.get("time"), "reading": reading}
        condition = self.condition(row, point, exp)
        audited = self.single_record(ref, material, condition, None)
        context_key = (ref["study_id"], ref["experiment_id"], ref["endpoint"], ref.get("time"))
        comparisons = self.reference_context.get(context_key, [])
        for layer in (["D1"] if analog else []) + (["D2"] if material.get("seed_hint") or key in self.seeds else []):
            self.coverage[origin][layer] += 1
            yield self.single(layer, audited, material, point, analog, comparisons, origin)

    def combo(self, layer, row, condition, point, reading, members, attempts, comparisons,
              source, origin, missing_refs, history):
        return {"id": tagged(layer, row["observation_id"]), "layer": layer,
                "observed_id": row["observation_id"], "learning": row.get("learning"),
                "condition": condition, "endpoint": point, "reading": measurement(reading),
                "members": members, "structure_tuple": sorted(m["inchikey"] for m in members if m.get("inchikey")),
                "treatment_arm": row.get("treatment_arm_id"),
                "reference_arms": [r["id"] for r in comparisons], "source": source, "origin": origin,
                "source_keys": [r.get("source_id") for r in row.get("source_keys", [])],
                "binary_pair": len(members) == 2, "single_links": [r for links in attempts.values() for r in links],
                "missing_related_ids": missing_refs, "history_key": history.get("key") if history else None,
                "normalization": self.normalized_context(reading, comparisons, condition),
                "quality": self.quality(condition, members),
                "scope_status": "eligible" if len(members) == 2 or layer == "D4" else "non_binary"}

    def single(self, layer, ref, member, point, analog, comparisons, origin):
        condition = ref["condition"]
        reading = ref["reading"]
        scope = "eligible"
        if layer == "D2" and not (condition.get("stimulus") and MODEL.search(condition.get("model") or "")):
            scope = "model_or_stimulus_unresolved"
        if layer == "D1" and not member.get("natural"):
            scope = "natural_or_semisynthetic_origin_unproved"
        return {"id": tagged(layer, condition["study"], ref["original_id"] or ref["id"]),
                "layer": layer, "observed_id": ref["id"], "condition": condition,
                "endpoint": point, "reading": reading, "members": [{**member, "dose": ref["dose"]}],
                "treatment_arm": ref["arm"], "source": ref["source"], "origin": origin,
                "source_keys": [ref["original_id"]], "neighbors": analog, "scope_status": scope,
                "normalization": self.normalized_context(reading, comparisons, condition),
                "quality": self.quality(condition, [{**member, "dose": ref["dose"]}])}


def legacy_observations(audit, source, dispositions):
    label = "historical paired and pending 04"
    old = audit.inputs.read(source / "screening.json", "historical_04_observations_and_actual_roles")
    for path in ("input_manifest.json", "release_manifest.json", "attachment_index.json"):
        if (source / path).is_file():
            receipt = audit.inputs.read(source / path, "historical_04_source_provenance")
            audit.inputs.index_assets(receipt, audit.inputs.upstream / "runs/20261122T124414-c0b506/research")
    by_id = lookup_index(old["observations"])
    arms = lookup_index(old["arms"])
    s05 = lookup_index(old["studies"])["S05"]
    s05_label = f"S05 {s05['doi']}"
    for row in old["observations"]:
        if row["study_id"] != "S05":
            continue
        arm = arms[row["arm_id"]]
        audit.coverage[s05_label]["all_local_observations"] += 1
        audit.coverage[s05_label][f"{arm['role']}_observations"] += 1
        reason = ("cell_free_orac_chemical_trapping_not_inflammatory_endpoint"
                  if row["endpoint"] == "ORAC" else "requires_endpoint_scope_review")
        audit.coverage[s05_label][reason] += 1
        evidence = audit.inputs.source(s05["doi"], row)
        dispositions.write(dump({"study": s05["doi"], "historical_study": "S05", "source_id": row["id"],
            "raw_source": str((source / "screening.json").resolve()), "assay": row["experiment_id"],
            "endpoint": row["endpoint"], "role": arm["role"], "arm": row["arm_id"],
            "member_ids": arm.get("member_ids", []), "dose": arm.get("dose"), "time": row["time"],
            "reading": measurement(row), "source": evidence, "disposition": "excluded",
            "reason": reason}) + "\n")
    for filename in ("paired_groups.json", "pending_candidates.json"):
        groups = audit.inputs.read(source / filename, "historical_04_" + filename.removesuffix(".json"))
        for group in groups:
            audit.coverage[label][filename + "_all_groups"] += 1
            mids = group["member_ids"]
            study, experiment, *_ = group["key"]
            doses = group["condition"].get("member_doses", {})
            members = [audit.material(mid, doses.get(mid), study) for mid in mids]
            if len(members) < 2 or not any(m.get("seed_hint") for m in members):
                continue
            original = group.get("combination_observation_id")
            reading = by_id.get(original, {})
            source_key = original or group["id"]
            condition = {"study": study, "experiment": experiment, "model": group.get("model"),
                         "endpoint": group["endpoint"], "time": group["time"],
                         "input_key": tagged("legacy-input", study, experiment, group["condition"], group["time"])}
            if condition["model"] and (match := STIMULUS.search(condition["model"])):
                condition["stimulus"] = match.group().upper()
            point = endpoint_info({"name": group["endpoint"], "matrix": group.get("model"),
                                   "method": "ELISA" if "ELISA" in (group.get("model") or "") else None}, reading)
            source_evidence = audit.inputs.source(study, reading)
            audit.coverage[label]["D3"] += 1
            if not reading:
                audit.coverage[label]["D3_missing_original_combination_value"] += 1
            single_links = []
            for link in group.get("singles", []):
                for obs_id in link.get("observation_ids", []):
                    if not (ref := by_id.get(obs_id)):
                        continue
                    arm = arms.get(ref.get("arm_id"), {})
                    for mid in arm.get("member_ids", []):
                        if mid != link["member_id"]:
                            continue
                        values = {d["member_id"]: [d["amount"].get("value"), d["amount"].get("unit")]
                                  for d in arm.get("dose", {}).get("component_doses", [])
                                  if isinstance(d.get("amount"), dict)}
                        material = next(m for m in members if m["id"] == mid)
                        single_links.append(audit.single_record(
                            {**ref, "study_id": study, "source_id": obs_id, "role": arm.get("role"),
                             "arm": arm.get("id"), "member_ids": arm["member_ids"], "reading": ref,
                             "regimen": {"member_doses": values}},
                            material, condition, reading_reference(reading)))
            yield {"id": tagged("D3", study, source_key), "layer": "D3", "observed_id": original,
                   "condition": condition, "endpoint": point, "members": members, "reading": measurement(reading),
                   "binary_pair": len(members) == 2, "single_links": single_links, "origin": label,
                   "structure_tuple": sorted(m["inchikey"] for m in members if m.get("inchikey")),
                   "source_keys": [source_key], "source": {**source_evidence, "historical_group": group["id"],
                     "legacy_lookup": str((source / filename).resolve()), "prior_reasons": group["reasons"]},
                   "treatment_arm": group.get("combination_arm_id"), "reference_arms": group.get("control_observation_ids", []),
                   "scope_status": ("missing_combination_value" if not reading else
                                    "eligible" if len(members) == 2 else "non_binary"),
                   "quality": audit.quality(condition, members),
                   "normalization": audit.normalized_context(reading, [], condition)}


def published_row(row, maps):
    point = maps["endpoints"][row["endpoint_id"]]
    treatment = maps["inputs"][row["input_key"]]
    return {**row, "observation_id": row["id"], "original_endpoint": point,
            "formula_member_ids": maps["formulas"][row["formula_id"]]["member_ids"],
            "treatment_condition": treatment, "source_keys": [*row.get("aliases", []),
                {"source_id": row.get("source_id")}], "visit": treatment.get("time")}


def history_row(row):
    return {**row, "study_id": row["canonical_study_id"], "experiment_id": row["canonical_experiment_id"],
            "formula_member_ids": row["member_ids"], "original_endpoint": row["endpoint"],
            "related_ids": row.get("related_ids_08", []), "visit": row["time"],
            "treatment_condition": {"id": row["input_key"], "regimen": row.get("regimen"),
                                    "model": row.get("model"), "time": row["time"],
                                    "fixed_background": row.get("fixed_background")},
            "source_evidence": row.get("08_locator"), "source_keys": [
                {"source_id": row["key"]["combination_observation_id"]}],
            "learning": "same_dose" if row.get("same_dose_single_complete") else "unresolved"}


def assay_candidates(audit, primary):
    csv_path = primary / "aid651757.csv"
    description = primary / "aid651757-description.json"
    prior_lock = primary / "endpoint_lock.json"
    control_evidence = None
    if prior_lock.is_file() and (method := primary / "PMC3701992.xml").is_file():
        frozen_controls = audit.inputs.read(prior_lock, "prior_AID_651757_control_reconciliation")
        pmc = audit.inputs.record(method, "original_NCGC_two_anchor_normalization")
        if (frozen_controls.get("input_sha256", {}).get(
                "runs/20261123T234235-3e7734/dataset/raw/PMC3701992.xml") == pmc["sha256"]
                and frozen_controls["condition"]["accession"] == "PubChem AID 651757"):
            control_evidence = {"method": pmc, "conditions": frozen_controls["condition"]["control"]}
    if not csv_path.exists() or not description.exists():
        audit.coverage["AID 651757"]["raw_assay_unavailable"] += 1
        return
    frozen = audit.inputs.record(csv_path, "raw_assay_active_inactive_fixed_concentration")
    protocol = audit.inputs.record(description, "primary_assay_protocol")
    if frozen["sha256"] != "d2c3c30f2cd78b5fa5b9eb1cea4ef9df07c3d342d52823aa5e1d96b585143e61":
        raise ValueError("AID 651757 deposit differs from the fingerprint accession")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows)
        metadata = [next(rows) for _ in range(5)]
        for line, cells in enumerate(rows, start=7):
            audit.coverage["AID 651757"]["source_submissions"] += 1
            cid, sid = cells[2], cells[1]
            if not cid or not sid:
                audit.coverage["AID 651757"]["missing_assay_structure_accession"] += 1
                continue
            s = structure(cells[3])
            parent = audit.molecules.get(s.get("inchikey"))
            if not parent or not parent["near_seeds"]:
                audit.coverage["AID 651757"]["not_an_archived_neighbor"] += 1
                continue
            phenotype = cells[8]
            status = cells[4].casefold()
            exclusions = cells[header.index("Ratio-Excluded_Points")].split()
            material = {k: s[k] for k in ("smiles", "inchikey", "raw_smiles", "raw_inchikey",
                        "parent_mw", "raw_structure_mw", "removed_fragments")}
            material.update(id=cid, name=f"PubChem CID {cid}", natural=parent["natural"],
                identity_status="hold" if s["removed_fragments"] else "verified",
                chemical_branch_eligible=parent["natural"], evidence={"assayed_sid": sid, "raw": frozen})
            columns = [i for i, field in enumerate(header) if field.startswith("Ratio-Activity at ")]
            inactive_readout = None
            for dose_index, col in enumerate(columns):
                try:
                    value = float(cells[col])
                    dose = float(metadata[4][col])
                except (ValueError, IndexError):
                    audit.coverage["AID 651757"]["near_neighbor_missing_values"] += 1
                    continue
                if not number(value):
                    continue
                audit.coverage["AID 651757"]["D1"] += 1
                location = {"row": line, "column": col + 1, "header": header[col], "result_tag": cells[0]}
                reading = {"value": value, "unit": "percentage points of deposited HTRF ratio activity",
                           "basis": "assay_numeric", "scale": "deposited normalized point",
                           "location": location}
                point = endpoint_info({"name": "Secreted human TNF-alpha protein",
                                       "analyte": "TNF-alpha", "method": "anti-TNF HTRF 665/615",
                                       "matrix": "THP-1 culture supernatant"}, reading)
                candidate = {"id": tagged("D1", 651757, sid, cells[0], col), "layer": "D1",
                       "observed_id": f"651757:{sid}:{cells[0]}:{col}", "origin": "AID 651757",
                       "source_keys": [f"pubchem:651757:{sid}:{cells[0]}:{col}"],
                       "source": {"aid": 651757, "cid": cid, "sid": sid, "locator": location,
                                  "verified": True, "evidence": frozen},
                       "condition": {"study": "PubChem AID 651757", "experiment": "TNF757",
                                     "endpoint": point["name"], "time": "17 h",
                                     "model": "THP-1", "stimulus": None},
                       "endpoint": point, "reading": measurement(reading), "neighbors": parent["near_seeds"],
                       "activity_outcome": status, "phenotype": phenotype, "assay_design": "activation_screen",
                       "members": [{**material, "dose": [dose, "µM"]}],
                       "scope_status": "eligible" if parent["natural"] else "natural_or_semisynthetic_origin_unproved",
                       "quality": {"mode": "cellular", "structured_hts": True, "method_evidence": protocol,
                                   "artifact": phenotype.casefold() == "fluorescent"
                                   or (len(exclusions) == len(columns) and exclusions[dose_index] == "1"),
                                   "cytotoxic": phenotype.casefold() == "cytotoxic"},
                       "normalization": {"same_batch": True, "method": "signed_percent_change",
                                         "stimulus_vehicle": 0, "vehicle_verified": True,
                                         "stimulus_verified": False, "evidence": protocol}}
                yield candidate
                if (status == "inactive" and phenotype.casefold() == "inactive"
                        and not candidate["quality"]["artifact"]
                        and (inactive_readout is None or dose > inactive_readout[0])):
                    inactive_readout = dose, candidate
            if inactive_readout and inactive_readout[0] >= 30 and control_evidence:
                cmax, supporting = inactive_readout
                yield {**supporting, "id": tagged("D1", 651757, sid, cells[0], "inactive_Cmax"),
                       "observed_id": f"651757:{sid}:{cells[0]}:inactive-outcome",
                       "source_keys": [f"pubchem:651757:{sid}:{cells[0]}:inactive-outcome"],
                       "cmax_uM": cmax, "assay_inactive_support": supporting["id"],
                       "scope_status": "activation_screen_inactivity_only",
                       "normalization": {"same_batch": True, "method": "assay_inactive",
                                         "assay_controls_verified": True, "inhibition_design_verified": False,
                                         "evidence": control_evidence}}


def local_binding(audit, seeds):
    path = audit.inputs.upstream / "runs/20261123T235157-681f9e/evidence/raw/literature/glycyrrhizin_bli.xml"
    label = "network verified original binding assays"
    if not path.is_file():
        audit.coverage[label]["binding_original_unavailable"] += 1
        return
    proof = audit.inputs.record(path, "original_HMGB1_equilibrium_binding_assay")
    document = ET.parse(path).getroot()
    paragraphs = [" ".join("".join(e.itertext()).split()) for e in document.iter("p")]
    methods = next((p for p in paragraphs if "were tested ranging from 16.12 to 500" in p
                    and "PBS buffer" in p and "negative control" in p), None)
    result = next((p for p in paragraphs if "affinity constant of glycyrrhizin" in p and "185 μM" in p), None)
    if not (methods and result):
        audit.coverage[label]["binding_original_unconfirmed"] += 1
        return
    seed = next(s for s in seeds if s["id"] == "CMP-GLYCYRRHIZIN")
    molecule = audit.molecules[seed["inchikey"]]
    evidence = {"asset": proof, "method": "Methods, Binding Assays; Fig. 3C and author Results",
                "control": "biosensor without protein loaded; constant 1% DMSO",
                "test_range_uM": [16.12, 500], "replicate_description": "assayed in duplicates"}
    reading = measurement({"value": 185, "unit": "µM", "scale": "equilibrium dissociation constant, global fit",
                           "metric": "KD", "basis": "text_numeric", "location": "Fig. 3C and Results"})
    member = {"id": seed["id"], "name": seed["name"], "dose": [500, "µM"],
              "smiles": molecule["smiles"], "inchikey": molecule["inchikey"],
              "identity_status": "hold", "natural": True, "saponin_evidence": seed["id"],
              "evidence": {"reference": seed["id"], "limitation": "assay reagent salt form unreported"}}
    doi = "10.1021/acsomega.2c01352"
    point = endpoint_info({"name": "HMGB1 binding", "analyte": "HMGB1", "method": "BLI Octet Red 96",
                           "matrix": "His-tagged recombinant human protein"}, reading)
    audit.coverage[label]["D1"] += 1
    yield {"id": tagged("D1", doi, "Fig. 3C", "glycyrrhizin"), "layer": "D1", "observed_id": doi + "|Fig3C",
           "source_keys": [doi + "|Fig3C"], "origin": label, "reading": reading,
           "condition": {"study": doi, "experiment": "BLI Fig. 3C", "endpoint": point["name"],
                         "model": "cell-free BLI", "stimulus": None, "time": None},
           "endpoint": point, "source": {"doi": doi, "locator": reading["location"], "verified": True,
                                         "evidence": evidence},
           "members": [member], "neighbors": molecule["near_seeds"],
           "quality": {"mode": "cell_free", "method_evidence": evidence},
           "normalization": {"same_batch": True, "method": "assay_potency",
                             "assay_controls_verified": True, "evidence": evidence}}


def lookup_index(rows):
    return {row["id"]: row for row in rows}


def read_settings(root, upstream, output, requirements):
    inputs = Inputs(root, upstream)
    if requirements:
        inputs.record(requirements, "frozen_protocol")
    root_results = root / "results"
    snapshot = root_results / "牙龈终点机制复盘/20261123T104839-024897-B002/snapshots" / SNAPSHOT
    snapshot_rows = snapshot / "training_observations.jsonl"
    archive = root_results / "单药化学指纹归档/fingerprints.jsonl"
    network = upstream / "results/牙龈病网络药理学"
    registry = network / "compound_registry.tsv"
    frozen_checks = {
        snapshot_rows: "6d10ebdf29793e399bde84b6dd95050002e5e4603ea6cd75050c50dc0f0c736c",
        snapshot / "source_references.json": "5041bca363fb33af62fa553965d4525e6410ac5967624bf85097cad5b408acad",
        archive: "885e981d0697efb1f38343ea509d9fb478f860a7bce0521b8d01d62df7911136",
        registry: "ecfc1164c2b47603f5a770725d3224c4dbad396297b4847a0ce956bc579f6553",
        network / "release_manifest.json": "125adafd74cca135e0a855748bb177074c81d70e184d5681e273005de779091b"}
    for path, expected in frozen_checks.items():
        if inputs.record(path, "frozen_inventory")["sha256"] != expected:
            raise ValueError(f"Frozen input hash mismatch: {path}")
    hgnc = network / "gene_mapping.tsv"
    hgnc_record = inputs.record(hgnc, "D4_HGNC_endpoint_registry")
    net_manifest = inputs.read(network / "release_manifest.json", "published_gene_identity_checksums")
    if not any(row.get("target_path", "").endswith("/gene_mapping.tsv")
               and row.get("target_sha256") == hgnc_record["sha256"] for row in net_manifest["files"]):
        raise ValueError("The local HGNC mapping differs from the publication manifest")
    gtf = upstream / "runs" / BATCH / "B006/raw/ens84.gtf.gz"
    if inputs.record(gtf, "D4_Ensembl_GRCh38_release_84")["sha256"] != (
            "a85352c027a058c13ac9988770e501037d8aad4a08baade45eecd56611bb99cf"):
        raise ValueError("The Ensembl identity registry differs from the frozen source digest")
    inputs.endpoint_registry = EndpointRegistry(table(hgnc), gtf)
    for name in ("input_manifest.json", "release_manifest.json", "consumed_batches.json"):
        inputs.record(snapshot / name, "frozen_snapshot_provenance")
    references = inputs.read(snapshot / "source_references.json", "snapshot_related_lookup")
    baseline = root / references["baseline_lookup"]["path"]
    baseline_id = inputs.record(baseline, "frozen_baseline_references")
    if baseline_id["sha256"] != references["baseline_lookup"]["sha256"]:
        raise ValueError("Frozen baseline lookup differs from the snapshot declaration")
    base = inputs.read(baseline, "full_batch_baseline_lookup")
    maps = {k: lookup_index(base[k]) for k in ("experiments", "materials", "endpoints", "inputs", "formulas")}
    materials = {**maps["materials"], **references["source_lookup"]["materials"]}
    experiments = {**maps["experiments"], **references["source_lookup"]["experiments"]}
    data_dir = root_results / "牙龈终点及相关通路训练样本"
    hist_path = data_dir / "09_池外训练与778条复核"
    hist = inputs.read(hist_path / "history_778.json", "historical_combination_keys_and_member_links")
    hist_members = inputs.read(hist_path / "members.json", "historical_actual_reagent_registry")
    inputs.record(hist_path / "single_evidence.json", "historical_single_links")
    hist_singles = list(jsonl_or_historical_array(hist_path / "single_evidence.json"))
    for name in ("baseline_mapping.json", "release_manifest.json", "input_manifest.json"):
        doc = inputs.read(hist_path / name, "historical_reconciliation_provenance")
        inputs.index_assets(doc, upstream / "runs/20261123T002922-e4daaf/pool_transfer")
    inputs.index_assets(hist_members, upstream / "runs/20261123T002922-e4daaf/pool_transfer")
    originals = upstream / "runs/20261122T124414-c0b506"
    s04 = originals / "research/originals/s04-native.docx"
    receipts = inputs.read(originals / "release/attachment_index.json", "historical_original_file_receipts")
    inputs.index_assets(receipts, originals / "research")
    url = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4973837.1/MNFR-59-1143-s001.docx"
    inputs.urls[url].insert(0, s04)
    inputs.record(s04, "original_S04_tables")
    namespaces = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(s04) as document:
        xml = ET.fromstring(document.read("word/document.xml"))
    method = upstream / "runs/20261123T235157-681f9e/inputs/raw/PMC4973837.xml"
    if method.is_file():
        inputs.s04_method = {**inputs.record(method, "S04_original_model_and_cell_viability"),
                             "locator": "Materials and methods, Cell viability; Results, Cell viability"}
    for ti, table_node in enumerate(xml.findall(".//w:tbl", namespaces), 1):
        for ri, row in enumerate(table_node.findall("w:tr", namespaces), 1):
            for ci, cell in enumerate(row.findall("w:tc", namespaces), 1):
                inputs.s04[ti, ri, ci] = " ".join(n.text for n in cell.findall(".//w:t", namespaces) if n.text)
    sources = network / "source_index.tsv"
    inputs.record(sources, "network_chemical_source_index")
    network_sources = table(sources)
    for source in network_sources:
        if source.get("path") and source.get("sha256"):
            source.update(inputs.resolve({"path": source["path"], "sha256": source["sha256"]}))
    raw_source_aliases = upstream / "runs/20261123T235157-681f9e/inputs/compound_source_aliases.tsv"
    if raw_source_aliases.is_file():
        inputs.record(raw_source_aliases, "source_specific_compound_aliases")
        aliases_by_id = defaultdict(list)
        for alias in table(raw_source_aliases):
            aliases_by_id[alias.get("compound_id")].append(alias)
        for source in network_sources:
            source["structure_aliases"] = [a for rows in aliases_by_id.values() for a in rows
                                           if a.get("source_id") == source["source_id"]]
    oral = root_results / "牙龈病口腔敷贴组方优化/evidence.tsv"
    oral_record = inputs.record(oral, "oral_product_and_plant_prototype_evidence")
    oral_rows = table(oral)
    oral_entry = next(row for row in oral_rows if row["evidence_id"] == "E12")
    formula = root / "docs/01_组方预测训练数据构建/技术文档/03_牙龈研究九味选方与配伍.md"
    inputs.record(formula, "current_nine_materials")
    # Simple reference structures from the frozen seed identities, with material attribution held.
    extra = {}
    for name, smiles in {
        "Scoparone": "COc1cc2ccc(=O)oc2cc1OC",
        "Liquiritigenin": "O=C1C[C@@H](c2ccc(O)cc2)Oc2cc(O)ccc21",
        "Paeonol": "COc1ccc(C(C)=O)c(O)c1",
    }.items():
        extra[name] = {"structure": structure(smiles),
                       "evidence": {"basis": "seed_reference_structure; no original reagent or herb evidence",
                                    "protocol": str(requirements) if requirements else None}}
    registry_rows = table(registry)
    net_release = inputs.read(network / "release_manifest.json", "published_registry_file_checksums")
    if not any(row.get("target_path", "").endswith("/compound_registry.tsv")
               and row.get("target_sha256") == frozen_checks[registry] for row in net_release["files"]):
        raise ValueError("The checked registry is not the compound table declared by the publication manifest")
    seeds, molecules, material_evidence = catalogs(registry_rows, network_sources, jsonl(archive), hist_members,
        {"observation": oral_entry, "release_evidence": oral_record}, extra, formula.read_text())
    six_release = root_results / "牙龈药效训练数据快照/六批复核版"
    published_singles = six_release / "single_observations.jsonl.gz"
    phashes = six_release / "SHA256SUMS"
    inputs.record(phashes, "six_batch_single_source_provenance")
    expected = dict((name, value) for value, name in (line.split(maxsplit=1)
                    for line in phashes.read_text().splitlines()))
    single_hash = inputs.record(published_singles, "six_batch_standalone_single_observations")["sha256"]
    if expected.get(published_singles.name) != single_hash:
        raise ValueError("Published baseline singles hash mismatch")
    all_refs = {**lookup_index(base["related"]), **references["related"]}
    reconcile = Reconcile(inputs, materials, material_evidence, seeds, molecules, hist,
                          lookup_index(hist_singles), all_refs, experiments)
    return reconcile, snapshot_rows, base, maps, data_dir, hist, seeds, molecules, published_singles


def jsonl_or_historical_array(path):
    for ref in json.loads(path.read_text(encoding="utf-8")):
        if ref.get("role") == "single":
            yield ref
        else:
            doses = {item["member_id"]: [item["amount"].get("value"), item["amount"].get("unit")]
                     for item in (ref.get("dose") or {}).get("component_doses", [])
                     if isinstance(item.get("amount"), dict)}
            point = {k: ref.get(k) for k in ("value", "unit", "scale", "n", "variability",
                                             "variability_type", "source_evidence", "scale_evidence")}
            point.update(basis=ref.get("measurement_basis"), location=(
                (ref.get("scale_evidence") or {}).get("location")
                or next((s.get("location") for s in (ref.get("source_evidence") or []) if s.get("location")), None)))
            yield {**ref, "role": "single", "reading": point, "member_ids": ref.get("material_ids", []),
                   "arm": ref.get("arm_id"), "source_id": ref.get("observation_id"),
                   "regimen": {"member_doses": doses}}


def main_build(root, upstream, output, requirements, additional=(), primary=None):
    from contextlib import ExitStack

    output.mkdir(parents=True, exist_ok=True)
    primary = primary or output / "primary"
    audit, training, baseline, maps, data_dir, hist, seeds, molecules, published_singles = read_settings(
        root, upstream, output, requirements)
    stats, statuses = defaultdict(Counter), defaultdict(Counter)
    seen = set()
    seen_exact_measurements = set()
    d4_losses = Counter()
    files = {"seeds": output / "seeds.tsv", "molecules": output / "molecules.tsv",
             "candidate": output / "candidates.jsonl", "qc": output / "qc_ledger.jsonl",
             "coverage": output / "source_coverage.tsv",
             "dispositions": output / "source_dispositions.jsonl", "d4_summary": output / "d4_summary.json",
             "d4_conditions": output / "d4_conditions.jsonl"}
    for layer in LAYERS:
        files[layer] = output / f"qualified_{layer.lower()}.jsonl"
    manifests = {}
    d4_qualified = []
    batches = []
    for n in range(1, 7):
        label = f"{BATCH}-B{n:03d}"
        folder = data_dir / label
        for file in ("input_manifest.json", "release_manifest.json", "source_index.json",
                     "source_crosswalk.json", "candidates.json"):
            doc = audit.inputs.read(folder / file, "batch_" + file.removesuffix(".json"))
            audit.inputs.index_assets(doc, upstream / "runs" / BATCH / f"B{n:03d}")
            if file == "candidates.json":
                for key, values in doc.items():
                    if "gap" in key and isinstance(values, list):
                        audit.coverage[label][key] = len(values)
                        for v in values:
                            if isinstance(v, dict) and v.get("reason"):
                                audit.coverage[label]["gap:" + str(v["reason"])] += 1
        batches.append((label, folder / "observations.json"))

    def emit(candidate, handles):
        observations = {(candidate["layer"], candidate["condition"].get("study"), key)
                        for key in candidate.get("source_keys", []) if key}
        if candidate["id"] in seen or observations & seen_exact_measurements:
            audit.coverage[candidate["origin"]]["deduplicated_candidate_links"] += 1
            return
        seen.add(candidate["id"])
        seen_exact_measurements.update(observations)
        item = evaluate(candidate)
        layer = candidate["layer"]
        stats[layer]["candidates"] += 1
        outcome = "qualified" if item["qualified"] else "withheld"
        audit.coverage[candidate["origin"]][layer + "_" + outcome] += 1
        stats[layer][outcome] += 1
        for key, status in item["checks"].items():
            statuses[layer][f"{key}:{status['status']}:{status['reason']}"] += 1
        handles["candidate"].write(dump(candidate) + "\n")
        handles["qc"].write(dump(item) + "\n")
        if item["qualified"]:
            if layer == "D4":
                d4_qualified.append((candidate, item))
            else:
                handles[layer].write(dump({**candidate, "qc": item}) + "\n")
        if layer == "D4" and candidate["origin"] == SNAPSHOT:
            if item["qualified"]:
                group = audit.d4_groups[candidate["condition"]["input_key"]]
                group["qc_endpoints"].add(candidate["endpoint"]["canonical_endpoint"])
                group["qc_rows"] += 1
            else:
                for key, status in item["checks"].items():
                    if status["status"] not in ("pass", "not_applicable"):
                        d4_losses[f"{key}:{status['reason']}"] += 1

    with ExitStack() as stack:
        handles = {name: stack.enter_context(files[name].open("w", encoding="utf-8"))
                   for name in ("candidate", "qc", *LAYERS, "d4_conditions", "dispositions")}
        for row in jsonl(training):
            for candidate in audit.reconcile(row, SNAPSHOT, d4_scan=True):
                emit(candidate, handles)
        # All six batch files are scans; incremental mirrors share canonical observation IDs.
        for label, path in batches:
            data = baseline if path == Path(audit.inputs.root / "results/牙龈终点及相关通路训练样本" /
                                         f"{BATCH}-B006/observations.json") else audit.inputs.read(path, "batch_observations")
            if data is not baseline:
                local_maps = {k: lookup_index(data[k]) for k in maps}
                audit.experiments.update(local_maps["experiments"])
                audit.materials.update(local_maps["materials"])
                audit.references.update(lookup_index(data["related"]))
            else:
                local_maps = maps
                audit.inputs.record(path, "batch_observations")
            for row in data["observations"]:
                for candidate in audit.reconcile(published_row(row, local_maps), label):
                    emit(candidate, handles)
        for row in hist:
            for candidate in audit.reconcile(history_row(row), "09 history_778"):
                emit(candidate, handles)
        single_label = "six-batch published standalone single observations"
        for ref in jsonl(published_singles):
            audit.coverage[single_label]["single_source_rows"] += 1
            for candidate in audit.standalone(ref, single_label):
                emit(candidate, handles)
        historical_singles = "09 single_evidence"
        for ref in audit.history_singles:
            audit.coverage[historical_singles]["single_source_rows"] += 1
            for candidate in audit.standalone(ref, historical_singles):
                emit(candidate, handles)
        for candidate in legacy_observations(audit, root / "results/牙龈炎症相关联用数据扩检",
                                             handles["dispositions"]):
            emit(candidate, handles)
        for candidate in assay_candidates(audit, primary):
            emit(candidate, handles)
        for candidate in local_binding(audit, seeds):
            emit(candidate, handles)
        for source in additional:
            audit.inputs.record(source, "additional_standardized_candidates")
            for candidate in jsonl(source):
                if candidate["layer"] not in LAYERS or not candidate.get("source_keys"):
                    raise ValueError(f"Invalid standardized candidate {candidate.get('id')}")
                candidate["origin"] = str(source.resolve())
                if candidate["layer"] == "D4":
                    endpoint = candidate["endpoint"]
                    candidate["endpoint"] = endpoint_info(endpoint, candidate["reading"], endpoint.get("id"),
                        endpoint.get("measurement_layers", []), endpoint.get("mechanism_categories", []),
                        audit.inputs.endpoint_registry)
                    if not candidate["endpoint"]["immune_gene_or_protein"]:
                        candidate["scope_status"] = "endpoint_identity_or_scope_unresolved"
                    for member in candidate["members"]:
                        member["chemical_branch_eligible"] = False
                emit(candidate, handles)
        additional_d4 = defaultdict(set)
        for candidate, _ in d4_qualified:
            if candidate["origin"] != SNAPSHOT:
                key = candidate["origin"], candidate["condition"]["input_key"]
                additional_d4[key].add(candidate["endpoint"]["canonical_endpoint"])
        for candidate, item in d4_qualified:
            key = candidate["condition"]["input_key"]
            endpoints = (audit.d4_groups[key]["qc_endpoints"] if candidate["origin"] == SNAPSHOT
                         else additional_d4[candidate["origin"], key])
            if len(endpoints) >= 5:
                handles["D4"].write(dump({**candidate, "qc": item}) + "\n")
                stats["D4"]["panel_qualified"] += 1
        for key, group in sorted(audit.d4_groups.items()):
            handles["d4_conditions"].write(dump({"input_key": key, **{
                k: sorted(v) if isinstance(v, set) else v for k, v in group.items()}}) + "\n")

    trial = root / "docs/02_阶段二/01_牙龈终点试跑"
    for relative in ("README.md", "数据口径.json", "机制试训/source.json", "机制试训/samples.csv",
                     "多终点对照/x02.csv", "临床核对/sbi_bridge.json", "临床核对/公开原表补充.json"):
        path = trial / relative
        c = audit.coverage[str(path.relative_to(root))]
        if path.is_file():
            audit.inputs.record(path, "renumbered_trial_input")
            c["readable_input"] += 1
            if path.suffix == ".csv":
                for row in table(path, ","):
                    c["trial_rows"] += 1
                    for key, val in row.items():
                        if ("source_id" in key or key == "observation_id") and val:
                            c["source_links"] += 1
                            if any(orig == val for _, orig in audit.history_keys):
                                c["historical_primary_observation_crosswalk"] += 1
            else:
                c["metadata_or_out_of_scope_clinical"] += 1
        else:
            c["source_file_unavailable"] += 1

    fields_seed = ["id", "name", "family", "inchikey", "aliases", "herbs", "current_herbs", "identity_roles",
                   "reason", "evidence"]
    fields_molecule = ["inchikey", "smiles", "raw_inchikey", "raw_smiles", "parent_mw", "raw_structure_mw",
                       "removed_fragments", "scaffold", "fingerprint_on_bits", "families", "natural",
                       "near_seeds", "evidence"]
    write_table(files["seeds"], seeds, fields_seed)
    write_table(files["molecules"], [molecules[k] for k in sorted(molecules)], fields_molecule)
    write_table(files["coverage"], [{"origin": origin, "measure": key, "count": count}
                                  for origin, counts in sorted(audit.coverage.items())
                                  for key, count in sorted(counts.items())], ("origin", "measure", "count"))
    groups = list(audit.d4_groups.values())

    def summarize_endpoints(endpoint_sets):
        sizes = [len(values) for values in endpoint_sets if values]
        return {"conditions": len(sizes), "ge5": sum(n >= 5 for n in sizes),
                "ge10": sum(n >= 10 for n in sizes), "endpoint_histogram": dict(Counter(sizes))}

    def distribution(stage):
        return summarize_endpoints(g[stage] for g in groups)

    d4_summary = {"training_rows": sum(audit.raw_training.values()), "learning": dict(audit.raw_training),
                  "comparison_protocol_numbers": {"training_rows": 24937, "conditions_ge10": 656},
                  "all_snapshot_original_ids": summarize_endpoints(audit.all_snapshot_endpoints.values()),
                  "comparison_explanation": "656 is reproduced from all rows before filtering by learning; "
                                            "the same-dose flag and observed immune scope give smaller stages.",
                  "row_counts": dict(audit.d4_count), "all_same_dose_original_ids": distribution("raw_endpoint_ids"),
                  "prescreen_original_ids": distribution("prescreen_endpoint_ids"),
                  "prescreen_canonical": distribution("prescreen_endpoints"),
                  "prescreen_unresolved_original_ids": distribution("prescreen_unresolved_endpoint_ids"),
                  "strict_qc_canonical": distribution("qc_endpoints"), "strict_qc_loss_reasons": d4_losses,
                  "materials": audit.d4_materials,
                  "counting": "Distinct original input_key and verified target identity. Alias and repeated readouts "
                              "for the same verified gene do not multiply the count. Readouts with unresolved "
                              "independence remain in original endpoint totals and the candidate ledger."}
    files["d4_summary"].write_text(dump(d4_summary) + "\n", encoding="utf-8")
    for part in (Path(__file__), Path(__file__).with_name("qc_gate.py"), Path(__file__).with_name("identity.py"),
                 Path(__file__).with_name("endpoint_identity.py"),
                 root / "scripts/monomer_pair_audit.py"):
        audit.inputs.record(part, "audit_code")
    manifests.update({"schema_version": 1, "qc_version": QC_VERSION, "rdkit": rdBase.rdkitVersion,
                      "endpoint_identity_policy_version": POLICY_VERSION,
                      "fingerprint": PARAMETERS, "inputs": sorted(audit.inputs.used.values(), key=lambda i: i["path"]),
                      "outputs": {k: {"path": v.name, "sha256": sha(v)} for k, v in files.items()},
                      "counts": stats, "quality_counts": statuses,
                      "definitions": {"seeds": fields_seed, "molecules": fields_molecule,
                                      "candidates": "measured reading, material and dose, condition, source and QC inputs",
                                      "qc": "QC-1 to QC-6 with decision, reason, evidence, final eligibility",
                                      "qualified": "Full candidate with QC for each eligible layer",
                                      "coverage": "Independent scan totals, mirror counts, source gaps and decisions",
                                      "dispositions": "Study observations preserved with identity, reading, source and endpoint-level scope decision before candidate creation",
                                      "D4": "qualified counts per-row QC passes, panel_qualified counts exported rows with at least five distinct QC-passed endpoints in the same original input_key"}})
    (output / "input_manifest.json").write_text(dump(manifests) + "\n", encoding="utf-8")
    return {k: dict(v) for k, v in stats.items()}


def verify(output):
    from .legacy_qc_provenance import manifest_digest, matches_code

    root = Path(__file__).resolve().parents[2]
    path = output / "input_manifest.json"
    digest = manifest_digest(path, root, sha, local=True)
    manifest = json.loads(path.read_text())
    for item in manifest["inputs"]:
        original = Path(item["path"])
        expected = item["sha256"]
        if sha(original) == expected:
            continue
        if not ("audit_code" in item["purposes"]
                and matches_code(original, expected, root, digest, sha, local=True)):
            raise ValueError(f"Input hash mismatch: {original}")
    files = {key: output / item["path"] for key, item in manifest["outputs"].items()}
    for key, path in files.items():
        if sha(path) != manifest["outputs"][key]["sha256"]:
            raise ValueError(f"Output hash mismatch: {path}")
    qualified, counts, seen = defaultdict(set), defaultdict(Counter), set()
    d4_endpoints, d4_keys = defaultdict(set), {}
    d4_pre, d4_unresolved = defaultdict(set), defaultdict(set)
    d4_stats = Counter()
    provenance = {purpose: Path(record["path"]) for record in manifest["inputs"] for purpose in record["purposes"]}
    endpoint_registry = EndpointRegistry(table(provenance["D4_HGNC_endpoint_registry"]),
                                         provenance["D4_Ensembl_GRCh38_release_84"])
    for candidate, decision in zip(jsonl(files["candidate"]), jsonl(files["qc"]), strict=True):
        if candidate["id"] in seen or evaluate(candidate) != decision:
            raise ValueError(f"QC diverged or duplicate candidate: {candidate['id']}")
        seen.add(candidate["id"])
        layer = candidate["layer"]
        counts[layer]["candidates"] += 1
        counts[layer]["qualified" if decision["qualified"] else "withheld"] += 1
        if decision["qualified"]:
            qualified[layer].add(candidate["id"])
            if layer == "D4":
                key = (candidate["origin"], candidate["condition"]["input_key"])
                d4_keys[candidate["id"]] = key
                d4_endpoints[key].add(candidate["endpoint"]["canonical_endpoint"])
        if layer == "D4":
            endpoint = candidate["endpoint"]
            fresh = endpoint_info(endpoint, candidate["reading"], endpoint["id"], endpoint["measurement_layers"],
                                  endpoint["mechanism_categories"], endpoint_registry)
            identity_fields = ("canonical_endpoint", "endpoint_identity", "immune_gene_or_protein")
            if any(fresh[k] != endpoint[k] for k in identity_fields):
                raise ValueError(f"D4 endpoint identity diverged: {candidate['id']}")
            if decision["qualified"] and not fresh["immune_gene_or_protein"]:
                raise ValueError(f"Unconfirmed D4 endpoint qualified: {candidate['id']}")
            if any(m.get("chemical_branch_eligible") for m in candidate["members"]):
                raise ValueError(f"D4 synthetic leakage: {candidate['id']}")
            if candidate["origin"] == SNAPSHOT and candidate["prescreen_exact"]:
                input_key = candidate["condition"]["input_key"]
                if endpoint["immune_gene_or_protein"]:
                    d4_pre[input_key].add(endpoint["canonical_endpoint"])
                else:
                    d4_unresolved[input_key].add(endpoint["id"])
                    d4_stats["prescreen_rows_with_unconfirmed_endpoint"] += 1
                d4_stats["prescreen_rows"] += 1
    qualified["D4"] = {i for i in qualified["D4"] if len(d4_endpoints[d4_keys[i]]) >= 5}
    if qualified["D4"]:
        counts["D4"]["panel_qualified"] = len(qualified["D4"])
    d4_summary = json.loads(files["d4_summary"].read_text())
    groups = {row["input_key"]: row for row in jsonl(files["d4_conditions"])}
    for key, group in groups.items():
        if (set(group["prescreen_endpoints"]) != d4_pre[key]
                or set(group["prescreen_unresolved_endpoint_ids"]) != d4_unresolved[key]
                or set(group["qc_endpoints"]) != d4_endpoints[SNAPSHOT, key]):
            raise ValueError(f"D4 endpoint tally diverged: {key}")
    if d4_stats["prescreen_rows"] != d4_summary["row_counts"].get("prescreen_rows", 0):
        raise ValueError("D4 measured-row prescreen total diverged")
    if counts != manifest["counts"]:
        raise ValueError("Candidate counts diverged")
    for layer in LAYERS:
        actual = [c["id"] for c in jsonl(files[layer])]
        if len(actual) != len(qualified[layer]) or set(actual) != qualified[layer]:
            raise ValueError(f"Incorrect qualified file: {layer}")
    return counts
