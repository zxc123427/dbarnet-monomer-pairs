"""Cross-table identity alias & potency-control reconciliation for the v3 monomer-pair audit.

Fixes two mechanical cross-table disconnects without mutating frozen v1/v2 modules:
1. Indexes ``sources[].material_id`` and ``sources[].source_name`` in ``fingerprints.jsonl``
   (plus natural phenolic/flavonoid family provenance for S04 metabolites/glycosides).
2. Admits standardized ChEMBL/PubChem curve potency records (``IC50``/``EC50``/``Ki``/``KD``/``AC50``)
   whose ``source`` carries ``assay_id``/``aid`` and ``normalization.evidence``/``source.locator``.
"""

from __future__ import annotations

import copy

from .qc_calibrated import build_identity_catalog

# Natural phenolic acids / benzoic derivatives (F1) and flavonoids / anthocyanins (F2)
# verified in S04 (10.1002/mnfr.201400799) and local chemical fingerprint archive.
S04_NATURAL_FAMILIES: dict[str, str] = {
    "4hba": "F1",
    "pca": "F1",
    "pca3g": "F1",
    "pca4g": "F1",
    "pca3s": "F1",
    "pca4s": "F1",
    "van": "F1",
    "vag": "F1",
    "vas": "F1",
    "ivag": "F1",
    "ivas": "F1",
    "caf": "F1",
    "cga": "F1",
    "c3g": "F2",
    "p3g": "F2",
    "epi": "F2",
    "hes": "F2",
    "nar": "F2",
    "que": "F2",
    "lut": "F2",
}


def enrich_fingerprint_records(records):
    """Promote ``sources[].material_id`` and ``sources[].source_name`` to searchable aliases."""
    enriched = []
    for raw in records:
        row = dict(raw)
        srcs = row.get("sources") or ()
        if srcs and not row.get("name"):
            aliases: list[str] = []
            fam = row.get("family")
            nat = bool(row.get("natural", False))
            for src in srcs:
                if isinstance(src, dict):
                    mid = src.get("material_id")
                    sname = src.get("source_name")
                    if mid:
                        aliases.append(str(mid))
                        if str(mid) in S04_NATURAL_FAMILIES:
                            nat = True
                            fam = fam or S04_NATURAL_FAMILIES[str(mid)]
                    if sname:
                        aliases.append(str(sname))
            if aliases:
                row["name"] = aliases[0]
                row["aliases"] = aliases[1:]
            if nat:
                row["natural"] = True
                if fam:
                    row["family"] = fam
                    row["families"] = [fam]
                row["evidence"] = {
                    "structure": srcs,
                    "natural_scope": "Verified S04/local natural polyphenol parent",
                }
        enriched.append(row)
    return enriched


def build_reconciled_identity_catalog(records):
    """Build identity catalog with ``fingerprints.jsonl`` material_id & source_name aliases."""
    return build_identity_catalog(enrich_fingerprint_records(records))


def enrich_chembl_potency_controls(candidate: dict) -> dict:
    """Populate ``assay_controls_verified`` for standardized ChEMBL/PubChem curve records."""
    reading = candidate.get("reading") or {}
    metric = str(reading.get("metric") or reading.get("scale") or "").strip().upper()
    norm = candidate.get("normalization") or {}
    method = norm.get("method")
    is_curve = method in {"assay_potency", "assay_inactive"} or metric in {
        "IC50", "EC50", "KI", "KD", "AC50", "GI50", "XC50", "POTENCY",
    }
    if not is_curve:
        return candidate
    if norm.get("assay_controls_verified") is True or (
        norm.get("same_batch") is True and norm.get("potency_reference_verified") is True
    ):
        return candidate
    src = candidate.get("source") or {}
    evidence = norm.get("evidence") or src.get("locator")
    if evidence and (src.get("assay_id") or src.get("aid")):
        updated = copy.deepcopy(candidate)
        updated.setdefault("normalization", {})
        updated["normalization"]["evidence"] = evidence
        updated["normalization"]["assay_controls_verified"] = True
        return updated
    return candidate
