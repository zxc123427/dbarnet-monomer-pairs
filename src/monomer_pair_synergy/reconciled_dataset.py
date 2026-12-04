"""Dataset adapter for the reconciled v3 monomer-pair benchmark.

Fixes Split-1 / Split-2 union-find over-closure (Bug 4):
``Observation.resources`` is scoped strictly to treatment-own physical measurement
and panel keys (plus explicit ``reference_arms`` measurement links), excluding shared
plate vehicle/stimulus ``("control_arm", ...)`` keys and shared single-agent
``BiologicalAnchor.resources`` so unrelated pairs in the same multi-pair screening
study do not collapse into a single Leave-Study-Out cluster during Leave-Pair-Out
or Leave-Monomer-Out splits. Full control/anchor provenance remains intact on
``BiologicalAnchor.resources`` and ``Reference.resources``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from . import calibrated_audit as ca
from . import calibrated_dataset as cd
from . import reconciled_audit as ra
from .dataset import LAYERS, P9, _measurement_resources, _sha


def scope_treatment_own_resources(obs: cd.CalibratedObservation) -> cd.CalibratedObservation:
    """Keep treatment-own measurement/panel keys in ``Observation.resources``."""
    anchor_res = {res for anchor in obs.biological for res in anchor.resources}
    own_meas = _measurement_resources(obs.raw)
    scoped = tuple(
        res
        for res in obs.resources
        if res[0] != "control_arm"
        and (res not in anchor_res or res in own_meas or res[0] in {"canonical_measurement", "panel"})
    )
    return replace(obs, resources=scoped)


def adapt_reconciled(layers, decision, roles, analogs, panels, *, versions=None) -> cd.CalibratedDataset:
    """Validate via ``adapt_calibrated`` and scope ``Observation.resources`` to treatment-own keys."""
    dataset = cd.adapt_calibrated(layers, decision, roles, analogs, panels, versions=versions)
    scoped_obs = {
        rid: scope_treatment_own_resources(obs)
        for rid, obs in dataset.observations.items()
    }
    # Sort observations in deterministic ID order so fold feature fit_ids match canonical order
    ordered_obs = {rid: scoped_obs[rid] for rid in sorted(scoped_obs)}
    return replace(dataset, observations=ordered_obs)


def load_reconciled_audit(root: Path, run_id: str) -> cd.CalibratedDataset:
    """Verify reconciled audit source replay before loading training dataset."""
    root = Path(root).resolve(strict=True)
    cd._require(
        isinstance(run_id, str) and Path(run_id).name == run_id and run_id not in {"", ".", ".."},
        "invalid reconciled run ID",
    )
    directory = root / "runs" / run_id / "audit"
    manifest_path = directory / ca.MANIFEST
    manifest_sha = _sha(manifest_path)
    manifest = ca.checked_manifest(directory)
    cd._require(
        manifest["run_id"] == run_id and tuple(manifest["parameters"]["p9_axes"]) == P9,
        "reconciled audit run or axis order mismatch",
    )
    ra.verify(root, directory)
    loaded = ca.load_training_input(directory)
    layers = {layer: tuple(sorted(loaded.rows(layer), key=lambda r: r["id"])) for layer in LAYERS}
    panels = tuple(ca.jsonl(directory / "d4_conditions_v2.jsonl"))
    cd._require(
        loaded.manifest == manifest == ca.checked_manifest(directory) and _sha(manifest_path) == manifest_sha,
        "reconciled manifest or outputs changed during verification",
    )
    return adapt_reconciled(
        layers,
        loaded.decision,
        loaded.roles,
        loaded.analogs,
        panels,
        versions={
            "run_id": run_id,
            "upstream_v2_run_id": manifest.get("upstream_v2_run_id"),
            "audit_schema": ca.SCHEMA,
            "audit_schema_version": ca.SCHEMA_VERSION,
            "qc_profile": ca.PROFILE,
            "qc_version": ca.QC_VERSION,
            "audit_manifest_sha256": manifest_sha,
            "audit_provenance_key": manifest["provenance_key"],
            "audit_source_manifest": manifest["source_manifest"],
            "b006_same_plate_controls": manifest["b006_same_plate_controls"],
            "audit_output_sha256": manifest["outputs"],
            "audit_verification": "source_replay_verified",
        },
    )
