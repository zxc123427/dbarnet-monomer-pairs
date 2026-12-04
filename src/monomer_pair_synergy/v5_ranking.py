"""Apply the common v4 forecast policy to the audited v5 ensemble."""
from .v4_ranking import (
    AXES,
    Counter,
    DOSES,
    EVIDENCE,
    FACTORS,
    MAX_DOSE_FOLD,
    MAX_TIME_GAP_H,
    MODEL,
    MODES,
    P9,
    SCOPE,
    TABLE,
    _ensemble,
    _json,
    _label,
    _ordered_doses,
    _same_context,
    _summarize,
    candidates,
    combination_evidence,
    defaultdict,
    dose_grid,
    factor_summary,
    gate_label,
    islice,
    json,
    jsonl,
    product,
    select_context,
    v4_training,
    write_table
)

def _qc_conflicts(root, run, roles, condition):
    relevant = []
    for row in jsonl(run / "audit" / "qc_ledger_v5.jsonl"):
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

def _rank_stage(data, root, run, output, stage, receipts, protocol, eligibility, network):
    records = []
    for path in sorted((output / "shards").glob("*-split-1-*.json")):
        record = v4_training._load(path)
        main = record["models"][MODEL]
        records.append({"fold":record["fold"],"models":{MODEL:{k:main[k] for k in
                       ("status","checkpoint","reasons") if k in main}}})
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
        raise ValueError("target zero-D3 scope diverged from the signed direct-combination inventory")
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
    v4_training._save(stage / FACTORS, factor_summary(factors, network) | {
        "schema":"monomer_pair_interaction_factors_v5", "run_id":run.name})
    scope = {
        "schema": "monomer_pair_ranking_scope_v5", "run_id": run.name, "model": MODEL,
        "status": label, "strict_rank_eligible": eligibility["by_model"][MODEL]["rank_eligible"],
        "eligibility": {"source": "eligibility.json", "path": "by_model.M-Main.rank_eligible"},
        "condition": standard, "target_axes": AXES, "input_axis_order": P9, "modes": MODES,
        "combination_dose_count": len(grid), "row_count": len(rows),
        "fold_count": len(folds), "seed_fold_counts": dict(Counter(fold["seed"] for fold in folds)),
        "unavailable_folds": omitted, "fold_evidence": str((stage/EVIDENCE).relative_to(root)),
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
