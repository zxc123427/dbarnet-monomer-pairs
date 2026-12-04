"""Recreate v5 candidates from primary panel transcriptions and reconcile with frozen v4."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from . import v4_audit as v4
from . import calibrated_audit as ca
from . import reconciled_audit as ra
from .audit import sha, jsonl, LAYERS, write_table
from .public_audit import save, write_lines
from .qc_calibrated import _neighbor
from .identity import structure

V4 = "20261127T230029-776a05"
STUDIES = {
    "Si": ("10.3892/mmr.2016.5259", "Si2016.pdf", "LPS 100 ng/mL", "24 h"),
    "Curcumin": ("10.3390/biomedicines11072023", "Curcumin5.jpg", "LPS 1 µg/mL", "24 h"),
    "Hammer": ("10.1016/j.phytochem.2008.06.010", "Hammer2008.xml", "LPS", "PGE2 EIA protocol"),
    "Murakami": ("10.1271/bbb.67.1056", "Murakami2003.pdf", "LPS 100 ng/mL + IFN-gamma 100 U/mL", "18 h"),
    "Feng": ("10.7506/spkx1002-6630-20240122-196", "Feng2024-verified.pdf", "LPS", "24 h"),
}
NAMES = {"DHA":"Doconexent", "Q":"Quercetin","CUR":"Curcumin","GEN":"Genistein","E":"Epigallocatechin Gallate",
         "IND":"Indomethacin","NIM":"Nimesulide","ASP":"Aspirin","CA":"Chlorogenic acid","A":"Amentoflavone",
         "L":"Lutein A","QT":"Quercetagetin"}

def candidates(root, raw, core):
    materials = {}
    for name in ("structures.json","extra_structures.json","amentoflavone.json"):
        asset = raw/name
        for item in ca.load(asset)["PropertyTable"]["Properties"]:
            if "Title" not in item:
                item["Title"] = "Amentoflavone" if item["CID"] == 5281600 else str(item["CID"])

            material = structure(item["SMILES"])
            if material["inchikey"] != item["InChIKey"]:
                continue
            materials[item["Title"].lower()] = dict(material, name=item["Title"], id=f"CID-{item['CID']}",
                natural=item["Title"] not in ("Aspirin","Nimesulide","Indomethacin"), identity_status="verified",
                evidence={"asset":str(asset.relative_to(root)),"sha256":sha(asset),"cid":item["CID"]})
    for sid, item in core.items():
        key=item["name"].lower()
        if key in {v.lower() for v in NAMES.values()}:
            materials[key]=dict(structure(item["smiles"]), name=item["name"], id=sid, natural=True,
                                family=item["family"],identity_status="verified",evidence=item.get("evidence") or sid)
    rows=[]
    shared_lutein={}
    for panel in ca.load(raw/"panel_readings.json"):
        study, ep=panel["study"], panel["ep"]
        doi, filename, stimulus, time = STUDIES[study]
        asset = raw/filename
        loc={("table" if study=="Hammer" else "figure"):panel["fig"],"asset":str(asset.relative_to(root))}
        evidence={**loc,"url":"https://doi.org/"+doi,"sha256":sha(asset)}
        method = "inhibition_percent" if study=="Murakami" else panel.get("method","percent_response")
        context=panel.get("light","")
        experiment=":".join((doi,panel["fig"],ep,context))
        if study=="Feng" and ep=="NO":
            experiment=doi+":figures3-4:NO"
        ref=experiment+":stimulus"
        condition=dict(study=doi,experiment=experiment,model="RAW264.7",stimulus=(stimulus+" "+context).strip(),time=time,endpoint=ep)
        singles={}
        for arm,value,*viability in panel["arms"]:
            members=[]
            for token in arm.split():
                code,dose=re.fullmatch(r"([A-Z]+)([0-9.]+)",token).groups()
                m=materials[NAMES[code].lower()]
                if panel.get("dose_unit")=="µg/mL":
                    m=dict(m,weighed_mw=m["parent_mw"],parent_stoichiometry=1,
                           weighed_mw_evidence={"form":"free compound standard, Methods 1.2–1.3.1","structure":m["evidence"],"asset":str(asset.relative_to(root))})
                members.append(dict(m,dose=[float(dose),panel.get("dose_unit","µM")]))
            layer="D2" if len(members)==1 else "D3"
            key=experiment+"|"+arm
            rid=layer+"-"+hashlib.sha256(key.encode()).hexdigest()[:24]
            unit=panel.get("response_unit","% inhibition" if method=="inhibition_percent" else "% of LPS control")
            reading=dict(basis="table_numeric" if study=="Hammer" else "figure_estimate",value=value,unit=unit,
                         scale=unit,metric=unit,statistic="mean",relation="=",comparator_arm_id=ref,location=loc)
            norm=dict(method=method,same_batch=True,stimulus_verified=True,reference_arm_id=ref,evidence=loc)
            if "stimulus_value" in panel:
                norm["stimulus_vehicle"]=panel["stimulus_value"]
            source=dict(verified=True,doi=doi,locator=loc,evidence=evidence,
                        estimation_rule="Read the plotted mean against the labeled linear axis; exclude error bars.")
            quality={}
            if viability:
                quality["viability"]=dict(percent=viability[0],same_system=True,
                    member_uM=[m["dose"][0]*(1000/m["parent_mw"] if panel.get("dose_unit")=="µg/mL" else 1) for m in members],
                    evidence={**evidence,"locator":panel.get("viability_locator",{"Si":"Figure 1","Hammer":"Table 3"}.get(study))})
            row=dict(id=rid,original_measurement_key=key,source_keys=[key],origin="literature",scope_status="eligible",
                     condition=condition,endpoint=dict(name=ep,canonical_endpoint=ep,axis=panel["axis"],method=panel["fig"]),
                     layer=layer,members=members,reading=reading,normalization=norm,quality=quality,source=source)
            if layer=="D2":
                m=members[0]
                singles[arm]=dict(id=rid,member=m["id"],member_ids=[m["id"]],role="single",dose=m["dose"],
                   condition=condition,reading=reading,normalization=norm,source=source,same_experiment_pairing_verified=True)
            else:
                row["single_links"]=[singles[token] for token in arm.split() if token in singles]
            if study=="Feng" and ep=="NO" and layer=="D2" and arm.startswith("L"):
                if arm in shared_lutein:
                    if value!=shared_lutein[arm]["reading"]["value"]:
                        raise ValueError("shared lutein series differs")
                    singles[arm]=shared_lutein[arm]
                    continue
                shared_lutein[arm]=singles[arm]
            rows.append(row)
    return rows

def assemble(root,run,replay_dir=None):
    base=root/"runs"/V4/"audit"
    upstream=v4.checked_manifest(base)
    raw=root/"data/raw"/ca.AREA/run.name
    proc=root/"data/processed"/ca.AREA/run.name
    canonical_proc=proc
    if replay_dir is not None:
        proc=replay_dir/"processed"
    proc.mkdir(exist_ok=True,parents=True)
    out=(replay_dir or run)/"audit"
    out.mkdir(exist_ok=True,parents=True)
    baseline,_,frozen,processed,manifest,_=v4._sources(root)
    _,_,_,core,refs=v4._registries(frozen,processed)
    raw_rows=candidates(root,raw,refs)
    cpath=proc/"literature_target_candidates.jsonl"
    write_lines(cpath,raw_rows)
    ledger,prepared,neighbors=[],{},{}
    molecules={s["inchikey"]:s for s in refs.values() if s.get("inchikey")}
    targets={k:s for k,s in core.items() if s["family"] in ("F1","F2","F6")}
    for line,row in enumerate(raw_rows,1):
        seeds=refs.copy()
        if row["layer"]=="D3":
            for m in row["members"]:
                proof=_neighbor(m,targets)
                if proof:
                    neighbors[m["id"]]=proof
                    seeds[m["id"]]=m
            if not any(m["id"] in neighbors for m in row["members"]):
                raise ValueError("outside targeted neighborhood "+row["id"])
        result=ra.prepare_reconciled(row,None,{}, {},molecules,seeds)
        record=ca.compact_record(*result,(canonical_proc/cpath.name).relative_to(root),line,None,None)
        ledger.append(record)
        prepared[record["id"]]=result[:-1]
    rel=ca.reconcile_records(ledger)
    additions={l:[] for l in LAYERS}
    for r in ledger:
        if r["disposition"]=="qualified":
            additions[r["layer"]].append(ca.qualified_row(*prepared[r["id"]],r))
    old={l:list(jsonl(base/ca.QUALIFIED[l])) for l in LAYERS}
    layers,merges,status=v4._merge(old,additions)
    for r in ledger:
        if r["id"] in status:
            r["disposition"]=status[r["id"]]["merge_disposition"]
    write_lines(out/"increment_qc.jsonl",ledger)
    write_lines(out/"dedup.jsonl",[*rel,*merges])
    save(out/"neighborhood.json",neighbors)
    records=[*jsonl(base/v4.QC),*ledger]
    write_lines(out/"qc_ledger_v5.jsonl",records)
    coverage=Path(ca.load(baseline/ca.DECISION)["gate3"]["source_completeness"]["disposition_source"])
    decision,families,roles=ca.training_decision(layers,records,run.name,[refs[k] for k in sorted(refs)],
                                                 ca.load(Path(manifest["source_manifest"]["path"])),coverage)
    roles=[r for r in roles if r["seed_id"] in core]
    decision=v4._replace_roles(decision,roles)
    decision.update(schema="monomer_pair_audit_v5",schema_version=5,role_path="roles.json",analog_path="analogs.json",
                    fingerprint_manifest="manifest.json",load_entry="monomer_pair_synergy.v5_audit.load_v5")
    decision["gate2"]["roles_path"]="roles.json"
    analogs=v4._analogs(run.name,layers["D1"],families,decision)
    save(out/"gate_decision_v5.json",decision)
    save(out/"roles.json",roles)
    save(out/"analogs.json",analogs)
    for layer,rows in layers.items():
        write_lines(out/ca.QUALIFIED[layer],rows)
    for name,rows in [("audit_summary_v5",families),("layer_summary_v5",ca.layer_summary(records))]:
        write_table(out/(name+".tsv"),rows,tuple(rows[0]))
    inputs={str(((canonical_proc/cpath.name) if p==cpath else p).relative_to(root)):sha(p) for p in [raw/"panel_readings.json",*sorted({
        root/r["source"]["evidence"]["asset"] for r in raw_rows}),raw/"extra_structures.json",raw/"structures.json",
        raw/"amentoflavone.json",cpath,base/v4.MANIFEST]}
    save(proc/"source_manifest.json",source_manifest(root,run,raw,inputs))
    save(out/"manifest.json",{"inputs":inputs,"v4_provenance":upstream["provenance_key"],
         "outputs":{p.name:sha(p) for p in sorted(out.iterdir()) if p.name!="manifest.json"}})

def source_manifest(root,run,raw,inputs):
    notes=raw/"screening_notes.json"
    documents={str(p.relative_to(root)):sha(p) for p in (
        notes,raw/"Curcumin.xml",raw/"Feng-detail.html",raw/"Feng-index.html",raw/"Qureshi2012.xml",
        raw/"Network2015.pdf",*sorted(raw.glob("Harasstani-Fig*.gif")))}
    return {"files":inputs,"run_id":run.name,"screening":ca.load(notes),"supporting_receipts":documents}

def load_v5(root,run):
    out=run/"audit"
    if not (out/"manifest.json").exists():
        assemble(root,run)
    m=ca.load(out/"manifest.json")
    for directory,items in ((root,m["inputs"]),(out,m["outputs"])):
        for name,digest in items.items():
            if sha(directory/name)!=digest:
                raise ValueError("v5 receipt mismatch "+name)
    base=root/"runs"/V4/"audit"
    v4.checked_manifest(base)
    from .calibrated_dataset import _row
    from .reconciled_dataset import scope_treatment_own_resources
    from dataclasses import replace
    data=v4.load_v4_audit(root,V4)
    decision=ca.load(out/"gate_decision_v5.json")
    roles=ca.load(out/"roles.json")
    tables=decision["denominators"]
    b1=set(tables["B1_row_ids"])
    exact=set(tables["exact_residual_row_ids"])
    observations=dict(data.observations)
    structures={}
    for layer in ("D2","D3"):
        for row in jsonl(out/ca.QUALIFIED[layer]):
            rid=row["id"]
            if rid not in observations and rid not in data.excluded:
                obs=_row(row,rid in b1,rid in exact,structures)
                observations[rid]=scope_treatment_own_resources(obs)
    return replace(data,observations=dict(sorted(observations.items())), roles=tuple(roles),decision=decision,
        training_permitted=decision["training_permitted"],stop_reason=decision["stop_reason"],
        denominators=tables,analogs=ca.load(out/"analogs.json"),
        core_keys=tuple(sorted(r["inchikey"] for r in roles if r["pair_eval_core"])),
        anchor_keys=tuple(sorted(r["inchikey"] for r in roles if r["anchor_predict_core"])),
        chemical_keys=tuple(sorted({m.key for o in observations.values() for m in o.members if m.chemical_allowed})),
        gate_counts={k:decision["gate3"][k] for k in decision["gate3"]["thresholds"]},
        versions={**data.versions,"frozen_v4":data.versions["audit_manifest_sha256"],"run_id":run.name,
                  "audit_manifest_sha256":sha(out/"manifest.json"),"audit_schema":"monomer_pair_audit_v5","audit_schema_version":5})
