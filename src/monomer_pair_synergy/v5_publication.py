"""Publish the selected v5 tables and scoped fold archive with independent replay."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import shutil
import torch
from .audit import sha,jsonl
from .public_audit import save
from . import v4_training
from .v4_audit import BASELINE
from .v4_metrics import read_oof,summarize_oof,qualification
from .v4_ranking import MASTER,_network_master
from .v5_ranking import _rank_stage
from .v5_benchmark import compare
from .v5_verification import verify_stage,replay_models
from .v5_audit import V4,ca

RESULT="results/黄芩生地权重校准与D3补齐实训"
MODEL="models/monomer-pair-explicit9-v5"
AUDIT=("audit_summary_v5.tsv","layer_summary_v5.tsv","gate_decision_v5.json")
FULL=("benchmark_comparison_v5.tsv","oof_predictions.tsv","eligibility.json","ranking_scope.json",
      "huangqin_shengdi_forecast.tsv","interaction_factors_ensemble.json","protocol.json")
load=v4_training._load

def frozen(root,run):
    files=load(run/"frozen_sha256.json")
    for name,digest in files.items():
        if sha(root/name)!=digest:
            raise ValueError("frozen file changed "+name)
    for sub in ("results/核心单体药对跨表联通与瓶颈实训/release_manifest.json",
                "results/黄芩生地合入显式通路瓶颈实训/release_manifest.json",
                "models/monomer-pair-explicit9-v3/model_manifest.json","models/monomer-pair-explicit9-v4/model_manifest.json"):
        manifest=load(root/sub)
        for e in manifest.get("results",manifest.get("entries",manifest.get("checkpoints",[]))):
            target=e.get("published") or {"path":e["published_file"],"sha256":e["published_sha256"]}
            if sha(root/target["path"])!=target["sha256"]:
                raise ValueError("upstream publication mismatch "+target["path"])
    return len(files)

def source_result(run,name):
    if name in AUDIT:
        return run/"audit"/name
    if name=="benchmark_comparison_v4_1.tsv":
        return run/"v4_1_reweighted"/name
    return run/"v5_full"/name

def scientific_check(run,rows):
    ids=set()
    groups=defaultdict(lambda: defaultdict(int))
    increment={r["id"] for r in jsonl(run/"audit/increment_qc.jsonl") if r["disposition"]=="qualified"}
    for r in jsonl(run/"audit/qualified_d3.jsonl"):
        if r["id"] in increment:
            groups[r["endpoint"]["axis"]][r["condition"]["study"]]+=1
        if {m["id"] for m in r["members"]}=={"CMP-BAICALEIN","CMP-GENIPIN"}:
            ids.add(r["id"])
    unlocked={seed:len({r["observation"] for r in rows if r["seed"]==seed and r["observation"] in ids
             and r["mode"]=="bio_assisted" and r["strategy"]=="split-1" and r["models"]["M-Main"]["prediction"] is not None})
             for seed in (17,43,91)}
    if len(ids)!=16 or set(unlocked.values())!={16}:
        raise ValueError("historical NO observations missing from scored folds")
    if any(len(groups[a])<2 for a in ("NO_INOS","PGE2_COX2")):
        raise ValueError("insufficient independent axis coverage")
    return {"new_d3_axis_by_doi":groups,"historical_baicalein_genipin_scored":unlocked}

def deliver(root,run,*,publish):
    torch.set_num_threads(1)
    data,folds=verify_stage(root,run,"v5")
    n_frozen=frozen(root,run)
    stage=run/"v5_full"
    results=root/RESULT
    models=root/MODEL
    if publish:
        verify_stage(root,run,"v4.1")
        compare(root,run,False)
        compare(root,run)
        rows=read_oof(stage/"oof_predictions.tsv")
        science=scientific_check(run,rows)
        summaries=summarize_oof(rows)
        gates=qualification(summaries)
        gates["comparisons"]=[{key:r[key] for key in ("seed","model","n_all","paired")} for r in summaries
                               if r["strategy"]=="split-1" and r["mode"]=="bio_assisted" and
                               r["scope"]=="all" and r["model"] in ("M-Main","M-Hybrid")]
        save(stage/"eligibility.json",gates)
        protocol=load(stage/"protocol.json")
        scope=_rank_stage(data,root,run,stage,stage,load(stage/"training_manifest.json"),
                          protocol,gates,_network_master(root.parents[1]/MASTER))
        prior=replay_models(data,folds,stage,stage/"checkpoints")
        units=load(run/"unit_tests.json")
        if (units["exit_code"] or units["status"]!="PASS" or units["tests"]!=units["legacy"]+units["new"]
                or units["legacy"]<108 or units["new"]<1 or sha(root/units["log"])!=units["sha256"]):
            raise ValueError("missing passing test evidence")
        accept=run/"acceptance.json"
        save(accept,{"run_id":run.name,"frozen_files":n_frozen,"training_replay":prior,"scope":scope["status"],
                     "units":units,**science})
        sources=[(source_result(run,n),results/n) for n in (*AUDIT,"benchmark_comparison_v4_1.tsv",*FULL)]
        weights=[(stage/"checkpoints"/f"{f.seed}-{f.id}-M-Main.pt",
                  models/"checkpoints"/f"{f.seed}-{f.id}-M-Main.pt") for f in folds]
        entries=[]
        for src,dst in [*sources,*weights]:
            digest=sha(src)
            if dst.exists() and sha(dst)!=digest:
                raise ValueError("existing release differs "+str(dst))
            dst.parent.mkdir(exist_ok=True,parents=True)
            if not dst.exists():
                tmp=dst.with_suffix(dst.suffix+".partial")
                shutil.copyfile(src,tmp)
                tmp.replace(dst)
            entries.append({"source":str(src.relative_to(root)),"file":str(dst.relative_to(root)),"sha256":digest})
        dependencies=("calibrated_dataset.py","reconciled_dataset.py","calibrated_training.py","model.py",
                      "v4_training.py","v4_metrics.py","v4_ranking.py","v4_audit.py","qc_calibrated.py",
                      "reconciled_qc.py","calibrated_metrics.py","splits.py","reconciled_audit.py")
        package=root/"src/monomer_pair_synergy"
        metadata={"source_run":run.name,"acceptance":str(accept.relative_to(root)),
            "acceptance_sha256":sha(accept),"code":{str(p.relative_to(root)):sha(p) for p in
                [*sorted(package.glob("v5_*.py")),*(package/n for n in dependencies),package/"test_v5_pipeline.py",
                 root/"scripts/train_monomer_pair_model_v5.py",
                 root/"scripts/publish_monomer_pair_v5.py"]},
            "inputs":{str(p.relative_to(root)):sha(p) for p in (run/"audit/manifest.json",
                      run/"v4_1_reweighted/training_manifest.json",stage/"training_manifest.json",
                      root/"data/processed"/ca.AREA/run.name/"source_manifest.json")},
            "verify":f"scripts/publish_monomer_pair_v5.py verify --run runs/{run.name}",
            "retention":"Keep unique primary assets, audit, all fold checkpoints, OOF, code and logs for replay."}
        save(models/"model_manifest.json",{**metadata,"scope":"seed 17, all ready split-1 M-Main folds",
              "checkpoints":entries[len(sources):],"prediction_replay":prior,"status":scope["status"]})
        save(results/"release_manifest.json",{**metadata,"results":entries[:len(sources)],"status":scope["status"],
            "model_manifest":{"file":str((models/"model_manifest.json").relative_to(root)),
                              "sha256":sha(models/"model_manifest.json")}})
    manifest=load(results/"release_manifest.json")
    archive=load(models/"model_manifest.json")
    if manifest["source_run"]!=run.name or archive["source_run"]!=run.name:
        raise ValueError("incorrect release run")
    if sha(models/"model_manifest.json")!=manifest["model_manifest"]["sha256"]:
        raise ValueError("model manifest changed")
    expected={str((results/n).relative_to(root)) for n in (*AUDIT,"benchmark_comparison_v4_1.tsv",*FULL)}
    if {e["file"] for e in manifest["results"]}!=expected:
        raise ValueError("release file inventory mismatch")
    expected_weights={f"{f.seed}-{f.id}-M-Main.pt" for f in folds}
    if {Path(e["file"]).name for e in archive["checkpoints"]}!=expected_weights:
        raise ValueError("archived folds differ from canonical seed-17 inventory")
    scope=load(results/"ranking_scope.json")
    gates=load(results/"eligibility.json")
    if scope["strict_rank_eligible"]!=gates["by_model"]["M-Main"]["rank_eligible"]:
        raise ValueError("forecast gate contradicts OOF eligibility")
    with (results/"huangqin_shengdi_forecast.tsv").open(newline="") as handle:
        keys=[(r["treatment_id"],r["endpoint"],r["mode"]) for r in csv.DictReader(handle,delimiter="\t")]
    if len(keys)!=1332 or len(set(keys))!=scope["row_count"] or len(set(keys))!=len(keys):
        raise ValueError("forecast grid is incomplete")
    for name,digest in {**manifest["code"],**manifest["inputs"],manifest["acceptance"]:manifest["acceptance_sha256"]}.items():
        if sha(root/name)!=digest:
            raise ValueError("changed provenance "+name)
    for e in [*manifest["results"],*archive["checkpoints"]]:
        if any(sha(root/e[key])!=e["sha256"] for key in ("source","file")):
            raise ValueError("published/source mismatch "+e["file"])
    return replay_models(data,folds,stage,models/"checkpoints")

