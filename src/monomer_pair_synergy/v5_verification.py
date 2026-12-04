"""Read-only source, fold, OOF and archived-model replay for the v5 experiment."""
from pathlib import Path
import json
import hashlib
import torch
from . import v4_training as v4
from . import v4_audit
from .audit import sha
from .v5_audit import V4,load_v5,assemble,ca
from tempfile import TemporaryDirectory
from .v4_metrics import read_oof
from .calibrated_training import _feature_sets, load_checkpoint, _minimum_prediction
from .training import TrainingConfig, MODES

def directory(run,stage):
    return run/("v4_1_reweighted" if stage=="v4.1" else "v5_full")

def verify_stage(root,run,stage):
    output=directory(run,stage)
    receipt=v4._load(output/"training_manifest.json")
    if receipt["stage"]!=stage or receipt["files"]!=v4._files(output):
        raise ValueError("changed stage files")
    for name,digest in receipt["code"].items():
        if sha(Path(__file__).with_name(name))!=digest:
            raise ValueError("changed training code "+name)
    if stage=="v5":
        if not (run/"audit/manifest.json").is_file():
            raise ValueError("v5 audit receipt missing")
        with TemporaryDirectory(dir=run) as temp:
            replay=Path(temp)
            assemble(root,run,replay)
            for p in (replay/"audit").iterdir():
                if sha(p)!=sha(run/"audit"/p.name):
                    raise ValueError("QC replay mismatch "+p.name)
            for p in (replay/"processed").iterdir():
                if sha(p)!=sha(root/"data/processed"/ca.AREA/run.name/p.name):
                    raise ValueError("source replay mismatch "+p.name)
    data=v4_audit.load_v4_audit(root,V4) if stage=="v4.1" else load_v5(root,run)
    if data.versions!=receipt["audit"]:
        raise ValueError("audit identity mismatch")
    folds,scope=v4._plan(data)
    actual=read_oof(output/"oof_predictions.tsv")
    expected={(f.seed,f.id,mode,rid) for f in folds for mode in MODES[f.strategy] for rid in f.scored}
    if {(r["seed"],r["fold"],r["mode"],r["observation"]) for r in actual}!=expected:
        raise ValueError("OOF scope differs from independent fold plan")
    for r in actual:
        counts=scope[str(r["seed"])].setdefault("oof",{}).setdefault(r["strategy"],{}).setdefault(r["mode"],{})
        for key,value in (("rows",True),("exact_reference",r["b1_scoring_reference"] is not None),
                          ("true_residual",r["true_residual"] is not None),("b1_forward",r["models"]["B1"]["prediction"] is not None)):
            counts[key]=counts.get(key,0)+int(value)
    if json.loads(json.dumps(scope))!=v4._load(output/"split_scope.json"):
        raise ValueError("split scope mismatch")
    combined=hashlib.sha256(b"[")
    archive=[]
    for i,f in enumerate(folds):
        shard=(output/"shards"/f"{f.seed}-{f.id}.json").read_bytes()
        combined.update((b"," if i else b"")+shard)
        record=json.loads(shard)
        if record["fold"]!=json.loads(json.dumps(vars(f))):
            raise ValueError("saved fold differs from the reconstructed partition "+f.id)
        for summary in record["models"].values():
            for step in summary.get("stages",[]):
                if set(step.get("train_ids",[]))-set(f.train) or set(step.get("validation_ids",[]))-set(f.validation):
                    raise ValueError("fold-local stage leakage "+f.id)
        if f.seed==17 and f.strategy=="split-1" and record["models"]["M-Main"]["status"]=="trained":
            archive.append(f)
    combined.update(b"]\n")
    if combined.hexdigest()!=receipt["files"]["fold_training.json"]:
        raise ValueError("individual fold reports diverge from signed training report")
    return data,archive

def replay_models(data,folds,output,archive):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    errors=[]
    for fold in folds:
        record=v4._load(output/"shards"/f"{fold.seed}-{fold.id}.json")["models"]["M-Main"]
        name=Path(record["checkpoint"]).name
        path=archive/name
        if sha(path)!=sha(output/record["checkpoint"]):
            raise ValueError("archive differs from trained model "+name)
        features=_feature_sets(data,fold)["shared"]
        model=load_checkpoint(path,features,"M-Main",TrainingConfig(),synthetic=False)
        for mode,reference in record["replay"].items():
            if not reference["observation"]:
                continue
            out=_minimum_prediction(model,model,features,mode,reference["observation"])
            if out!=reference["minimum_prediction"]:
                raise ValueError("archived minimal forward mismatch "+name)
            errors.append(0.)
    if not errors:
        raise ValueError("no model replays")
    return {"models":len(folds),"minimal_forwards":len(errors),"max_abs_error":max(errors)}

