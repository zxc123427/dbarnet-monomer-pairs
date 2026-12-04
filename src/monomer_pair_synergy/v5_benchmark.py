"""Comparable fold-level benchmark metrics with explicit common observation subsets."""
from collections import defaultdict
from statistics import mean
from scipy.stats import spearmanr
from .audit import write_table
from .v4_metrics import MODELS,PROTOCOL,read_oof
from .v5_audit import V4
from .v4_audit import BASELINE

def rho(x,y):
    return float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None

def summarize(subset,name):
    truth,pred,running,unified,strong,unified_sign=[],[],[],[],[],[]
    for r in subset:
        result=r["models"][name]
        p=result["prediction"]
        if p is None:
            continue
        truth.append(r["truth"])
        pred.append(p)
        t=r["true_residual"]
        if t is not None:
            u=p-r["b1_scoring_reference"]
            unified.append((t,u))
            if result["residual"] is not None:
                running.append((t,result["residual"]))
            if abs(t)>=PROTOCOL["residual_threshold"]:
                unified_sign.append((t*u)>0)
                if result["residual"] is not None:
                    strong.append(t*result["residual"]>0)
    errors=[p-y for p,y in zip(pred,truth)]
    rstrong=[pair for pair in running if abs(pair[0])>=PROTOCOL["residual_threshold"]]
    ustrong=[pair for pair in unified if abs(pair[0])>=PROTOCOL["residual_threshold"]]
    return dict(n=len(errors),available_total=len(subset),mae=mean(map(abs,errors)) if errors else None,
        bias=mean(errors) if errors else None,response_spearman=rho(truth,pred),
        residual_n_running=len(running),residual_n_unified=len(unified),
        residual_spearman_running=rho(*zip(*running)) if running else None,
        residual_spearman_unified=rho(*zip(*unified)) if unified else None,
        strong_residual_spearman_running=rho(*zip(*rstrong)) if rstrong else None,
        strong_residual_spearman_unified=rho(*zip(*ustrong)) if ustrong else None,
        strong_n_running=len(strong),strong_direction_accuracy_running=mean(strong) if strong else None,
        strong_n_unified=len(unified_sign),strong_direction_accuracy_unified=mean(unified_sign) if unified_sign else None)

def compare(root,run,full=True):
    stages={"v3":root/"runs"/BASELINE/"modeling/v3","v4":root/"runs"/V4/"modeling/v4",
            "v4.1":run/"v4_1_reweighted"}
    if full:
        stages["v5"]=run/"v5_full"
    result=[]
    for version,stage in stages.items():
        rows=read_oof(stage/"oof_predictions.tsv")
        ids={r["observation"] for r in rows if r["strategy"]=="split-1" and r["mode"]=="bio_assisted"
             and r["seed"]==17 and r["models"]["M-Main"]["prediction"] is not None}
        if version=="v3":
            old=ids
            if len(old)!=132:
                raise ValueError("historical common subset changed")
        if version=="v4":
            frozen=ids
            if len(frozen)!=144:
                raise ValueError("v4 common subset changed")
        groups=defaultdict(list)
        for r in rows:
            common=(version!="v3" and r["observation"] in frozen)
            scopes=["all","axis_"+str(r["axis"]),"endpoint_"+r["endpoint"]]
            if r["observation"] in old:
                scopes.append("legacy132")
                if r["axis"] in ("CHEMOKINE","IL6"):
                    scopes.append("PBMC_"+r["axis"])
            if common:
                scopes.append("v4_common144")
                if r["observation"] not in old:
                    scopes.extend(("Wogonin_Berberine12","Wogonin_Berberine_"+r["axis"]))
            for scope in scopes:
                groups[r["strategy"],r["seed"],r["mode"],scope].append(r)
        for key,subset in sorted(groups.items()):
            for name in MODELS:
                result.append(dict(version=version,strategy=key[0],seed=key[1],mode=key[2],
                                   scope=key[3],model=name,**summarize(subset,name)))
    path=stages["v5" if full else "v4.1"]/("benchmark_comparison_v5.tsv" if full else "benchmark_comparison_v4_1.tsv")
    write_table(path,result,tuple(result[0]))

