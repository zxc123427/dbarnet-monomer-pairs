"""Fold-local OFAT on the frozen v5 curriculum and partitions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import copy
import json
import multiprocessing
import numpy as np
import torch
from . import v5_training as v5
from .calibrated_training import CalibratedFoldFeatures
from .training import TrainingConfig
from .v4_training import _plan
from .v5_audit import load_v5

UPSTREAM = "20261128T060000-v5cal1"
RUN = "20261129T080000-v51abl"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / RUN
SOURCE = ROOT / "runs" / UPSTREAM
RELEASE = ROOT / "results/v5误差诊断与校准消融"


@dataclass(frozen=True)
class Recipe:
    study_weight: str = "sqrt_inv"
    stage_c_single_weight: float = .10
    ctx_lr_mult: float = 2.
    min_epochs_c: int = 15


DEFAULT = Recipe()
RECIPES = {
    "C0_v5_default": DEFAULT,
    "C1_no_study_w": replace(DEFAULT, study_weight="uniform"),
    "C2_inv_study_w": replace(DEFAULT, study_weight="inv_capped"),
    "C3_single_w_000": replace(DEFAULT, stage_c_single_weight=0.),
    "C4_single_w_005": replace(DEFAULT, stage_c_single_weight=.05),
    "C5_single_w_030": replace(DEFAULT, stage_c_single_weight=.30),
    "C6_ctx_lr_1x": replace(DEFAULT, ctx_lr_mult=1., min_epochs_c=0),
    "C7_ctx_lr_3x": replace(DEFAULT, ctx_lr_mult=3., min_epochs_c=20),
}


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def balance(rows, kind):
    if kind == "uniform":
        return None
    if kind == "sqrt_inv":
        return v5.study_weights(rows)
    if kind != "inv_capped":
        raise ValueError(kind)
    counts = Counter((r.layer, r.study) for r in rows)
    mean_count = sum(counts.values()) / len(counts)
    return {key: max(.25, min(4., mean_count / n)) for key, n in counts.items()}


def fit_stage(model, features, stage, recipe, rng):
    config = TrainingConfig()
    mode = "chem_only" if stage == "A" else "train_dropout"
    ids, val = v5._curriculum(features, "M-Main")[stage]
    if stage == "C" and recipe.stage_c_single_weight == 0:
        ids = set(features.dataset.stage_ids("C"))
    weights = v5._stage_weights("M-Main", stage, True)
    if stage == "C":
        weights.update(single=recipe.stage_c_single_weight, potency=recipe.stage_c_single_weight)
    selected = tuple(r for r in features.fold.train if r in ids)
    train, _ = v5._batch(features, "train", selected, mode, alignment=stage=="A", include_d2_bio=stage=="A")
    rows = [features.dataset.observations[r] for group in train for r in group]
    study = balance(rows, recipe.study_weight) if stage != "B" else None
    params = list(model.parameters())
    lr = config.learning_rate
    if stage in ("B", "C"):
        selected = (list(model.chem_encoder.parameters()) if stage == "B" else
                    [p for k,p in model.named_parameters() if ".background." in k or ".slope." in k])
        ids = {id(p) for p in selected}
        mult = config.stage_b_chemical_factor if stage == "B" else recipe.ctx_lr_mult
        params = [{"params": selected, "lr": mult*lr}, {"params": [p for p in params if id(p) not in ids], "lr": lr}]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=config.stage_c_weight_decay if stage=="C" else 0.)
    if stage == "C":
        valid, _ = v5._batch(features, "validation", tuple(r for r in features.fold.validation if r in val), "bio_assisted")
        if not valid:
            raise ValueError("missing grouped inner validation")
    best, best_epoch, losses = float("inf"), 0, []
    for epoch in range(1, getattr(config, "epochs_" + stage.lower())+1):
        model.train()
        shuffled = [train[i] for i in rng.permutation(len(train))]
        v5._epoch(model, features, "train", shuffled, mode, stage, weights, config, opt, study)
        if stage == "C":
            model.eval()
            with torch.no_grad():
                loss = v5._epoch(model, features, "validation", valid, "bio_assisted", stage, weights, config)["loss"]
            losses.append(loss)
            if epoch >= recipe.min_epochs_c and loss < best:
                best, best_epoch = loss, epoch
                state = copy.deepcopy(model.state_dict())
            if epoch >= recipe.min_epochs_c and epoch-best_epoch >= config.patience:
                break
    if stage == "C":
        model.load_state_dict(state)
    return {"best_epoch": best_epoch, "validation_losses": losses, "n_train": len(rows)}


def score(model, feat, ids, side, mode):
    groups, omitted = v5._batch(feat, side, ids, mode)
    if omitted:
        raise ValueError(omitted)
    result = {}
    model.eval()
    with torch.no_grad():
        for group in v5._chunks(groups, TrainingConfig().batch_size):
            output = model(**feat.batch(side, group, mode=mode).tensors(), eval_mode=mode)
            for i, panel in enumerate(group):
                for rid in panel:
                    row = feat.dataset.observations[rid]
                    y, delta, col = feat.combination_output(row)
                    result[rid] = [float(output[y][i,col]), float(output[delta][i,col])]
    return result


def init(data):
    global DATA
    DATA = data
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def run_fold(job):
    fold, recipes = job
    dest = OUT / "folds" / f"{fold.seed}-{fold.id}"
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest/(name+".json")).exists() for name in recipes):
        return
    from .dataset import _json
    record = json.loads((SOURCE/"v5_full/shards"/(dest.name+".json")).read_text())
    if _json(record["fold"]) != _json(fold.state_dict()):
        raise ValueError("frozen fold mismatch")
    fit_ids = set().union(*(DATA.stage_ids(s) for s in "ABC")).intersection(fold.train)
    feat = CalibratedFoldFeatures(DATA, fold, fit_ids=sorted(fit_ids))
    seed = record["models"]["M-Main"]["init_seed"]
    valid = sorted(set(fold.validation).intersection(DATA.stage_ids("C")))
    for name, recipe in recipes.items():
        if (dest/(name+".json")).exists():
            continue
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = v5.make_model(feat, "M-Main")
        pre = dest/(recipe.study_weight+".pt")
        if pre.exists():
            state = torch.load(pre, weights_only=True)
            model.load_state_dict(state["model"])
            torch.set_rng_state(state["torch"])
            rng.bit_generator.state = state["numpy"]
        else:
            for i,stage in enumerate("AB"):
                fit_stage(model, feat, stage, recipe, rng)
                if recipe.study_weight=="sqrt_inv":
                    expected = record["models"]["M-Main"]["stages"][i]["restored_sha256"]
                    if v5._weight_digest(model.state_dict()) != expected:
                        raise ValueError(f"frozen {stage} weight mismatch: {dest.name}")
            tmp = pre.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "torch": torch.get_rng_state(), "numpy": rng.bit_generator.state}, tmp)
            tmp.replace(pre)
        log = fit_stage(model, feat, "C", recipe, rng)
        inner = score(model, feat, valid, "validation", "bio_assisted")
        errors = {rid: abs(pred[0]-DATA.observations[rid].scale.value) for rid,pred in inner.items()}
        if name=="C0_v5_default" and v5._weight_digest(model.state_dict()) != record["models"]["M-Main"]["stages"][2]["restored_sha256"]:
            raise ValueError("C0 trained state differs from v5")
        torch.save(model.state_dict(), dest/(name+".pt"))
        save(dest/(name+".json"), dict(recipe=asdict(recipe), inner_errors=errors, log=log,
             test=score(model, feat, fold.scored, "test", "bio_assisted")))
    return dest.name


def train(workers, recipes=RECIPES):
    if not (SOURCE/"audit/manifest.json").exists():
        raise ValueError("missing frozen inputs")
    data = load_v5(ROOT, SOURCE)
    folds, _ = _plan(data)
    jobs = [(f, recipes) for f in folds if f.strategy in ("split-1","split-3")]
    jobs = [(f, variants) for f,variants in jobs if any(
        not (OUT/"folds"/f"{f.seed}-{f.id}"/(name+".json")).exists() for name in variants)]
    if not jobs:
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=init, initargs=(data,)) as pool:
        for result in pool.map(run_fold, jobs):
            if result:
                print(result, flush=True)


def inner_selection(logs):
    """Equal fold weighting within each split/seed; require improvement in all six cells."""
    from collections import defaultdict
    from statistics import fmean
    cells = defaultdict(list)
    for r in logs:
        cells[r["strategy"],r["seed"],r["recipe"]].append(r["inner_MAE"])
    names = list(RECIPES)
    deltas = {}
    for name in names:
        deltas[name] = [fmean(cells[s,seed,name])-fmean(cells[s,seed,names[0]])
                        for s in ("split-1","split-3") for seed in (17,43,91)]
    winners = []
    for factor in (names[1:3],names[3:6],names[6:8]):
        stable = [name for name in factor if max(deltas[name]) < 0]
        if stable:
            winners.append(min(stable,key=lambda name:fmean(deltas[name])))
    return winners,deltas


def paired_intervals(rows, comp, split):
    """Resource-cluster paired bootstrap on three-seed means or a fixed seed."""
    cluster = "pair_cluster" if split=="split-1" else "study_cluster"
    rows=[r for r in rows if r[comp] is not None]
    keys, labels = np.unique([r[cluster] for r in rows],return_inverse=True)
    truth = np.array([r["truth"] for r in rows])
    observed = np.array([r["true_residual"] for r in rows],dtype=float)
    y = np.array([r["prediction"] for r in rows])
    base = np.array([r[comp] for r in rows])
    valid = np.isfinite(observed)
    residual = np.array([r["residual"] for r in rows])[valid]
    other = np.array([r[comp+"_residual"] for r in rows],dtype=float)[valid]
    t = observed[valid]
    strong = abs(t)>=.3
    rng = np.random.default_rng(4611)
    outputs = {k:[] for k in ("MAE","residual_MAE","rho","direction_accuracy")}
    def rank(values, weights):
        _, idx = np.unique(values,return_inverse=True)
        order=np.argsort(idx,kind="stable")
        offsets=np.r_[0,np.flatnonzero(np.diff(idx[order]))+1]
        counts=np.add.reduceat(weights[:,order],offsets,axis=1)
        mid = (counts.cumsum(1)-counts/2)[:,idx]
        return mid-(mid*weights).sum(1)[:,None]/weights.sum(1)[:,None]
    def corr(a,b,w):
        return (w*a*b).sum(1)/np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
    for _ in range(40):
        w=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=250)[:,labels]
        outputs["MAE"].extend(np.average(np.broadcast_to(abs(y-truth)-abs(base-truth),w.shape),weights=w,axis=1))
        with np.errstate(divide="ignore",invalid="ignore"):
            w=w[:,valid]
            outputs["residual_MAE"].extend((w*(abs(residual-t)-abs(other-t))).sum(1)/w.sum(1))
            ws=w[:,strong]
            diff=(residual[strong]*t[strong]>0).astype(float)-(other[strong]*t[strong]>0)
            outputs["direction_accuracy"].extend((ws*diff).sum(1)/ws.sum(1))
            rt=rank(t,w)
            outputs["rho"].extend(corr(rt,rank(residual,w),w)-corr(rt,rank(other,w),w))
    from scipy.stats import spearmanr
    result={"clusters":len(keys),"paired_n":len(rows),"paired_residual_n":len(t),"paired_strong_n":int(strong.sum()),
            "MAE_delta":float((abs(y-truth)-abs(base-truth)).mean()),
            "residual_MAE_delta":float((abs(residual-t)-abs(other-t)).mean()),
            "rho_delta":float(spearmanr(t,residual).statistic-spearmanr(t,other).statistic),
            "direction_accuracy_delta":float((residual[strong]*t[strong]>0).mean()-(other[strong]*t[strong]>0).mean())}
    for k,values in outputs.items():
        finite=np.array(values)[np.isfinite(values)]
        result[k+"_ci95"] = np.quantile(finite,[.025,.975]).tolist() if len(finite) and len(keys)>1 else None
        result[k+"_valid_replicates"]=len(finite)
    return result


def comparison(rows, legacy, recipe, split, seed):
    from statistics import fmean
    from scipy.stats import spearmanr
    from collections import defaultdict
    scope = defaultdict(list)
    for r in rows:
        scope["all"].append(r)
        scope[r["axis"]].append(r)
        scope[r["study"]].append(r)
        if r["observation"] in legacy:
            scope["legacy132"].append(r)
        if "PBMC" in r["cell"] and r["axis"] in {"CHEMOKINE","IL6"}:
            scope["PBMC_"+r["axis"]].append(r)
    def metric(rs):
        errors=[r["prediction"]-r["truth"] for r in rs]
        return dict(n=len(rs),mae=fmean(map(abs,errors)),bias=fmean(errors))
    exact=[r for r in rows if r["true_residual"] is not None]
    strong=[r for r in exact if abs(r["true_residual"])>=.3]
    d=dict(recipe=recipe,strategy=split,seed=seed,**metric(rows),
           axis={k:metric(v) for k,v in scope.items() if k in {r["axis"] for r in rows}},
           study={k:metric(v) for k,v in scope.items() if k in {r["study"] for r in rows}},
           legacy132=metric(scope["legacy132"]) if scope["legacy132"] else None,
           PBMC_CHEMOKINE=metric(scope["PBMC_CHEMOKINE"]) if scope["PBMC_CHEMOKINE"] else None,
           PBMC_IL6=metric(scope["PBMC_IL6"]) if scope["PBMC_IL6"] else None,
           residual_n=len(exact),residual_rho=float(spearmanr([r["residual"] for r in exact],[r["true_residual"] for r in exact]).statistic),
           strong_n=len(strong),strong_direction_accuracy=fmean(r["true_residual"]*r["residual"]>0 for r in strong))
    for axis in ("PGE2_COX2","NO_INOS","TNF","IL1B","NFKB","CHEMOKINE","IL6"):
        d[axis+"_MAE"]=d["axis"].get(axis,{}).get("mae")
    d["legacy132_MAE"]=(d["legacy132"] or {}).get("mae")
    for axis in ("CHEMOKINE","IL6"):
        d["PBMC_"+axis+"_Bias"]=(d["PBMC_"+axis] or {}).get("bias")
    for b in ("B0","B2"):
        d["vs_"+b]=paired_intervals(rows,b,split)
    return d


def finish():
    import csv
    from statistics import fmean
    from collections import defaultdict
    from .v4_audit import BASELINE
    from .v5_1_diagnostics import FROZEN, table
    source = defaultdict(dict)
    with (FROZEN/"oof_predictions.tsv").open() as handle:
        for r in csv.DictReader(handle,delimiter="\t"):
            if r["mode"]=="bio_assisted" and r["model"] in ("M-Main","B0","B2"):
                source[int(r["seed"]),r["fold"],r["observation"]][r["model"]]=r
    legacy_path=ROOT/"runs"/BASELINE/"modeling/v3/oof_predictions.tsv"
    with legacy_path.open() as handle:
        legacy={r["observation"] for r in csv.DictReader(handle,delimiter="\t") if
                r["model"]=="M-Main" and r["strategy"]=="split-1" and r["prediction"] and r["mode"]=="bio_assisted"}
    if len(legacy)!=132:
        raise ValueError("legacy denominator")
    inner, groups = [], defaultdict(list)
    shards=sorted((OUT/"folds").iterdir())
    names=list(RECIPES)
    for name in names:
        for shard in shards:
            seed,fold=shard.name.split("-",1)
            seed=int(seed)
            split=fold.rsplit("-",1)[0]
            obj=json.loads((shard/(name+".json")).read_text())
            errors=obj["inner_errors"]
            inner.append(dict(recipe=name,strategy=split,seed=seed,fold=fold,n=len(errors),
                              inner_MAE=fmean(errors.values()),best_epoch=obj["log"]["best_epoch"]))
    winners,deltas=inner_selection(inner)
    selected=min(winners,key=lambda n:fmean(deltas[n])) if winners else names[0]
    # Fixed OFAT candidates have valid outer estimates. A globally assembled combo
    # would reuse other folds' held observations; the protocol makes it optional.
    recipe = RECIPES[selected]
    save(OUT/"v5_1_recommended_recipe.json",dict(recipe_id=selected,**asdict(recipe),
        stage_c_potency_weight=recipe.stage_c_single_weight,stage_c_d3_only=recipe.stage_c_single_weight==0,
        model="M-Main",seed=[17,43,91],architecture="explicit_9, rank-4",inner_cell_order=["split-1","split-3"],
        inner_seed_order=[17,43,91],inner_delta_MAE=deltas,stable_factor_winners=winners,
        selection="minimum mean fold-level MAE delta among settings improving all six split/seed cells; default if none",
        combo_status=("fewer than two independently improving factors" if len(winners)<2 else
                      "optional combination omitted to preserve fixed outer contrasts; no independent shared tuning partition"),
        data_fix_recommendations=json.loads((OUT/"v6_data_fix_recommendations.json").read_text())))
    table("ablation_inner_cv.tsv",inner)
    for name in names:
        for shard in shards:
            seed_text,fold=shard.name.split("-",1)
            seed=int(seed_text)
            split=fold.rsplit("-",1)[0]
            obj=json.loads((shard/(name+".json")).read_text())
            for rid,(pred,delta) in obj["test"].items():
                by=source[seed,fold,rid]
                r=by["M-Main"]
                if name==names[0] and (abs(pred-float(r["prediction"]))>1e-7 or abs(delta-float(r["residual"]))>1e-7):
                    raise ValueError("C0 OOF replay mismatch "+rid)
                item=dict(observation=rid,truth=float(r["truth"]),prediction=pred,residual=delta,
                     true_residual=float(r["true_residual"]) if r["true_residual"] else None,
                     study=r["study"],cell=json.loads(r["condition"])["model"],axis=r["axis"],
                     pair_cluster=r["pair_cluster"],study_cluster=r["study_cluster"])
                for b in ("B0","B2"):
                    item[b]=float(by[b]["prediction"]) if by[b]["prediction"] else None
                    item[b+"_residual"]=float(by[b]["residual"]) if by[b]["residual"] else None
                groups[name,split,seed].append(item | {"fold": fold})
    table("ablation_oof.tsv", [dict(recipe=name,strategy=split,seed=seed,**row)
          for (name,split,seed),rows in groups.items() for row in rows])
    comparison_rows=[]
    for name in names:
        for split,n in (("split-1",215),("split-3",56)):
            by_id=defaultdict(list)
            for seed in (17,43,91):
                rows=groups[name,split,seed]
                if len(rows)!=n or len({r["observation"] for r in rows})!=n:
                    raise ValueError("incomplete outer coverage")
                comparison_rows.append(comparison(rows,legacy,name,split,seed))
                for r in rows:
                    by_id[r["observation"]].append(r)
            ensemble=[]
            for entries in by_id.values():
                if len(entries)!=3:
                    raise ValueError("incomplete seed panel")
                avg=entries[0].copy()
                for k in ("prediction","residual","B0","B2","B0_residual","B2_residual"):
                    values=[r[k] for r in entries]
                    avg[k]=None if None in values else fmean(values)
                ensemble.append(avg)
            comparison_rows.append(comparison(ensemble,legacy,name,split,"ensemble"))
    table("ablation_comparison_v5_1.tsv",comparison_rows)
