"""Read-only v5 ensemble diagnostics on qualified observations."""
from collections import Counter, defaultdict
import csv
import json
from math import log2, isclose
from pathlib import Path
from statistics import fmean
from scipy.stats import pearsonr, spearmanr
from .audit import write_table
from .v5_1_ablation import OUT, ROOT, SOURCE, save

FROZEN = ROOT / "results/黄芩生地权重校准与D3补齐实训"
STUDIES = ("10.3389/fphar.2021.673485", "10.3390/nu13124462", "10.3892/mmr.2016.5259",
           "10.3390/biomedicines11072023", "10.1271/bbb.67.1056")
STRATA = ("matched_exact","matched_approx","missing_ref")


def table(name, rows):
    write_table(OUT/name, rows, tuple(rows[0]))


def observations(layer):
    with (SOURCE/"audit"/f"qualified_{layer}.jsonl").open() as handle:
        return {r["id"]:r for r in map(json.loads,handle)}


def reference_group(row, singles):
    refs = row["member_references"]
    if len(refs)==len(row["members"]) and row["tier"]=="A" and all(r["tier"]=="exact_dose" for r in refs.values()):
        return STRATA[0]
    for member in row["members"]:
        ref = refs.get(member["id"], {})
        if not any(link.get("comparable") for link in ref.get("links", [])) and (member["stable_key"], row["endpoint"]["canonical_endpoint"]) not in singles:
            return STRATA[2]
    return STRATA[1]


def decomposition(y, p):
    e = [b-a for a,b in zip(y,p,strict=True)]
    bias, mae = fmean(e), fmean(map(abs,e))
    centered = fmean(abs(v-bias) for v in e)
    drop = mae-centered
    varies = len(set(y))>1 and len(set(p))>1
    return dict(N=len(e), MAE=mae, Bias=bias, DeBias_MAE=centered, Bias_Drop=drop,
                Pearson_r=float(pearsonr(y,p).statistic) if varies else None,
                Spearman_rho=float(spearmanr(y,p).statistic) if varies else None,
                error_type="baseline_shift_dominated" if drop>=.15 else
                           "within_group_variance" if mae>=.45 else "well_calibrated")


def hygiene(study, rows, strata):
    issues, extreme, positive, floored = [], [], [], []
    for r in rows:
        n=r["qc_normalized"]
        value=r["reading"]["value"]
        ratio={"reported_log2fc":lambda:2**value, "percent_response":lambda:value/100,
               "unsubtracted_basal":lambda:value/n["original_values"]["stimulus_vehicle"],
               "inhibition_percent":lambda:1-value/100}[n["method"]]()
        y = log2(max(ratio,n.get("floor_ratio",2**-6)))
        if not isclose(y,n["log2fc"],abs_tol=1e-8) or n["reference_id"] != r["reading"]["comparator_arm_id"]:
            issues.append(r["id"])
        if abs(y)>=3:
            extreme.append(r["id"])
        if y>0:
            positive.append(r["id"])
        if n["floored"]:
            floored.append(r["id"])
    types = Counter(strata[r["id"]] for r in rows)
    return dict(study=study,N=len(rows),model=sorted({r["condition"]["model"] for r in rows}),
        stimulus=sorted({r["condition"]["stimulus"] for r in rows}),time=sorted({r["condition"]["time"] for r in rows}),
        controls=sorted({r["qc_normalized"]["reference_id"] for r in rows}),
        formula=sorted({r["qc_normalized"]["formula"] for r in rows}),methods=sorted({r["reading"]["basis"] for r in rows}),
        log2fc_min=min(r["qc_normalized"]["log2fc"] for r in rows),log2fc_max=max(r["qc_normalized"]["log2fc"] for r in rows),
        positive_log2fc_ids=positive,abs_log2fc_ge3_ids=extreme,floored_ids=floored,conversion_or_control_mismatch_ids=issues,
        reference_counts=types, classification=("③ 换算或对照不一致" if issues else
        "① 条件差异与组内剂量差异待区分" + ("；② 部分缺同剂量参照" if types[STRATA[0]]<len(rows) else "")),
        interpretation={
            STUDIES[0]:"冻存 PBMC 的供者平均 log2FC 来自热图；LPS 浓度在冻结条件中未提供。",
            STUDIES[1]:"按同面板刺激对照归一化，未扣除静息基线；低响应区的图读误差影响较大。",
            STUDIES[2]:"按刺激对照百分比折算；v5 已记录图 2A 的正文与图示差异，采用图示。NO 小组偏移方向为负。",
            STUDIES[3]:"按刺激对照百分比折算；NO 仅三条，研究效应估计不稳定。",
            STUDIES[4]:"负抑制率对应正 log2FC，符号方向合理；PGE2 应按子实验解释。",
        }[study])


def diagnose():
    d3 = observations("d3")
    singles = {(m["stable_key"],r["endpoint"].get("canonical_endpoint")) for r in observations("d2").values()
               for m in r["members"] if r["qc_normalized"].get("log2fc") is not None}
    strata = {rid:reference_group(row,singles) for rid,row in d3.items()}
    preds = defaultdict(dict)
    with (FROZEN/"oof_predictions.tsv").open() as handle:
        for row in csv.DictReader(handle,delimiter="\t"):
            if row["model"]!="M-Main" or row["strategy"]=="split-2":
                continue
            rid = row["observation"]
            if not isclose(float(row["truth"]),d3[rid]["qc_normalized"]["log2fc"],abs_tol=1e-9):
                raise ValueError("OOF truth differs from audited observation")
            slot=preds[row["strategy"],row["mode"],rid]
            if row["seed"] in slot:
                raise ValueError("duplicate prediction")
            slot[row["seed"]]=float(row["prediction"])
    groups, errors = defaultdict(list), defaultdict(list)
    samples = []
    for (split,mode,rid),seeds in sorted(preds.items()):
        if set(seeds)!={"17","43","91"}:
            raise ValueError("ensemble incomplete")
        r=d3[rid]
        y=r["qc_normalized"]["log2fc"]
        p=fmean(seeds.values())
        c=r["condition"]
        cell = "Human PBMC" if "human PBMC" in c["model"] else "THP-1" if c["model"].startswith("THP-1") else c["model"]
        groups[split,mode,c["study"],cell,r["p9_axis"]].append((y,p))
        errors[split,strata[rid],mode].append(p-y)
        samples.append(dict(strategy=split,mode=mode,observation=rid,raw_cell=c["model"],stimulus=c["stimulus"],reference=strata[rid],truth=y,prediction=p))
    dec=[dict(strategy=s,mode=m,study=st,cell_model=c,axis=a,**decomposition(*zip(*pairs)))
         for (s,m,st,c,a),pairs in sorted(groups.items())]
    ref=[]
    for split in ("split-1","split-3"):
        for tier in STRATA:
            bio,chem=[errors[split,tier,m] for m in ("bio_assisted","chem_only")]
            b,c=(fmean(map(abs,e)) if e else None for e in (bio,chem))
            ref.append(dict(strategy=split,stratum=tier,N=len(bio),bio_MAE=b,chem_MAE=c,
                 bio_Bias=fmean(bio) if bio else None,chem_Bias=fmean(chem) if chem else None,
                 MAE_gain=c-b if bio else None,Bias_change=fmean(bio)-fmean(chem) if bio else None))
    audits=[hygiene(st,[r for r in d3.values() if r["condition"]["study"]==st],strata) for st in STUDIES]
    table("oof_error_decomposition.tsv",dec)
    table("single_ref_stratification.tsv",ref)
    table("ensemble_observations.tsv",samples)
    table("study_hygiene_audit.tsv",audits)
    save(OUT/"v6_data_fix_recommendations.json", {"scope":"冻结记录内部换算与参照核查",
         "confirmed_conversion_or_control_discrepancies":{r["study"]:r["conversion_or_control_mismatch_ids"] for r in audits},
         "actions":["回查 PBMC 热图原始数值及 LPS 浓度，按供者和面板保留来源。",
                    "优先补近似参照组的同剂量、同面板双端单药及刺激对照。",
                    "按面板核实 NO 极低响应的读图精度、静息基线和下限，保留原始单位。",
                    "分开记录 PGE2 子实验、刺激条件及负抑制率。"]})


FILES = ("oof_error_decomposition.tsv","study_hygiene_audit.tsv","single_ref_stratification.tsv",
         "ablation_inner_cv.tsv","ablation_comparison_v5_1.tsv","v5_1_recommended_recipe.json",
         "v6_data_fix_recommendations.json","protocol.json")


def hashes(paths):
    from .audit import sha
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def check_frozen():
    from .audit import sha
    manifest=json.loads((FROZEN/"release_manifest.json").read_text())
    metadata=manifest["model_manifest"]
    if sha(ROOT/metadata["file"])!=metadata["sha256"]:
        raise ValueError("frozen model manifest differs")
    models=json.loads((ROOT/metadata["file"]).read_text())
    files=manifest["results"]+models["checkpoints"]
    for d in files:
        if sha(ROOT/d["file"])!=d["sha256"] or sha(ROOT/d["source"])!=d["sha256"]:
            raise ValueError("frozen output differs: "+d["file"])
    for path,digest in {**manifest["inputs"],**manifest["code"]}.items():
        if sha(ROOT/path)!=digest:
            raise ValueError("frozen input or code differs: "+path)
    return len(files)


def candidate_checks():
    from .v5_1_ablation import RECIPES, inner_selection
    import torch
    from .training import _weight_digest
    from dataclasses import asdict
    from statistics import fmean
    def read(name):
        with (OUT/name).open() as handle:
            return list(csv.DictReader(handle,delimiter="\t"))
    tests=(OUT/"unit_tests.log").read_text()
    import re
    passed=re.search(r"Ran (\d+) tests .*?\n\nOK\n",tests)
    if not passed or int(passed[1])<118:
        raise ValueError("unit test acceptance missing")
    expected={"split-1":215,"split-3":56}
    for name in ("bio_assisted","chem_only"):
        rows=[r for r in read(FILES[0]) if r["mode"]==name]
        if any(sum(int(r["N"]) for r in rows if r["strategy"]==s)!=n for s,n in expected.items()):
            raise ValueError("diagnostic coverage")
    strata=read(FILES[2])
    for s,n in expected.items():
        subset=[r for r in strata if r["strategy"]==s]
        if {r["stratum"] for r in subset}!=set(STRATA) or sum(int(r["N"]) for r in subset)!=n:
            raise ValueError("stratification coverage")
    if {r["study"] for r in read(FILES[1])}!=set(STUDIES):
        raise ValueError("missing study audit")
    inner=read(FILES[3])
    roster={(r["recipe"],r["seed"],r["fold"]) for r in inner}
    cache={}
    frozen_oof={}
    with (FROZEN/"oof_predictions.tsv").open() as handle:
        for line in csv.DictReader(handle,delimiter="\t"):
            if line["model"]=="M-Main" and line["mode"]=="bio_assisted":
                frozen_oof[line["seed"],line["fold"],line["observation"]]=[float(line["prediction"]),float(line["residual"])]
    for r in inner:
        fold=r["fold"]
        prefix=r["seed"]+"-"+fold
        if prefix not in cache:
            frozen=json.loads((SOURCE/"v5_full/shards"/(prefix+".json")).read_text())
            f=frozen["fold"]
            ckpt=OUT/"folds"/prefix/"C0_v5_default.pt"
            if _weight_digest(torch.load(ckpt,weights_only=True))!=frozen["models"]["M-Main"]["stages"][-1]["restored_sha256"]:
                raise ValueError("frozen C0 checkpoint differs: "+prefix)
            cache[prefix]=set(f["train"]),set(f["validation"]),set(f["test"]),set(f["scored"])
        tr,val,test,scored=cache[prefix]
        d=json.loads((OUT/"folds"/prefix/(r["recipe"]+".json")).read_text())
        if (val & test or tr & test or tr & val or set(d["inner_errors"])-val or set(d["test"])!=scored or
                d["recipe"]!=asdict(RECIPES[r["recipe"]]) or not isclose(fmean(d["inner_errors"].values()),float(r["inner_MAE"]))):
            raise ValueError("inner validation provenance: "+prefix)
        if r["recipe"]=="C0_v5_default" and any(
                max(abs(a-b) for a,b in zip(pair,frozen_oof[r["seed"],fold,rid],strict=True))>1e-7
                for rid,pair in d["test"].items()):
            raise ValueError("C0 OOF differs: "+prefix)
        r.update(seed=int(r["seed"]), inner_MAE=float(r["inner_MAE"]))
    if len(roster)!=len(inner) or len(inner)!=132*len(RECIPES):
        raise ValueError("fold roster")
    winners,deltas=inner_selection(inner)
    selected=min(winners,key=lambda n:fmean(deltas[n])) if winners else next(iter(RECIPES))
    rec=json.loads((OUT/FILES[5]).read_text())
    if rec["recipe_id"]!=selected or rec["inner_delta_MAE"]!=deltas:
        raise ValueError("selection differs from inner-only replay")
    compare=read(FILES[4])
    if {(r["recipe"],r["strategy"],r["seed"]) for r in compare}!={
            (name,s,seed) for name in RECIPES for s in expected for seed in ("17","43","91","ensemble")}:
        raise ValueError("comparison coverage")
    for row in compare:
        if int(row["n"])!=expected[row["strategy"]]:
            raise ValueError("comparison denominator")
        axes=json.loads(row["axis"])
        denominators=({"TNF":65,"PGE2_COX2":20,"IL1B":9,"NO_INOS":37,"NFKB":6}
                      if row["strategy"]=="split-1" else {"PGE2_COX2":17,"NO_INOS":35})
        if any(axes[k]["n"]!=v for k,v in denominators.items()):
            raise ValueError("axis denominator")
        if row["strategy"]=="split-1" and json.loads(row["legacy132"])["n"]!=132:
            raise ValueError("legacy denominator")
    return dict(status="PASS",tests=int(passed[1]),verified_frozen_files=check_frozen(),folds=len(cache),
                inner_scores=len(inner),comparison_rows=len(compare),recipe=selected)


def publish():
    from .v5_1_ablation import RELEASE, RECIPES
    from .v4_audit import BASELINE
    from dataclasses import asdict
    from .audit import sha
    import shutil
    import tempfile
    save(OUT/"protocol.json",dict(frozen_protocol=json.loads((SOURCE/"v5_full/protocol.json").read_text()),
         variants={k:asdict(v) for k,v in RECIPES.items()}, model="M-Main", mode="bio_assisted",
         stages="Frozen A/B/C; A/B prefixes reused within fold and study-weight setting. Stage C single and potency share weight; C3 uses D3 only.",
         study_weights="sqrt_inv: frozen v5; uniform: no weighting; inv_capped: clip(mean(N)/N,0.25,4); training rows grouped by layer and study",
         validation="Frozen resource- and pair-grouped internal validation partition. Stage C restores minimum eligible v5 validation loss. OFAT selection uses only subsequent D3 validation MAE.",
         stable="Fold means weighted equally; lower than C0 in each of six split/seed cells; equally weighted cell deltas break ties.",
         outer="Split-1 and Split-3 in frozen partitions. Split-2 membership preserved; no member-blind performance claim.",
         diagnosis="Means of seed predictions; descriptive centering uses observed group labels. Canonical PBMC/THP-1 cell names; full source labels in ensemble_observations.tsv.",
         bootstrap="10000 paired resamples of resource-connected pair/study clusters, seed 4611. Model minus comparator; finite replicates only; missing comparators excluded, ensemble comparator requires all three seeds. Complementary percentile intervals are descriptive with few clusters.",
         residual="Native M-Main interaction readout and frozen B0/B2 prediction minus scoring reference, common eligible scoring-reference rows across measured axes; strong threshold abs(true_residual)>=0.3.",
         output="One comparison row per fixed setting, split and seed/ensemble; study, axis, PBMC, legacy and bootstrap detail columns are JSON.",
         run_retention="Keep fold checkpoints, RNG prefixes, validation errors, OOF, tests, candidate and release receipts for replay."))
    evidence=hashes(sorted((OUT/"folds").glob("*/*"))+[OUT/"ablation_oof.tsv", OUT/"unit_tests.log",
                    OUT/"ensemble_observations.tsv"])
    save(OUT/"fold_evidence.json",evidence)
    acceptance=candidate_checks()
    save(OUT/"acceptance.json",acceptance)
    code=hashes([Path(__file__),Path(__file__).with_name("v5_1_ablation.py"),Path(__file__).with_name("test_v5_1_ablation.py"),ROOT/"scripts/run_v5_1_ablation.py"])
    inputs=hashes([SOURCE/"audit/manifest.json", SOURCE/"v5_full/training_manifest.json",FROZEN/"release_manifest.json",
                   FROZEN/"oof_predictions.tsv", ROOT/"runs"/BASELINE/"modeling/v3/oof_predictions.tsv"])
    manifest=dict(source_run=str(OUT.relative_to(ROOT)),code=code,inputs=inputs,acceptance=str((OUT/"acceptance.json").relative_to(ROOT)),
                  acceptance_sha256=sha(OUT/"acceptance.json"),fold_evidence_sha256=sha(OUT/"fold_evidence.json"),entry="scripts/run_v5_1_ablation.py --stage verify",
                  files=[dict(source=str((OUT/f).relative_to(ROOT)),published=str((RELEASE/f).relative_to(ROOT)),sha256=sha(OUT/f)) for f in FILES])
    save(OUT/"release_manifest.json",manifest)
    if RELEASE.exists():
        verify()
        return
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage=Path(tmp)/"release"
        stage.mkdir()
        for f in (*FILES,"release_manifest.json"):
            shutil.copyfile(OUT/f,stage/f)
        stage.rename(RELEASE)
    verify()


def verify():
    from .audit import sha
    from .v5_1_ablation import RELEASE
    m=json.loads((RELEASE/"release_manifest.json").read_text())
    if sha(RELEASE/"release_manifest.json")!=sha(OUT/"release_manifest.json") or m["acceptance_sha256"]!=sha(ROOT/m["acceptance"]):
        raise ValueError("manifest or acceptance differs")
    if sha(OUT/"fold_evidence.json")!=m["fold_evidence_sha256"]:
        raise ValueError("fold evidence receipt differs")
    evidence=json.loads((OUT/"fold_evidence.json").read_text())
    for name,digest in {**m["code"],**m["inputs"],**evidence}.items():
        if sha(ROOT/name)!=digest:
            raise ValueError("provenance mismatch "+name)
    if {Path(v["published"]).name for v in m["files"]}!=set(FILES):
        raise ValueError("release inventory")
    for v in m["files"]:
        if sha(ROOT/v["source"])!=v["sha256"] or sha(ROOT/v["published"])!=v["sha256"]:
            raise ValueError("release differs "+v["published"])
    if candidate_checks()!=json.loads((OUT/"acceptance.json").read_text()):
        raise ValueError("acceptance differs")
    print("PASS v5.1 release verification")
