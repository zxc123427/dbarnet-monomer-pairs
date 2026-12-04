"""Replay stage 08 from its archived receipts against the immutable v5 audit."""
import csv
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from monomer_pair_synergy import v5_audit as v5
from monomer_pair_synergy import calibrated_audit as ca, reconciled_audit as ra
from monomer_pair_synergy.audit import LAYERS, jsonl, sha, write_table
from monomer_pair_synergy.calibrated_gates import roles_for_seed
from monomer_pair_synergy.identity import structure
from monomer_pair_synergy.public_audit import save, write_lines
from monomer_pair_synergy.qc_calibrated import _neighbor
from monomer_pair_synergy.reconciled_qc import build_reconciled_identity_catalog

RUN = ROOT / 'runs/20261129T080000-v6data08'
BASE = ROOT / 'runs/20261128T060000-v5cal1/audit'
RAW = ROOT / 'data/raw' / ca.AREA / RUN.name
PROC = ROOT / 'data/processed' / ca.AREA / RUN.name
AXES = ('NO_INOS','PGE2_COX2','TNF','IL1B','IL6','NFKB')
HERBS = {'骨碎补':['naringin','naringenin','Kaempferol'],
         '金银花':['chlorogenic acid','Luteolin','trans-Caffeic acid'],
         '丹参':['salvianolic acid B','danshensu','rosmarinic acid','tanshinone IIA','Protocatechuic acid'],
         '当归':['trans-ferulic acid','Z-ligustilide'],'生地':['Catalpol','Acteoside']}
NEW = {'naringin':'F2','naringenin':'F2','salvianolic acid B':'F1','danshensu':'F1',
       'tanshinone IIA':'bio_assisted','Z-ligustilide':'bio_assisted'}

def identities():
    old = {r['name'].lower():r for r in ca.load(BASE/'roles.json')}
    materials = {}
    for name in [*sum(HERBS.values(),[]),'IOX4']:
        path = RAW/f'identity-{name}.json'
        role = old.get(name.lower(),{})
        if path.exists():
            p = ca.load(path)['PropertyTable']['Properties'][0]
            m = structure(p['SMILES'])
            assert m['inchikey']==p['InChIKey'] and not m['removed_fragments']
            if role: assert role['inchikey']==m['inchikey']
            proof = dict(cid=p['CID'],asset=str(path.relative_to(ROOT)),sha256=sha(path))
        else:
            m = structure(role['smiles'])
            assert role['inchikey']==m['inchikey']
            proof = dict(asset=str((BASE/'roles.json').relative_to(ROOT)),seed_id=role['seed_id'])
        sid = role.get('seed_id') or 'CID-'+str(proof['cid'])
        materials[name]=dict(m,name=role.get('name',name),id=sid,seed_id=sid,natural=name!='IOX4',
                             identity_status='verified',evidence=proof,family=NEW.get(name,role.get('family')))
    return materials

def candidate(layer,members,source,model,stimulus,time,axis,endpoint,reading,norm,quality=None):
    study=source.get('doi') or 'AID-'+str(source['aid'])
    experiment='|'.join([study,str(source['locator'].get('figure') or source['locator'].get('table') or source['locator'].get('row')),endpoint])
    key='|'.join([experiment,*[m['inchikey']+str(m.get('dose')) for m in members]])
    rid=layer+'-'+hashlib.sha256(key.encode()).hexdigest()[:24]
    ref=experiment+'|stimulus'
    return dict(id=rid,layer=layer,original_measurement_key=key,source_keys=[key],origin=source.get('database','literature'),
                members=members,scope_status='eligible',source=source,quality=quality or {},
                condition=dict(study=study,experiment=experiment,model=model,stimulus=stimulus,time=time,endpoint=endpoint),
                endpoint=dict(axis=axis,name=endpoint,canonical_endpoint=endpoint,method=str(source['locator'])),
                reading=dict(reading,scale=reading['metric'],location=source['locator'],comparator_arm_id=ref),
                normalization=dict(norm,reference_arm_id=ref,evidence=source['locator']))

def literature(mats):
    singles={}
    for p in ca.load(RAW/'panel_readings.json'):
        pmc,fig=p['pmc'],p['locator']
        if pmc=='PMCCho':
            asset=RAW/'Cho2015.pdf'
            doi='10.9721/KJFST.2015.47.1.119'
        else:
            asset=RAW/(pmc+'.xml')
            article=ET.parse(asset)
            doi=article.findtext('.//article-id[@pub-id-type="doi"]')
            if fig=='S7': asset=RAW/'ACT-FA-SI.docx'
            elif not fig.startswith('Table') and p.get('basis')!='text_numeric':
                num=re.match(r'\d+',fig)[0]
                if p.get('xml_id'):
                    entry=article.find('.//fig[@id="'+p['xml_id']+'"]')
                else:
                    entry=next(e for e in article.findall('.//fig') if re.search(r'\b'+num+r'\b',e.findtext('label','')))
                graphics=[g.get('{http://www.w3.org/1999/xlink}href') for g in entry.findall('.//graphic')]
                graphic=p.get('graphic',graphics[0])
                assert graphic in graphics
                asset=RAW/(pmc+'-'+graphic)
        loc={'table' if fig.startswith('Table') else 'figure':fig,'asset':str(asset.relative_to(ROOT))}
        if '-' in fig and fig[0].isdigit(): loc.update(figure=re.match(r'\d+',fig)[0], panel=fig)
        src=dict(doi=doi,verified=True,locator=loc,evidence=dict(asset=loc['asset'],sha256=sha(asset)),
                 estimation_rule='Approximate mean from bar top or marker center on labeled panel scale; exclude error bars.')
        method=p.get('method','raw_with_controls')
        for i,(dose,val) in enumerate(zip(p['doses'],p['values'],strict=True)):
            ms=[]
            for name,d in zip(p['compound'].split('+'),dose if isinstance(dose,list) else [dose],strict=True):
                m=mats[name].copy()
                if d is not None: m['dose']=[d,p.get('dose_unit','µM')]
                if p.get('dose_unit')=='µg/mL':
                    m.update(weighed_mw=m['parent_mw'],parent_stoichiometry=1,weighed_mw_evidence=m['evidence'])
                if p.get('form') and name=='danshensu': m['reported_material']=p['form']
                ms.append(m)
            quality={}
            if 'viability' in p:
                c=dose*(1000/ms[0]['parent_mw'] if p.get('dose_unit')=='µg/mL' else 1)
                quality['viability']=dict(percent=p['viability'][i],member_uM=[c],same_system=True,evidence={'study':doi,'locator':p['viability_locator']})
            basis=p.get('basis','table_numeric' if fig.startswith('Table') else 'figure_estimate')
            reading=dict(value=val,unit=p['unit'],metric='IC50' if method=='assay_potency' else p['unit'],
                         statistic='mean',relation='=',basis=basis)
            norm=dict(method=method,same_batch=True,stimulus_verified=True)
            if method=='assay_potency':norm['potency_reference_verified']=True
            else:norm['stimulus_vehicle']=0 if method=='inhibition_percent' else p['control']
            if p.get('vehicle_note'):src['vehicle_note']=p['vehicle_note']
            row=candidate('D2' if len(ms)==1 else 'D3',ms,src,p['model'],p['stimulus'],p['time'],p['axis'],p['endpoint'],reading,norm,quality)
            experiment=row['condition']['experiment']
            if len(ms)==1 and dose is not None:
                singles.setdefault(experiment,[]).append(dict(id=row['id'],member=ms[0]['id'],member_ids=[ms[0]['id']],role='single',dose=ms[0]['dose'],condition=row['condition'],reading=row['reading'],normalization=row['normalization'],source=src,same_experiment_pairing_verified=True))
            elif len(ms)>1:row['single_links']=list(singles.get(experiment,[]))
            yield row

def database_rows(mats):
    by_cid={str(m['evidence']['cid']):m for m in mats.values() if 'cid' in m['evidence']}
    for aid,axis,ep in [(504444,'OX_NRF2','Nrf2 inhibition reporter'),(504558,'NFKB','LMP1-inducible NF-kappaB reporter')]:
        path=RAW/f'aid-{aid}.csv'
        for a in csv.DictReader(path.open()):
            cid=a.get('PUBCHEM_CID')
            if cid not in by_cid or a['PUBCHEM_ACTIVITY_OUTCOME']!='Inactive':continue
            tested=[(float(match[1]),k) for k,v in a.items() if v and (match:=re.search(r'(\d+(?:\.\d+)?)\s*uM',k,re.I))]
            if not tested:continue
            cmax,header=max(tested)
            if cmax<10:continue
            sid=a['PUBCHEM_SID']
            loc=dict(asset=str(path.relative_to(ROOT)),row=sid,column=header)
            src=dict(verified=True,database='PubChem BioAssay',aid=aid,sid=sid,locator=loc,evidence=loc)
            row=candidate('D1',[by_cid[cid]],src,'reporter assay','assay-defined','assay-defined',axis,ep,
                          dict(value=cmax,unit='µM',metric='IC50',relation='>',basis='table_numeric',statistic='reported'),
                          dict(method='assay_inactive'))
            row.update(cmax_is_tested=True,cmax_uM=cmax,activity_outcome='inactive',assay_design='inhibition_screen')
            yield row
    selected={16828771:('naringenin','NO_INOS','NO','RAW264.7','LPS + IFN-γ','16 h'),
              19316810:('rosmarinic acid','PGE2_COX2','PGE2','RAW264.7','LPS','1 h pretreatment + 24 h LPS'),
              26165877:('tanshinone IIA','IL1B','IL-1β secretion','J774.A1','NLRP3 activation','not reported'),
              2549172:('naringin','TNF','TNF expression','human monocytes','LPS','14 h')}
    for path in sorted(RAW.glob('activities-*.json')):
        for a in ca.load(path)['activities']:
            if a['activity_id'] not in selected:continue
            n,ax,ep,model,stim,t=selected[a['activity_id']]
            doc=ca.load(RAW/(a['document_chembl_id']+'.json'))
            loc=dict(asset=str(path.relative_to(ROOT)),row=str(a['activity_id']),column='standard_value')
            src=dict(verified=True,database='ChEMBL',doi=doc['doi'],pmid=doc['pubmed_id'],assay_id=a['assay_chembl_id'],
                     record_id=a['activity_id'],locator=loc,evidence=loc)
            yield candidate('D2',[mats[n]],src,model,stim,t,ax,ep,dict(value=float(a['standard_value']),unit=a['standard_units'],
                metric=a['standard_type'],relation=a['standard_relation'],basis='table_numeric',statistic='reported'),dict(method='assay_potency'))

def coverage(layers,old,mats):
    rows=[]; details=[]
    frozen=list(csv.DictReader((BASE/'audit_summary_v5.tsv').open(),delimiter='\t'))
    passed={r['family'] for r in frozen if r['gate1']=='True'}
    for herb,names in HERBS.items():
        for n in names:
            m=mats[n];key=m['inchikey']; family=m['family']
            own={};near=[];counts=Counter();studies=set();corestudies=set()
            for layer in ('D1','D2'):
                for r in layers[layer]:
                    member=r['members'][0]
                    if member['verified_parent_key']!=key:
                        if layer=='D1' and family!='bio_assisted' and _neighbor(member,{m['seed_id']:m}):near.append(r['id'])
                        continue
                    k=r['measurement_key_v2'];ax=r['endpoint']['axis'];own[k]=dict(id=r['id'],axis=ax,measurement_key=k)
                    if layer!='D2':continue
                    c=r['condition'];model=c['model'] or '';stim=c['stimulus'] or ''
                    eligible=bool(re.search(r'RAW\s*264[.\s]?7|THP[- ]?1|gingival fibroblast|\bHGFs?\b|periodontal ligament|hPDL',model,re.I) and re.search(r'LPS|lipopolysaccharide',stim,re.I) and 'peritoneal' not in model)
                    concentration=member.get('dose_uM')
                    fixed=eligible and concentration is not None
                    studies.add(c['study'])
                    if fixed and ax in AXES:counts[ax]+=1;corestudies.add(c['study'])
                    details.append(dict(herb=herb,compound=n,id=r['id'],study=c['study'],model=model,stimulus=stim,time=c['time'],endpoint=r['endpoint']['name'],axis=ax,dose_uM=concentration,priority_fixed=fixed,measurement_key=k))
            role=roles_for_seed(m,family in passed,near,list(own.values()),[])
            rows.append(dict(herb=herb,compound=n,inchikey=key,family=family,gate1=family in passed,
                             anchor_predict_core=role['anchor_predict_core'],own_d1_d2_count=len(own),
                             v5_own=len({r['measurement_key_v2'] for l in ('D1','D2') for r in old[l] if r['members'][0]['verified_parent_key']==key}),
                             d2_studies=len(studies),priority_core_studies=len(corestudies),**{a:counts[a] for a in AXES},
                             own_axes='|'.join(role['own_measured_axes']),anchor_limits='|'.join(role['anchor_predict_core_unavailable'])))
    comparisons=[]
    for left in HERBS['丹参'][:4]:
        for right in HERBS['当归']:
            groups=[[r for r in details if r['compound']==n and r['priority_fixed'] and r['axis'] in AXES] for n in (left,right)]
            def shared(fields):
                a,b=({tuple(r[k] for k in fields) for r in group} for group in groups)
                return a & b
            strict=('model','stimulus','time','endpoint','axis','dose_uM')
            comparisons.append(dict(danshen=left,danggui=right,
                shared_axes='|'.join(a for a in AXES if (a,) in shared(('axis',))),
                model_axis_dose=len(shared(('model','axis','dose_uM'))),
                exact_protocol=len(shared(strict)),same_study_protocol=len(shared((*strict,'study')))))
    for name,table in [('target_monomer_coverage_matrix',rows),('d2_condition_detail',details),('pair_condition_overlap',comparisons)]:
        write_table(RUN/(name+'.tsv'),table,tuple(table[0]))

def physical_source(row):
    """Stable deposition or paper/panel identity before comparing renamed layer/arm IDs."""
    src=row['source']
    if src.get('aid') and src.get('sid'):
        return ('pubchem',str(src['aid']),str(src['sid']))
    if src.get('assay_id') and src.get('record_id'):
        return ('chembl',str(src['assay_id']),str(src['record_id']))
    loc=src.get('locator') or {}
    if not isinstance(loc,dict) or not loc.get('figure'):return None
    fig=loc.get('panel') or loc['figure']
    return ('panel',str(src.get('doi')).lower(),str(fig).lower(),
            tuple((m.get('inchikey'),str(m.get('dose'))) for m in row['members']))

def main():
    # load_v5 may assemble missing inputs; verify the existing receipt directly, read-only.
    manifest=ca.load(BASE/'manifest.json')
    for folder,items in [(ROOT,manifest['inputs']),(BASE,manifest['outputs'])]:
        for name,digest in items.items():
            if sha(folder/name)!=digest:raise ValueError('v5 checksum: '+name)
    official=ROOT/'results/黄芩生地权重校准与D3补齐实训/audit_summary_v5.tsv'
    assert sha(official)==sha(BASE/'audit_summary_v5.tsv')
    mats=identities();seeds={m['id']:m for n,m in mats.items() if n!='IOX4'}
    catalog=build_reconciled_identity_catalog(mats.values())
    molecules={m['inchikey']:m for m in mats.values()}
    save(PROC/'seed_additions.json',[dict(mats[n],route=family) for n,family in NEW.items()])
    source=RUN/'candidates.jsonl'
    write_lines(source,[*literature(mats),*database_rows(mats)])
    ledger=[];prepared={}
    for idx,r in enumerate(jsonl(source),1):
        result=ra.prepare_reconciled(r,None,{},catalog,molecules,seeds)
        ledger.append(ca.compact_record(*result,source.relative_to(ROOT),idx,None,None))
        prepared[r['id']]=result[:-1]
    assert len(ledger)==len(prepared)
    relations=ca.reconcile_records(ledger)
    inc={l:[] for l in LAYERS}
    for r in ledger:
        if r['disposition']=='qualified':inc[r['layer']].append(ca.qualified_row(*prepared[r['id']],r))
    old={l:list(jsonl(BASE/ca.QUALIFIED[l])) for l in LAYERS}
    frozen={}
    for rows in old.values():
        for row in rows:
            key=physical_source(row)
            if key:frozen.setdefault(key,[]).append(row)
    prior_matches=[]
    for layer,items in inc.items():
        keep=[]
        for row in items:
            matches=frozen.get(physical_source(row),[])
            if matches and physical_source(row)[0]=='panel':
                # One panel can report several analytes. Compare the endpoint as well.
                matches=[x for x in matches if x['endpoint']['axis']==row['endpoint']['axis']
                         and x['endpoint']['name'].lower().replace(' elisa','')==row['endpoint']['name'].lower().replace(' elisa','')]
            if matches:
                prior_matches.append(dict(id=row['id'],frozen_ids=[x['id'] for x in matches],reason='same deposited record or paper panel/analyte/parent/dose'))
            else:keep.append(row)
        inc[layer]=keep
    layers,merges,status=v5.v4._merge(old,inc)
    repeated={r['id'] for r in prior_matches}
    for r in ledger:
        if r['id'] in repeated:r['disposition']='duplicate_frozen'
        if r['id'] in status:r['disposition']=status[r['id']]['merge_disposition']
    for l in ('D1','D2','D3'):
        write_lines(PROC/(l.lower()+'_incremental.jsonl'),[r for r in layers[l] if r['id'] in prepared])
    write_lines(RUN/'increment_qc.jsonl',ledger)
    write_lines(RUN/'dedup.jsonl',relations+merges+prior_matches)
    baseline_keys={r['original_measurement_key'] for rr in old.values() for r in rr if r.get('original_measurement_key')}
    added_keys=[r['original_measurement_key'] for rr in layers.values() for r in rr if r['id'] in prepared]
    assert len(added_keys)==len(set(added_keys)) and not baseline_keys.intersection(added_keys)
    for layer,records in layers.items():
        keys=[r['original_measurement_key'] for r in records]
        assert len(keys)==len(set(keys)),layer
    coverage(layers,old,mats)
    save(RUN/'qc_summary.json',dict(baseline={l:len(old[l]) for l in LAYERS},merged={l:len(layers[l]) for l in LAYERS},
                                    dispositions=dict(Counter(r['disposition'] for r in ledger)),tiers=dict(Counter(r['tier'] for r in ledger if r['layer']=='D3' and r['disposition']=='qualified'))))
    save(PROC/'source_manifest.json',dict(run=RUN.name,baseline_manifest=sha(BASE/'manifest.json'),published_audit_sha256=sha(official),
          files={str(p.relative_to(ROOT)):sha(p) for p in sorted(RAW.iterdir()) if p.is_file()},script_sha256=sha(Path(__file__)),
          acquisition_scripts={p.name:sha(p) for p in sorted(RUN.glob('*.py'))},
          products={str(p.relative_to(ROOT)):sha(p) for p in [*sorted(PROC.glob('*incremental.jsonl')),PROC/'seed_additions.json',RUN/'qc_summary.json',RUN/'target_monomer_coverage_matrix.tsv',RUN/'pair_condition_overlap.tsv',RUN/'d2_condition_detail.tsv',RUN/'increment_qc.jsonl',RUN/'dedup.jsonl']}))
if __name__=='__main__':
    main()
