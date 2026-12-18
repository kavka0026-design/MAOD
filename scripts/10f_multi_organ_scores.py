#!/usr/bin/env python3
"""Apply frozen Step 10e MAOD rules for seven non-liver organs, once per eid."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(f'{Path.home()}/MAOD/outputs')
N = 18448
KEY = 'food_group_variable'
# Counts verified in the approved Step 10e batch: components, grades, missing, FDR.
EXPECTED = {
    'adipose': (5,21,146,5), 'pancreas': (7,29,0,6), 'kidney': (6,24,0,3),
    'intestine': (6,26,146,4), 'muscle': (1,5,0,1), 'artery': (5,18,0,4),
    'immune': (5,19,0,0)
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def write_scores(frame, path):
    frame.to_csv(path, index=False)
    types = {c: 'Int64' for c in frame.columns if c != 'eid'}
    types['eid'] = str
    actual = pd.read_csv(path, dtype=types)
    check(frame.equals(actual), 'CSV readback mismatch '+path.name)


def score_organ(organ, src, stage, manifest):
    size, ng, missing, robust = EXPECTED[organ]
    score = 'MAOD_muscle_low_fat_dairy_indicator' if organ=='muscle' else f'MAOD_{organ}_primary'
    role = {'muscle':'single_component','immune':'exploratory_composite'}.get(organ,'primary_composite')
    folder = src/organ
    for name in ('rules.json','grade_rules.csv','audit.json'):
        check(sha(folder/name)==manifest[organ+'/'+name], 'Step 10e changed: '+name)
    spec, audit = load(folder/'rules.json'), load(folder/'audit.json')
    check(audit['rule_sha256']==sha(folder/'rules.json'), 'Rule hash mismatch')
    for item in (audit, spec):
        check([item[k] for k in ('organ','role','score')]==[organ,role,score], 'Score identity')
    check([audit[k] for k in ('n_components','n_grades','n_missing','n_food_fdr_included',
          'n_participants','n_complete')]==[size,ng,missing,robust,N,N-missing], 'Audit totals')
    y = organ+'_z_age_gap'
    check(spec['outcome']==y and spec['unit']=='servings/day' and spec['score_range']==[0,size],
          'Outcome, unit or score range')
    comps = spec['components']
    keys = [c[KEY] for c in comps]
    check(len(keys)==len(set(keys))==size and sum(c['food_fdr'] for c in comps)==robust,
          'Component counts')
    if organ=='muscle':
        check(keys==['fg_low_fat_dairy_products_servings_day'] and comps[0]['grade_points']==[0,1,1,0,0],
              'Muscle indicator')
    levels = pd.read_csv(folder/'grade_rules.csv', encoding='utf-8-sig',float_precision='round_trip')
    check(len(levels)==ng and set(levels[KEY])==set(keys) and levels.organ.eq(organ).all()
          and levels.outcome.eq(y).all(), 'Grade input')
    base = Path(audit['inputs']['base']['path'])
    check(base.name==organ+'_modeling_table_imputed_01.csv.gz' and
          sha(base)==audit['inputs']['base']['sha256'], 'Step 02c file changed since Step 10e')
    df = pd.read_csv(base, usecols=['eid']+keys, dtype={'eid':str}, low_memory=False)
    check(len(df)==df.eid.nunique()==N and df.eid.str.strip().ne('').all(),'Invalid eid')
    df = df.sort_values('eid').reset_index(drop=True)
    scores = df[['eid']].copy()
    checks = []
    for c in comps:
        k = c[KEY]
        check(c['organ']==organ and c['outcome']==y and k.startswith('fg_') and k.endswith('_servings_day'),
              'Component metadata '+k)
        cuts = np.asarray(c['cuts'],dtype=float)
        points = np.asarray(c['grade_points'])
        lab = levels[levels[KEY]==k].sort_values('grade')
        check(len(points)==len(cuts)+1 and set(points)=={0,1} and np.isfinite(cuts).all()
              and (cuts>=0).all() and (np.diff(cuts)>0).all()
              and lab.grade.tolist()==list(range(1,len(points)+1))
              and lab.point.tolist()==points.tolist(), 'Grade definition '+k)
        x = df[k].to_numpy(dtype=float)
        valid = ~np.isnan(x)
        v = x[valid]
        check(len(v)>0 and np.isfinite(v).all() and (v>=0).all(), 'Invalid intake '+k)
        idx = np.searchsorted(cuts,v,side='left')
        check(np.bincount(idx,minlength=len(points)).tolist()==lab.n.tolist(), 'Grade counts '+k)
        # Independently assign each observed intake by the right-closed intervals in the CSV.
        direct = np.zeros(len(v),dtype=int)
        hits = np.zeros(len(v),dtype=int)
        for row in lab.itertuples():
            mask = v>=row.lower if row.lower_inclusive else v>row.lower
            if pd.notna(row.upper):
                mask &= v<=row.upper if row.upper_inclusive else v<row.upper
            hits += mask
            direct[mask] = row.grade
        check((hits==1).all() and np.array_equal(direct,idx+1), 'Interval disagreement '+k)
        p = points[idx]
        n1, n0, nm = int(p.sum()), int((p==0).sum()), int((~valid).sum())
        check([n1,n0,nm]==[c['n_one'],c['n_zero'],c['n_missing']], 'Point counts '+k)
        col = 'point_'+k[3:-len('_servings_day')]
        vals = np.full(N,np.nan)
        vals[valid] = p
        scores[col] = pd.array(vals,dtype='Int64')
        checks.append(dict(organ=organ,food_group=c['food_group'],food_group_variable=k,
                           n_one=n1,n_zero=n0,n_missing=nm,percent_one_observed=100*n1/len(v)))
    full = df[keys].notna().all(axis=1)
    point_frame = scores.iloc[:,1:]
    total = point_frame.astype('float64').sum(axis=1,min_count=size).astype('Int64')
    check(total.notna().equals(full) and int(total.isna().sum())==missing, 'Missing totals')
    valid_totals = total.dropna().to_numpy(dtype=int)
    counts = np.bincount(valid_totals,minlength=size+1)
    check(len(counts)==size+1 and counts.sum()==N-missing and
          int(counts@np.arange(size+1))==int(point_frame.loc[full].to_numpy(dtype=int).sum()),
          'Score distribution mismatch')
    scores[score] = total
    dist = pd.DataFrame(dict(organ=organ,score=score,value=np.arange(size+1),n=counts,
                             percent_complete=100*counts/(N-missing)))
    stats = dict(organ=organ,score=score,role=role,n=N,n_components=size,n_complete=N-missing,
                 n_missing=missing,total_points=int(total.sum()),mean=float(total.mean()),
                 sd=float(total.std(ddof=1)),minimum=int(total.min()),q1=float(total.quantile(.25)),
                 median=float(total.median()),q3=float(total.quantile(.75)),maximum=int(total.max()))
    out = stage/organ
    out.mkdir()
    write_scores(scores,out/'scores.csv.gz')
    dist.to_csv(out/'score_distribution.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'component_checks.csv',index=False)
    save(out/'audit.json',dict(stats,base_sha256=audit['inputs']['base']['sha256'],
         rules_sha256=audit['rule_sha256'],scores_sha256=sha(out/'scores.csv.gz')))
    return scores[['eid',score]], stats, dist, checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rules-dir',type=Path,default=ROOT/'multi_organ_10e_rules_v1')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    src=args.rules_dir
    dst=args.output_dir or src.parent/'multi_organ_10f_scores_v1'
    check(not dst.exists(),'Existing output preserved: '+str(dst))
    audit=load(src/'audit.json')
    check([audit[k] for k in ('n_included','n_excluded','n_grades')]==[35,27,142],'Wrong Step 10e batch')
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'result'
        stage.mkdir(mode=0o700)
        wide=None
        summaries,distributions,checks=[],[],[]
        for organ in EXPECTED:
            try:
                data,s,d,c=score_organ(organ,src,stage,audit['outputs_sha256'])
            except Exception as exc:
                raise ValueError(f'{organ}: {exc}') from exc
            if wide is None:
                wide=data.copy()
            else:
                check(wide.eid.equals(data.eid),'Different eid set: '+organ)
                wide[s['score']]=data[s['score']]
            summaries.append(s)
            distributions.append(d)
            checks.extend(c)
            print('[PASS]',organ,s['n_complete'],'complete,',s['n_missing'],'missing',flush=True)
        check(wide.MAOD_adipose_primary.isna().equals(wide.MAOD_intestine_primary.isna()),
              'Whole-grain missing eid sets differ')
        check(wide.shape==(N,8) and len(checks)==35 and len(wide.dropna())==18302,'Batch totals')
        write_scores(wide,stage/'seven_organ_scores.csv.gz')
        pd.DataFrame(summaries).to_csv(stage/'score_summary.csv',index=False)
        pd.concat(distributions,ignore_index=True).to_csv(stage/'score_distributions.csv',index=False)
        pd.DataFrame(checks).to_csv(stage/'component_checks.csv',index=False)
        save(stage/'audit.json',dict(n_eids=N,n_complete_all_seven=len(wide.dropna()),
             n_components=len(checks),script_sha256=sha(Path(__file__)),rules_audit_sha256=sha(src/'audit.json'),
             summary=summaries,outputs_sha256={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}))
        check(not dst.exists(),'Output appeared during run')
        stage.rename(dst)
    print('Output:',dst)
    print('Step 10f PASSED. 7 organs, 35 components, 18448 unique eids.')


if __name__=='__main__':
    main()
