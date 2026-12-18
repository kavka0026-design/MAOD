#!/usr/bin/env python3
"""Compute the frozen seven-item liver MAOD score once per eid."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
N = 18448
SCORE = 'MAOD_liver_primary'
KEY = 'food_group_variable'
# Independent checks against the approved Step 10e log, not refitted thresholds.
EXPECTED = {
    'poultry': ([0., .5], '011', 7116),
    'processed_meats': ([0., .25, 1.], '0010', 4514),
    'fish_and_other_seafood': ([0., .1666666666666666, .5], '0111', 7584),
    'eggs': ([0., .5], '001', 3549),
    'sweetened_beverages': ([0., .5, 1.], '1000', 8475),
    'margarine': ([0., .4375, 1.2], '1110', 14763),
    'snacks_and_pastries': ([1., 2.1666666666666665, 3.5, 5.333333333333333], '11110', 14774)
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    src = args.run/'10e_liver_primary_rules'
    dst = args.output_dir or args.run/'10f_liver_primary_score'
    check(not dst.exists(), 'Output exists, preserved: '+str(dst))
    rules = src/'liver_primary_rules.json'
    grades = src/'liver_grade_rules.csv'
    spec = json.loads(rules.read_text(encoding='utf-8'))
    audit = json.loads((src/'audit.json').read_text(encoding='utf-8'))
    check([spec[k] for k in ('score','organ','outcome','unit','score_range')]==
          [SCORE,'liver','liver_z_age_gap','servings/day',[0,7]], 'Wrong score metadata')
    check([audit[k] for k in ('n_participants','n_components','n_grades','n_one_sum')]==
          [N,7,27,60775], 'Step 10e audit mismatch')
    components = {c[KEY]:c for c in spec['components']}
    names = {'fg_'+s+'_servings_day':s for s in EXPECTED}
    check(len(spec['components'])==7 and set(components)==set(names), 'Unexpected components')
    levels = pd.read_csv(grades,encoding='utf-8-sig')
    check(len(levels)==27 and set(levels[KEY])==set(names), 'Grade table mismatch')
    base = args.run/'02c_liver_modeling_tables_primary_m5'/'liver_modeling_table_imputed_01.csv.gz'
    check(sha(base)==audit['inputs']['base']['sha256'], 'Step 02c input changed since 10e')
    df = pd.read_csv(base,low_memory=False,usecols=['eid']+list(names),dtype={'eid':str})
    check(len(df)==df.eid.nunique()==N, 'Missing/duplicate eid or unexpected cohort')
    scores = df[['eid']].copy()
    checks = []
    for key,name in names.items():
        c = components[key]
        cuts,code,n_one = EXPECTED[name]
        points = c['grade_points']
        check(c['cuts']==cuts and points==list(map(int,code)) and c['n_one']==n_one
              and c['n_zero']==N-n_one,name+' frozen rule changed')
        x = df[key].to_numpy(dtype=float)
        check(np.isfinite(x).all() and (x>=0).all(),name+' unexpected missing or invalid intake; no imputation')
        idx = np.searchsorted(c['cuts'], x, side='left')
        lab = levels.loc[levels[KEY]==key].sort_values('grade')
        check(lab.grade.tolist()==list(range(1,len(points)+1)) and lab.point.tolist()==points and
              np.bincount(idx,minlength=len(points)).tolist()==lab.n.tolist(),name+' grade mismatch')
        one = np.asarray(points,dtype=int)[idx]
        # Check every individual against an independent, direct window calculation.
        first,last = code.index('1'),code.rindex('1')
        mask = x>=0 if first==0 else x>cuts[first-1]
        if last<len(cuts):
            mask &= x<=cuts[last]
        check(np.array_equal(one,mask) and int(one.sum())==n_one,name+' interval mismatch')
        scores['point_'+name] = one
        checks.append(dict(food_group=name,n_one=n_one,n_zero=N-n_one,percent_one=100*n_one/N))
    scores[SCORE] = scores.iloc[:,1:].sum(axis=1,min_count=7)
    y = scores[SCORE]
    check(y.between(0,7).all() and y.sum()==60775,'Score sum or range mismatch')
    counts = np.bincount(y.to_numpy(dtype=int),minlength=8)
    check(counts.sum()==N and counts@np.arange(8)==60775,'Distribution mismatch')
    distribution = pd.DataFrame({SCORE:np.arange(8),'n':counts,'percent':100*counts/N})
    report = dict(score=SCORE,n=N,n_unique_eids=N,n_missing=int(y.isna().sum()),n_components=7,
                  total_points=int(y.sum()),mean=float(y.mean()),sd=float(y.std(ddof=1)),
                  minimum=int(y.min()),q1=float(y.quantile(.25)),median=float(y.median()),
                  q3=float(y.quantile(.75)),maximum=int(y.max()),rules_sha256=sha(rules),
                  grades_sha256=sha(grades),base_sha256=audit['inputs']['base']['sha256'])
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'result'
        stage.mkdir(mode=0o700)
        file=stage/'liver_primary_scores.csv.gz'
        scores.to_csv(file,index=False)
        check(scores.equals(pd.read_csv(file,dtype={'eid':str})), 'Written scores differ')
        distribution.to_csv(stage/'liver_score_distribution.csv',index=False)
        pd.DataFrame(checks).to_csv(stage/'liver_component_checks.csv',index=False)
        (stage/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        stage.rename(dst)
    print(distribution.to_string(index=False))
    print(json.dumps(report,indent=2))
    print('Output:',dst)
    print('Step 10f PASSED. Liver primary score only.')


if __name__=='__main__':
    main()
