#!/usr/bin/env python3
"""Freeze only the approved seven-component liver MAOD rule. No individual output."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

RUN = Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
K = 'food_group_variable'
Y = 'liver_z_age_gap'
N = 18448
# Step 10d proposal in grade order, expected one-point count, candidate class.
SPEC = {
    'poultry': ('011', 7116, 'Adequacy'),
    'processed_meats': ('0010', 4514, 'Moderation'),
    'fish_and_other_seafood': ('0111', 7584, 'Adequacy'),
    'eggs': ('001', 3549, 'Adequacy'),
    'sweetened_beverages': ('1000', 8475, 'Restriction'),
    'margarine': ('1110', 14763, 'Restriction'),
    'snacks_and_pastries': ('11110', 14774, 'Restriction'),
}
EXCLUDED = {'wine': 'alcohol', 'high_fat_dairy_products': 'unresolved',
            'low_fat_dairy_products': 'unresolved'}
Q = ['quintile_'+str(i) for i in range(0,101,20)]


def key(name):
    return 'fg_'+name+'_servings_day'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grade_rows(table, food):
    return sorted((r for r in table if r[K]==food),key=lambda r:int(r['grade']))


def component(name, review, draft, levels, x):
    code, expected, kind = SPEC[name]
    food = key(name)
    check(review['candidate_class']==kind and ''.join(review['proposal'].split())==code
          and int(review['proposed_n_one'])==expected, name+' Step 10d proposal mismatch')
    for table in (levels,draft):
        check([int(r['grade']) for r in table]==list(range(1,len(code)+1)),name+' grade sequence')
    check(np.isfinite(x).all() and (x>=0).all(), name+' invalid/missing intake in development cohort')
    # Parse decimal strings using Python float. Do not round or use observed maxima as cuts.
    q = [float(levels[0][field]) for field in Q]
    check(np.isfinite(q).all() and q==sorted(q) and q[0]==0, name+' invalid quantiles')
    unique = sorted(set(q))
    rule = levels[0]['level_rule']
    if rule=='five_quintile_levels' and len(unique)==6:
        cuts = unique[1:-1]
    elif rule=='unique_quintile_breaks_with_repeated_zero_quintiles_combined' and 2<len(unique)<6:
        cuts = unique[:-1]
    else:
        raise ValueError(name+' unsupported Step 03 rule: '+rule)
    check(len(cuts)+1==len(code), name+' cutpoint count')
    # Equality goes to the lower grade, as in right-closed pd.cut.
    grade = np.searchsorted(cuts,x,side='left')+1
    check(np.array_equal(np.searchsorted(cuts,cuts,side='left'),np.arange(len(cuts))),
          name+' boundary check')
    rows = []
    for i,(r,d,point) in enumerate(zip(levels,draft,code),1):
        vals = x[grade==i]
        check(d['proposal_point']==point and int(d['n'])==int(r['n'])==len(vals)>0,
              name+' G%d grade counts/points differ'%i)
        for row in (r,d):
            check(row['level_rule']==rule and int(row['n_missing'])==0
                  and [float(row[k]) for k in Q]==q, name+' inconsistent grade metadata')
            for field,stat in [('lower_intake',vals.min()),('median_intake',np.median(vals)),
                               ('upper_intake',vals.max())]:
                check(np.isclose(float(row[field]),stat,rtol=1e-12,atol=1e-15),name+' '+field)
        lo = 0.0 if i==1 else cuts[i-2]
        hi = cuts[i-1] if i<=len(cuts) else None
        rows.append(dict(organ='liver',outcome=Y,food_group_variable=food,food_group=review['food_group'],
                         grade=i,point=int(point),lower=lo,lower_inclusive=i==1,upper=hi,
                         upper_inclusive=hi is not None,n=len(vals),observed_min=r['lower_intake'],
                         observed_max=r['upper_intake'],beta_vs_G1=d['beta_vs_G1'],
                         ci_low_vs_G1=d['ci_low_vs_G1'],ci_high_vs_G1=d['ci_high_vs_G1']))
    ones = [r for r in rows if r['point']==1]
    check(len(ones)==ones[-1]['grade']-ones[0]['grade']+1,name+' discontinuous window')
    low = ones[0]['lower']
    high = ones[-1]['upper']
    inclusive = ones[0]['lower_inclusive']
    mask = x>=low if inclusive else x>low
    if high is not None:
        mask &= x<=high
    check(np.array_equal(mask,np.array(list(map(int,code)))[grade-1]) and int(mask.sum())==expected,
          name+' 1-point count or window mismatch')
    interval = ('[' if inclusive else '(')+repr(low)+', '+('inf)' if high is None else repr(high)+']')
    result = dict(organ='liver',outcome=Y,food_group_variable=food,food_group=review['food_group'],
                  category=kind,grade_points=list(map(int,code)),cuts=cuts,one_point_interval=interval,
                  n_one=expected,n_zero=N-expected,step10d_action=review['action'],review=review['review'])
    return result,rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--output-dir',type=Path)
    args = parser.parse_args()
    root = args.run
    out = args.output_dir or root/'10e_liver_primary_rules'
    check(not out.exists(),'Existing output preserved: '+str(out))
    s3 = root/'03_food_wide_association_mi_scheme_c_v2'
    s10 = root/'10d_liver_rule_review'
    paths = dict(summary=s3/'step03_food_wide_association_mi_summary.json',
                 levels=s3/'food_group_level_definitions.csv',audit=s10/'audit.json',
                 rules=s10/'liver_rules.csv',grades=s10/'liver_grades.csv',
                 base=root/'02c_liver_modeling_tables_primary_m5'/'liver_modeling_table_imputed_01.csv.gz')
    meta = json.loads(paths['summary'].read_text(encoding='utf-8'))
    audit = json.loads(paths['audit'].read_text(encoding='utf-8'))
    check([meta[k] for k in ('organ','outcome','n_participants','n_imputations')]==['liver',Y,N,5],
          'Step 03 metadata mismatch')
    check([audit[k] for k in ('foods','grades','pairs')]==[10,41,66] and
          set(audit['changed_foods'])=={'eggs','sweetened beverages'},'Step 10d audit mismatch')
    rules,grades,levels = [read(paths[k]) for k in ('rules','grades','levels')]
    keys = {key(n) for n in (*SPEC,*EXCLUDED)}
    check(len(rules)==10 and len(grades)==41 and {r[K] for r in rules}=={r[K] for r in grades}==keys,
          'Step 10d food list mismatch')
    check(all(r.get('organ','liver')=='liver' and r.get('outcome',Y)==Y for r in rules+grades+levels)
          and all(r['model']=='model2' for r in rules+grades),'Wrong organ, outcome or model')
    # Match Step 03 read_csv settings. Step 03 verified foods equal across imputations.
    df = pd.read_csv(paths['base'],low_memory=False,usecols=['eid',Y]+[key(n) for n in SPEC])
    check(len(df)==df.eid.nunique()==N and np.isfinite(df[Y]).all(),'Invalid Step 02c cohort')
    by_key = {r[K]:r for r in rules}
    components,details = [],[]
    for name in SPEC:
        k = key(name)
        comp,rows = component(name,by_key[k],grade_rows(grades,k),grade_rows(levels,k),
                              df[k].to_numpy(dtype=float))
        components.append(comp)
        details.extend(rows)
    check(len(details)==27,'Expected 27 included grades')
    spec = dict(score='MAOD_liver_primary',organ='liver',outcome=Y,unit='servings/day',
                scoring='sum of seven equal-weight binary points',score_range=[0,7],
                assign='For finite nonnegative intake x, index grade_points by bisect_left(cuts,x), zero-based. Last grade open-ended.',
                missing='No zero substitution. If any component is missing, total is missing. Reject negative or infinite inputs.',
                components=components,excluded={key(k):v for k,v in EXCLUDED.items()})
    report = dict(n_participants=N,n_components=7,n_grades=len(details),n_one_sum=sum(c['n_one'] for c in components),
                  inputs={k:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k,p in paths.items()},
                  checks='Step 03 bins, grade counts and observed summaries, Step 10d proposals, binary window agreement',
                  personal_scores_written=False)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'results'
        stage.mkdir()
        write(stage/'liver_components.csv',[dict(c,grade_points=' '.join(map(str,c['grade_points'])),
                                               cuts=json.dumps(c['cuts'])) for c in components])
        write(stage/'liver_grade_rules.csv',details)
        for filename,data in [('liver_primary_rules.json',spec),('audit.json',report)]:
            (stage/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        frozen = json.loads((stage/'liver_primary_rules.json').read_text(encoding='utf-8'))
        check(frozen==spec,'JSON round-trip mismatch')
        stage.rename(out)
    print('Food | grade points | one-point interval (servings/day) | n_one')
    for c in components:
        print(c['food_group'],c['grade_points'],c['one_point_interval'],c['n_one'],sep=' | ')
    print('Output:',out)
    print('Step 10e PASSED. 7 components, 27 grades, primary score only.')


if __name__=='__main__':
    main()
