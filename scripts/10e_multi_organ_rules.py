#!/usr/bin/env python3
"""Freeze the approved MAOD rules for seven non-liver organs. Aggregate outputs only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

RUNS = {
    'adipose': ('20260910',9,5), 'pancreas': ('20260912',10,8),
    'kidney': ('20260913',9,4), 'intestine': ('20260914',9,4),
    'muscle': ('20260914',8,3), 'artery': ('20260915',8,7),
    'immune': ('20260915',9,1),
}
ALCOHOL = {'fg_'+k+'_servings_day' for k in ('beer','wine','liquor')}
ROOT = Path(f'{Path.home()}/MAOD/outputs')
K='food_group_variable'
N=18448
# Approved Step 10d review. Each entry is (class, grade code or exclusion, food-level FDR).
APPROVED = {
    'adipose': {
        'green_leafy_vegetables': ('Unresolved', 'unresolved', False),
        'whole_grains': ('Adequacy', '01111', True),
        'sweetened_beverages': ('Unresolved', 'unresolved', False),
        'other_vegetables': ('Unresolved', 'unresolved', False),
        'red_meats': ('Adequacy', '0111', True),
        'high_fat_dairy_products': ('Moderation', '01000', True),
        'poultry': ('Adequacy', '011', True),
        'wine': ('Unresolved', 'alcohol', False),
        'fried_and_fast_foods': ('Restriction', '1110', True),
    },
    'pancreas': {
        'berries': ('Adequacy', '011', False),
        'processed_meats': ('Moderation', 'no_window', False),
        'wine': ('Adequacy', 'alcohol', True),
        'poultry': ('Unresolved', 'unresolved', True),
        'butter': ('Restriction', '1110', True),
        'citrus_fruits': ('Adequacy', '011', True),
        'other_fruits': ('Adequacy', '01111', True),
        'fish_and_other_seafood': ('Adequacy', '0111', True),
        'high_fat_dairy_products': ('Restriction', '11110', True),
        'coffee': ('Adequacy', '01111', True),
    },
    'kidney': {
        'margarine': ('Restriction', '1110', False),
        'green_leafy_vegetables': ('Adequacy', '0111', False),
        'sweetened_beverages': ('Restriction', '1110', True),
        'red_meats': ('Unresolved', 'unresolved', False),
        'tea': ('Adequacy', '01111', True),
        'whole_grains': ('Unresolved', 'unresolved', False),
        'wine': ('Adequacy', 'alcohol', True),
        'nuts': ('Adequacy', '011', False),
        'fried_and_fast_foods': ('Restriction', '1100', True),
    },
    'intestine': {
        'processed_meats': ('Moderation', '0110', False),
        'olive_oil': ('Restriction', '10', False),
        'butter': ('Unresolved', 'unresolved', False),
        'coffee': ('Moderation', '01000', True),
        'red_meats': ('Unresolved', 'unresolved', False),
        'wine': ('Unresolved', 'alcohol', False),
        'snacks_and_pastries': ('Adequacy', '01111', True),
        'whole_grains': ('Adequacy', '01111', True),
        'water': ('Restriction', '11110', True),
    },
    'muscle': {
        'beer': ('Adequacy', 'alcohol', True),
        'processed_meats': ('Moderation', 'no_window', False),
        'margarine': ('Unresolved', 'unresolved', False),
        'sweetened_beverages': ('Unresolved', 'unresolved', False),
        'wine': ('Adequacy', 'alcohol', False),
        'water': ('Unresolved', 'unresolved', True),
        'butter': ('Unresolved', 'unresolved', False),
        'low_fat_dairy_products': ('Moderation', '01100', True),
    },
    'artery': {
        'beer': ('Adequacy', 'alcohol', True),
        'margarine': ('Restriction', '1110', False),
        'wine': ('Adequacy', 'alcohol', True),
        'poultry': ('Adequacy', '011', True),
        'organ_meats': ('Adequacy', '01', True),
        'green_leafy_vegetables': ('Unresolved', 'unresolved', True),
        'snacks_and_pastries': ('Restriction', '11110', True),
        'processed_meats': ('Adequacy', '0111', True),
    },
    'immune': {
        'beer': ('Adequacy', 'alcohol', False),
        'processed_meats': ('Adequacy', '0111', False),
        'margarine': ('Restriction', '1110', False),
        'nuts': ('Restriction', '110', False),
        'tea': ('Unresolved', 'unresolved', False),
        'wine': ('Adequacy', 'alcohol', True),
        'red_meats': ('Unresolved', 'unresolved', False),
        'fried_and_fast_foods': ('Adequacy', '0111', False),
        'butter': ('Adequacy', '0011', False),
    },
}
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


def component(organ, name, review, draft, levels, values):
    kind, code, robust = APPROVED[organ][name]
    expected = int(review['proposed_n_one'])
    Y = organ+'_z_age_gap'
    missing = np.isnan(values)
    x = values[~missing]
    check(len(x)==int(review['n']) and len(x)>0, name+' observed count')
    food = key(name)
    check(review['candidate_class']==kind and ''.join(review['proposal'].split())==code
          and int(review['n_grades'])==len(code), name+' Step 10d proposal mismatch')
    for table in (levels,draft):
        check([int(r['grade']) for r in table]==list(range(1,len(code)+1)),name+' grade sequence')
    check(np.isfinite(x).all() and (x>=0).all(), name+' invalid/missing intake in development cohort')
    # Parse decimal strings using Python float. Do not round or use observed maxima as cuts.
    q = [float(levels[0][field]) for field in Q]
    check(np.isfinite(q).all() and q==sorted(q) and q[0]>=0, name+' invalid quantiles')
    unique = sorted(set(q))
    rule = levels[0]['level_rule']
    if rule=='five_quintile_levels' and len(unique)==6:
        cuts = unique[1:-1]
    elif rule=='unique_quintile_breaks_with_repeated_zero_quintiles_combined' and 2<len(unique)<6:
        cuts = unique[:-1]
    elif len(unique)==2 and rule==('binary_nonintake_vs_intake' if q[0]==0 else 'binary_lower_vs_higher_observed_intake'):
        cuts = [q[0]]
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
            check(row['level_rule']==rule and int(row['n_missing'])==int(missing.sum())
                  and [float(row[k]) for k in Q]==q, name+' inconsistent grade metadata')
            for field,stat in [('lower_intake',vals.min()),('median_intake',np.median(vals)),
                               ('upper_intake',vals.max())]:
                check(np.isclose(float(row[field]),stat,rtol=1e-12,atol=1e-15),name+' '+field)
        lo = 0.0 if i==1 else cuts[i-2]
        hi = cuts[i-1] if i<=len(cuts) else None
        rows.append(dict(organ=organ,outcome=Y,food_group_variable=food,food_group=review['food_group'],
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
    result = dict(organ=organ,outcome=Y,food_group_variable=food,food_group=review['food_group'],
                  category=kind,grade_points=list(map(int,code)),cuts=cuts,one_point_interval=interval,
                  n_one=expected,n_zero=len(x)-expected,n_missing=int(missing.sum()),food_fdr=robust,step10d_action=review['action'],review=review['review'])
    return result,rows


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    check(json.loads(path.read_text(encoding='utf-8'))==data, 'JSON readback '+str(path))


def freeze(root, source, stage, organ, upstream):
    date, n, fdr = RUNS[organ]
    run = root / (organ+'_paper_v2_'+date)
    y = organ+'_z_age_gap'
    s3 = run/'03_food_wide_association_mi_scheme_c_v2'
    s10 = source/organ/'10d'
    files = dict(summary=s3/'step03_food_wide_association_mi_summary.json',
                 levels=s3/'food_group_level_definitions.csv',
                 rules=s10/'rules.csv', grades=s10/'grades.csv',
                 base=run/f'02c_{organ}_modeling_tables_primary_m5'/f'{organ}_modeling_table_imputed_01.csv.gz')
    hashes = {k:dict(path=str(v),sha256=digest(v)) for k,v in files.items()}
    for k in ('summary','levels'):
        check(upstream.get(str(files[k]))==hashes[k]['sha256'], 'Step 03 input changed: '+k)
    meta=json.loads(files['summary'].read_text(encoding='utf-8-sig'))
    check([meta[k] for k in ('organ','outcome','n_participants','n_imputations','n_food_groups')]
          ==[organ,y,N,5,34], 'Step 03 metadata')
    rules,grades,levels = [read(files[k]) for k in ('rules','grades','levels')]
    expected = APPROVED[organ]
    keys = {key(name) for name in expected}
    check(len(rules)==n==len(keys) and {r[K] for r in rules}=={r[K] for r in grades}==keys
          and len({r[K] for r in levels})==34, 'Food list mismatch')
    check(all(r['organ']==organ and r['outcome']==y for r in rules+grades+levels)
          and all(r['model']=='model2' for r in rules+grades), 'Organ, outcome or model')
    check(sum(r['food_fdr']=='True' for r in rules)==fdr, 'FDR total')
    by_key = {r[K]:r for r in rules}
    included = [key(k) for k,(_,code,_) in expected.items() if code.isdigit()]
    df = pd.read_csv(files['base'],low_memory=False,usecols=['eid',y]+included)
    check(len(df)==df.eid.nunique()==N and np.isfinite(df[y]).all(),'Invalid Step 02c cohort')
    components,details,decisions = [],[],[]
    excluded = {}
    for name,(category,code,robust) in expected.items():
        k=key(name)
        r=by_key[k]
        chosen=k in included
        draft=grade_rows(grades,k)
        lev=grade_rows(levels,k)
        check(r['candidate_class']==category and r['food_fdr']==str(robust)
              and r['review_candidate']==str(chosen) and (k in ALCOHOL)==(code=='alcohol')
              and r['alcohol']==str(k in ALCOHOL), name+' review mismatch')
        check(len(draft)==len(lev)==int(r['n_grades']) and
              all(int(a['grade'])==int(b['grade'])==i and a['candidate_class']==category
                  and a['review_candidate']==str(chosen) and a['food_group']==b['food_group']==r['food_group']
                  for i,(a,b) in enumerate(zip(draft,lev),1)), name+' grade metadata')
        if chosen:
            comp,rows=component(name=name,organ=organ,review=r,draft=draft,levels=lev,
                                values=df[k].to_numpy(dtype=float))
            components.append(comp)
            details.extend(rows)
        else:
            check(r['action']=={'unresolved':'排除未分类','alcohol':'排除酒类',
                                'no_window':'待定，复核分段'}[code], name+' exclusion mismatch')
            excluded[k]=code
        decisions.append(dict(organ=organ,outcome=y,food_group_variable=k,food_group=r['food_group'],
                              category=category,food_fdr=robust,step10d_action=r['action'],
                              included=chosen,grade_points=' '.join(code) if chosen else '',
                              exclusion_reason=excluded.get(k,'')))
    count=len(components)
    complete=int(df[included].notna().all(axis=1).sum())
    role={'muscle':'single_component','immune':'exploratory_composite'}.get(organ,'primary_composite')
    score='MAOD_muscle_low_fat_dairy_indicator' if organ=='muscle' else f'MAOD_{organ}_primary'
    spec=dict(score=score,organ=organ,outcome=y,role=role,unit='servings/day',
              scoring='single binary indicator' if count==1 else 'sum of equal-weight binary points',
              score_range=[0,count],assign='For finite nonnegative x use grade_points[bisect_left(cuts,x)].',
              missing='Missing any component means missing score. Reject negative or infinite intake.',
              components=components,excluded=excluded)
    stats=dict(organ=organ,role=role,score=score,n_foods=n,n_components=count,n_excluded=len(excluded),
               n_food_fdr_included=sum(c['food_fdr'] for c in components),n_grades=len(details),
               n_participants=N,n_complete=complete,n_missing=N-complete)
    dest=stage/organ
    dest.mkdir()
    save(dest/'rules.json',spec)
    save(dest/'audit.json',dict(stats,inputs=hashes,rule_sha256=digest(dest/'rules.json'),
                                 personal_scores_written=False))
    table=[dict(c,grade_points=' '.join(map(str,c['grade_points'])),cuts=json.dumps(c['cuts']))
           for c in components]
    write(dest/'components.csv',table)
    write(dest/'grade_rules.csv',details)
    write(dest/'decisions.csv',decisions)
    return stats,table,details,decisions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--review-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    source=args.review_dir or args.root/'multi_organ_10abcd_review_v1'
    out=args.output_dir or args.root/'multi_organ_10e_rules_v1'
    check(not out.exists(),'Existing output preserved: '+str(out))
    audit=source/'audit.json'
    upstream=json.loads(audit.read_text(encoding='utf-8-sig'))
    check(set(upstream['organs'])==set(RUNS) and upstream['food_organ_rows']==62
          and upstream['grade_rows']==250,'Wrong Step 10a-d batch')
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'publish'
        stage.mkdir()
        counts,foods,grades,decisions=[],[],[],[]
        for organ in RUNS:
            try:
                stats,c,g,d=freeze(args.root,source,stage,organ,upstream['inputs_sha256'])
            except Exception as exc:
                raise ValueError(f'{organ}: {exc}') from exc
            counts.append(stats)
            foods.extend(c)
            grades.extend(g)
            decisions.extend(d)
            print('[PASS]',organ,stats['role'],len(c),'components,',stats['n_complete'],'complete',flush=True)
        check([r['n_components'] for r in counts]==[5,7,6,6,1,5,5] and len(foods)==35
              and len(decisions)==62,'Batch count mismatch')
        write(stage/'organ_counts.csv',counts)
        write(stage/'all_components.csv',foods)
        write(stage/'all_grade_rules.csv',grades)
        write(stage/'all_decisions.csv',decisions)
        save(stage/'audit.json',dict(counts=counts,script_sha256=digest(Path(__file__)),
             review_audit_sha256=digest(audit),n_included=len(foods),n_excluded=len(decisions)-len(foods),
             n_grades=len(grades),personal_scores_written=False,
             outputs_sha256={str(p.relative_to(stage)):digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}))
        check(not out.exists(),'Output appeared during run')
        stage.rename(out)
    print('Output:',out)
    print('Step 10e PASSED. 7 organs, 35 components, 27 exclusions. Rules only.')


if __name__=='__main__':
    main()
