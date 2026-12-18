"""Step 10d: compare directional alternatives with 10c, no individual scoring."""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
K = 'food_group_variable'
Q = 'fdr_bh_within_model_all_pairwise_tests'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def options(kind, raw, best, worst):
    n = len(raw)
    if kind == 'Unresolved':
        return []
    if kind == 'Moderation':
        return [raw] if '?' not in raw else []
    check(kind in ('Adequacy','Restriction'), 'Unknown class')
    codes = ['0'*t+'1'*(n-t) if kind=='Adequacy' else '1'*t+'0'*(n-t)
             for t in range(1,n)]
    return [c for c in codes if c[best-1]=='1' and c[worst-1]=='0']


def compare(code, edges):
    return (sum(code[i-1]=='1' and code[j-1]=='0' for i,j in edges),
            sum(code[i-1]=='0' and code[j-1]=='1' for i,j in edges))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, default=ROOT)
    args = ap.parse_args()
    src = args.run/'10c_liver_score_draft'
    dst = args.run/'10d_liver_rule_review'
    check(not dst.exists(), 'Existing output preserved: '+str(dst))
    audit = json.loads((src/'audit.json').read_text())
    foods = read(src/'liver_score_review.csv')
    grades = read(src/'liver_grade_draft.csv')
    pairs = read(args.run/'10b_liver_modern_classify'/'liver_pairs.csv')
    check((len(foods),len(grades),len(pairs))==(10,41,66) and audit['unresolved_grades']==10,
          'Unexpected input counts')
    keys = {r[K] for r in foods}
    check(len(keys)==10 and all({r[K] for r in t}==keys for t in (grades,pairs)), 'Food keys')
    check(all(r['organ']=='liver' and r['outcome']=='liver_z_age_gap' and r['model']=='model2'
              for r in foods+grades+pairs),'Wrong metadata')
    overview, detail, candidates = [], [], []
    for f in foods:
        key, name, kind = f[K],f['food_group'],f['candidate_class']
        g = sorted([r for r in grades if r[K]==key],key=lambda r:int(r['grade']))
        n = len(g)
        raw = ''.join(r['draft_point'] or '?' for r in g)
        check(raw==f['grade_order'].replace(' ','') and set(raw)<=set('01?')
              and [int(r['grade']) for r in g]==list(range(1,n+1))
              and sum(int(r['n']) for r in g)==18448,name+' grades')
        beta = [float(r['beta_vs_G1']) for r in g]
        best,worst = int(f['min_beta_grade'][1:]),int(f['max_beta_grade'][1:])
        check(beta[best-1]==min(beta) and beta[worst-1]==max(beta),name+' extrema')
        edges, strong, seen = [], [], set()
        for r in pairs:
            if r[K]!=key:
                continue
            i,j = int(r['reference_grade']),int(r['comparison_grade'])
            b,l,h,q = [float(r[x]) for x in ('beta','ci_low','ci_high',Q)]
            check(1<=i<j<=n and (i,j) not in seen and int(r['m'])==5 and int(r['n'])==18448
                  and -math.inf<l<=b<=h<math.inf and 0<=q<=1
                  and math.isclose(b,beta[j-1]-beta[i-1],abs_tol=1e-8),name+' pair')
            seen.add((i,j))
            if h<0 or l>0:
                edges.append((j,i) if h<0 else (i,j))
                if q<.05:
                    strong.append(edges[-1])
        check(seen==set(combinations(range(1,n+1),2)) and len(edges)==int(f['n_ci'])
              and len(strong)==int(f['n_pair_fdr']),name+' counts')
        valid = []
        for c in options(kind,raw,best,worst):
            support,reverse = compare(c,edges)
            if reverse or not support:
                continue
            edits = sum(a!=b for a,b in zip(c,raw))
            valid.append((edits,c))
            candidates.append(dict(food_group=name,food_group_variable=key,grade_order=' '.join(c),
                                   edits=edits,n_one=sum(int(r['n']) for r,x in zip(g,c) if x=='1'),
                                   nominal_pairs_separated=support,fdr_pairs_separated=compare(c,strong)[0],
                                   nominal_pairs_same_score=len(edges)-support))
        valid.sort()
        unique = bool(valid) and (len(valid)==1 or valid[0][0]<valid[1][0])
        code = valid[0][1] if unique else '?'*n
        changes = '|'.join('G'+str(i) for i,(a,b) in enumerate(zip(raw,code),1) if a!=b and b!='?')
        if kind=='Unresolved':
            action='未分类，留空'
        elif name=='wine':
            action='酒类单列'
        elif not unique:
            action='无唯一方案，复核'
        elif changes:
            action='方向修正，复核'
        elif f['status']=='暂缓':
            action='保留暂缓'
        else:
            action='保留草案'
        overview.append(dict(f,proposal=' '.join(code),changed_grades=changes,action=action,
                             alternatives=' / '.join(' '.join(c) for _,c in valid),
                             proposed_n_one=sum(int(r['n']) for r,x in zip(g,code) if x=='1') if unique else ''))
        for r,x in zip(g,code):
            detail.append(dict(r,proposal_point='' if x=='?' else x,action=action))
    info=dict(input=str(src),foods=len(overview),grades=len(detail),pairs=len(pairs),
              changed_foods=[r['food_group'] for r in overview if r['changed_grades']],
              rule='Exploratory MAOD comparison. Preserve extreme anchors. Directional classes only: monotone binary scores with fewest grade changes. Moderation: retain draft only. Require >=1 nominal pair separated and none reversed. No individual scores.')
    with TemporaryDirectory(dir=args.run) as temp:
        stage=Path(temp)/'review'
        stage.mkdir()
        for label,rows in [('rules',overview),('grades',detail),('alternatives',candidates)]:
            write(stage/('liver_'+label+'.csv'),rows)
        (stage/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        stage.rename(dst)
    print('Food | Step 10c | proposal | changed | action | n with 1 point')
    for r in overview:
        print(r['food_group'],r['grade_order'],r['proposal'],r['changed_grades'] or '-',
              r['action'],r['proposed_n_one'] or '-',sep=' | ')
    print('Step 10d review PASSED. No final score.',dst)


if __name__=='__main__':
    main()
