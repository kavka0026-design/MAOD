"""MAOD Step 10b. MODERN-inspired candidate classes only, no scoring.
Source: doi:10.1038/s41562-025-02255-w, Methods p.2322 and Fig.3b.
Endpoint CI screens and conflict checks are MAOD operational choices.
"""
import argparse
import csv
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
K = 'food_group_variable'
Q = 'fdr_bh_within_model_all_pairwise_tests'
Y = 'liver_z_age_gap'
FOODS = {'wine','poultry','processed meats','high fat dairy products',
         'fish and other seafood','eggs','sweetened beverages','margarine',
         'low fat dairy products','snacks and pastries'}


def check(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def optional(v):
    if v.strip().lower() in ('','na','nan'):
        return None
    x = float(v)
    check(0 <= x <= 1,'Invalid probability '+v)
    return x


def labels(ids):
    return '|'.join('G'+str(i) for i in ids)


def classify(beta, edges):
    """beta ordered from G1. Edge (i,j) means i has lower gap than j."""
    n = len(beta)
    low = [i for i,b in enumerate(beta,1) if abs(b-min(beta)) <= 1e-12]
    high = [i for i,b in enumerate(beta,1) if abs(b-max(beta)) <= 1e-12]
    down = sorted((i,j) for i,j in edges if i>j)
    up = sorted((i,j) for i,j in edges if i<j)
    shape = '有局部波动'
    category = 'Unresolved'
    if len(low)>1 or len(high)>1:
        why = '极值并列，参照等级需复核'
    else:
        m = low[0]
        if 1<m<n and (m,1) in edges and (m,n) in edges:
            # As intake increases, gap should fall left of m and rise right of m.
            if any(j<=m for i,j in up) or any(j>=m for i,j in down):
                why = '中间最低，但同侧比较显示反向变化'
            else:
                category = 'Moderation'
                why = f'G{m}年龄差显著低于G1和G{n}，两侧无显著反向比较'
                if all(x>=y for x,y in zip(beta[:m-1],beta[1:m])) and all(
                        x<=y for x,y in zip(beta[m-1:],beta[m:])):
                    shape = '先降后升'
        elif (n,1) in edges and not up:
            category = 'Adequacy'
            why = f'G{n}年龄差显著低于G1，无显著反向比较'
            if all(x>=y for x,y in zip(beta,beta[1:])):
                shape = '逐级不升'
        elif (1,n) in edges and not down:
            category = 'Restriction'
            why = f'G{n}年龄差显著高于G1，无显著反向比较'
            if all(x<=y for x,y in zip(beta,beta[1:])):
                shape = '逐级不降'
        else:
            why = '存在相反方向的比较且未满足双端条件' if up and down else '首尾及双端比较证据不足'
    notes = []
    if shape=='有局部波动':
        notes.append('复核等级曲线')
    if not any((i,j) in edges for i in low for j in high):
        notes.append('最低与最高β等级差异未明确')
    if category=='Moderation' and high[0] not in (1,n):
        notes.append('最高β位于内部')
    if category=='Restriction' and high[0]!=n:
        notes.append('最高β不在末级')
    if category=='Adequacy' and high[0]!=1:
        notes.append('最高β不在首级')
    return dict(candidate_class=category,shape=shape,min_beta_grade=labels(low),
                max_beta_grade=labels(high),reason=why,flags='；'.join(notes))


def contrast(pairs,i,j):
    """Current grade minus reference. The reference itself has no CI."""
    if i==j:
        return (0,'','','','')
    b,l,h,p,q = pairs[min(i,j),max(i,j)]
    return (b,l,h,p,q) if i>j else (-b,-h,-l,p,q)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=ROOT/'10a_liver_binary_evidence')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'10b_liver_modern_classify')
    args=ap.parse_args()
    src,dst=args.input_dir,args.output_dir
    check(not dst.exists(),'Existing output preserved: '+str(dst))
    audit=json.loads((src/'liver_audit.json').read_text(encoding='utf-8'))
    check([audit[k] for k in ('organ','outcome','model','n_foods','n_grades','n_pairs')]
          ==['liver',Y,'model2',10,41,66],'Step 10a audit mismatch')
    foods,grades,pairs=[read(src/('liver_'+x+'.csv')) for x in ('foods','grades','pairs')]
    check([len(foods),len(grades),len(pairs)]==[10,41,66],'Unexpected table size')
    check({r['food_group'] for r in foods}==FOODS and len({r[K] for r in foods})==10,
          'Unexpected food list')
    for r in foods+grades+pairs:
        check(r['organ']=='liver' and r['outcome']==Y and r.get('model','model2')=='model2'
              and r[K]=='fg_'+r['food_group'].replace(' ','_')+'_servings_day','Metadata mismatch')
    summary=[]; detail=[]; all_pairs=[]
    for f in foods:
        key=f[K]
        name=f['food_group']
        check(f['selected_for_organ_signature'].lower()=='true',name+' not selected')
        g=sorted([r for r in grades if r[K]==key],key=lambda r:int(r['grade']))
        n=len(g)
        check(2<=n<=5 and [int(r['grade']) for r in g]==list(range(1,n+1))
              and sum(int(r['n']) for r in g)==18448 and all(int(r['n'])>0 for r in g),name+' grades')
        beta=[float(r['beta_vs_G1']) for r in g]
        check(beta[0]==0 and all(map(math.isfinite,beta)),name+' invalid G1 baseline')
        data={}; edges=set(); strong=set()
        for r in pairs:
            if r[K]!=key:
                continue
            i,j=int(r['reference_grade']),int(r['comparison_grade'])
            b,l,h,p,q=[float(r[x]) for x in ('beta','ci_low','ci_high','p_value',Q)]
            check(1<=i<j<=n and (i,j) not in data and int(r['m'])==5 and int(r['n'])==18448
                  and -math.inf<l<=b<=h<math.inf and 0<=p<=1 and 0<=q<=1 and p<=q+1e-10
                  and math.isclose(b,beta[j-1]-beta[i-1],abs_tol=1e-8),name+' invalid pair')
            if i==1:
                check(all(math.isclose(float(g[j-1][k+'_vs_G1']),v,abs_tol=1e-12)
                          for k,v in zip(('ci_low','ci_high','p','q'),(l,h,p,q))),name+' G1 mismatch')
            data[i,j]=b,l,h,p,q
            edge=(j,i) if h<0 else (i,j) if l>0 else None
            if edge:
                edges.add(edge)
                if q<.05:
                    strong.add(edge)
            all_pairs.append(dict(r,lower_gap_grade='G'+str(edge[0]) if edge else '',
                                  higher_gap_grade='G'+str(edge[1]) if edge else ''))
        check(set(data)==set(combinations(range(1,n+1),2)),name+' incomplete pairs')
        rp=optional(f['model2_rcs_nonlinear_p'])
        rq=optional(f['model2_rcs_nonlinear_fdr'])
        result=classify(beta,edges)
        flags=[result['flags']]
        if name=='wine':
            flags.append('酒类纳入另议')
        if rp is None:
            flags.append('RCS不可用')
        elif rp<.05:
            flags.append('复核RCS非线性形态')
        if not strong:
            flags.append('无两两比较通过FDR')
        result['flags']='；'.join(filter(None,flags))
        base=dict(organ='liver',outcome=Y,model='model2',food_group_variable=key,food_group=name)
        summary.append(dict(base,**result,n_grades=n,betas=' | '.join(map(str,beta)),
                            n_ci=len(edges),n_pair_fdr=len(strong),rcs_p=rp,rcs_q=rq,
                            food_fdr=f['fdr_robust_signature_core'],
                            pair_fdr_sensitivity=classify(beta,strong)['candidate_class']))
        for i,r in enumerate(g,1):
            row={k:v for k,v in r.items() if k not in ('draft_points','pair_fdr_points','reason','review_notes')}
            row.update(result)
            for which in ('min','max'):
                lab=result[which+'_beta_grade']
                vals=contrast(data,i,int(lab[1:])) if '|' not in lab else ('',)*5
                for field,v in zip(('beta','ci_low','ci_high','p','q'),vals):
                    row[field+'_vs_'+which]=v
            detail.append(row)
    check(len(detail)==41 and len(all_pairs)==66 and sum(r['n_ci'] for r in summary)==24
          and sum(r['n_pair_fdr'] for r in summary)==9,'Liver results differ from Step 10a')
    report=dict(source=str(src),doi='10.1038/s41562-025-02255-w',organ='liver',outcome=Y,
                foods=10,grades=41,pairs=66,counts=Counter(r['candidate_class'] for r in summary),
                rules='MAOD adaptation: internal minimum below both ends without within-arm reversals, otherwise directional endpoint contrast without opposing contrasts. Ties held for review.',
                evidence='Nominal 95% CI excludes 0. Pair BH sensitivity. RCS nonlinearity is annotation only. No points or alcohol exclusion.')
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'results'
        stage.mkdir()
        for label,rows in [('classes',summary),('dual_reference',detail),('pairs',all_pairs)]:
            write(stage/('liver_'+label+'.csv'),rows)
        (stage/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        stage.rename(dst)
    print('Food | class | min / max beta | CI / FDR counts | RCS P | FDR sensitivity | notes')
    for r in summary:
        print(r['food_group'],r['candidate_class'],r['min_beta_grade']+'/'+r['max_beta_grade'],
              str(r['n_ci'])+'/'+str(r['n_pair_fdr']),r['rcs_p'] if r['rcs_p'] is not None else 'NA',
              r['pair_fdr_sensitivity'],r['flags'] or '-',sep=' | ')
    print(dict(report['counts']))
    print('Output:',dst)
    print('Step 10b classification checks PASSED. Candidates only.')


if __name__=='__main__':
    main()
