"""Review candidate one-interval binary scores. Never fit or assign personal scores."""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

K='food_group_variable'
Q='fdr_bh_within_model_all_pairwise_tests'
ROOT=Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
Y='liver_z_age_gap'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def windows(code):
    """Return all nonconstant contiguous blocks of ones consistent with fixed labels."""
    n=len(code)
    result=[]
    for a,b in combinations(range(n+1),2):
        proposed='0'*a+'1'*(b-a)+'0'*(n-b)
        if b-a<n and all(x in ('?',y) for x,y in zip(code,proposed)):
            result.append(proposed)
    return result


def describe(code):
    options=windows(code)
    if not options:
        status='无相容连续区间'
    elif len(options)>1:
        status='多解'
    elif '?' in code:
        status='连续性假设下唯一'
    else:
        status='原分值完整且连续'
    return status,options


def marks(n,edges):
    low={i for i,j in edges}
    high={j for i,j in edges}
    return ''.join('?' if (i in low)==(i in high) else '1' if i in low else '0'
                   for i in range(1,n+1))


def show(code):
    return ' '.join(code)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=ROOT/'10a_liver_binary_evidence')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'10b_liver_binary_review')
    args=ap.parse_args()
    src,dst=args.input_dir,args.output_dir
    require(not dst.exists(),'Existing output preserved: '+str(dst))
    meta=json.loads((src/'liver_audit.json').read_text())
    require([meta[x] for x in ('organ','outcome','model','n_foods','n_grades','n_pairs','n_unresolved')]
            ==['liver',Y,'model2',10,41,66,9],'Unexpected Step 10a audit')
    foods,grades,pairs,reviews=[read(src/('liver_'+x+'.csv')) for x in ('foods','grades','pairs','review')]
    keys={f[K] for f in foods}
    require([len(x) for x in (foods,grades,pairs,reviews)]==[10,41,66,10] and len(keys)==10
            and all({r[K] for r in x}==keys for x in (grades,pairs,reviews)),'Counts or keys differ')
    require(all(r['organ']=='liver' and r['outcome']==Y for r in foods+grades+pairs)
            and all(r['model']=='model2' for r in grades+pairs),'Wrong organ, outcome or model')
    summary=[]; details=[]; proposals=[]; contrasts=[]
    for f in foods:
        key=f[K]
        name=f['food_group']
        base=dict(organ='liver',outcome=Y,food_group_variable=key,food_group=name)
        g=sorted([r for r in grades if r[K]==key],key=lambda r:int(r['grade']))
        p=[r for r in pairs if r[K]==key]
        rev=next(r for r in reviews if r[K]==key)
        n=len(g)
        require(2<=n<=5 and [int(r['grade']) for r in g]==list(range(1,n+1))
                and sum(int(r['n']) for r in g)==18448,name+' grade error')
        seen=set(); edges=[]; strong=[]
        for r in p:
            i,j=int(r['reference_grade']),int(r['comparison_grade'])
            b,lo,hi,pv,q=[float(r[x]) for x in ('beta','ci_low','ci_high','p_value',Q)]
            require(1<=i<j<=n and (i,j) not in seen and int(r['m'])==5 and int(r['n'])==18448
                    and -math.inf<lo<=b<=hi<math.inf and 0<=pv<=1 and 0<=q<=1 and pv<=q+1e-10,
                    name+' invalid comparison')
            seen.add((i,j))
            require(math.isclose(b,float(g[j-1]['beta_vs_G1'])-float(g[i-1]['beta_vs_G1']),abs_tol=1e-8),
                    name+' beta mismatch')
            if i==1:
                for field,value in [('ci_low',lo),('ci_high',hi),('p',pv),('q',q)]:
                    require(math.isclose(float(g[j-1][field+'_vs_G1']),value,abs_tol=1e-12),name+' G1 mismatch')
            edge=(j,i) if hi<0 else (i,j) if lo>0 else None
            if edge:
                edges.append(edge)
                if q<.05:
                    strong.append(edge)
            contrasts.append(dict(r,lower_gap_grade='G'+str(edge[0]) if edge else '',
                                  higher_gap_grade='G'+str(edge[1]) if edge else '',pair_fdr=q<.05))
        require(seen==set(combinations(range(1,n+1),2)),name+' missing comparison')
        code=marks(n,edges)
        qc=marks(n,strong)
        require(code==''.join(r['draft_points'] or '?' for r in g)==rev['grade_points'].replace(' ','')
                and qc==''.join(r['pair_fdr_points'] or '?' for r in g)
                and len(edges)==int(rev['n_ci_excludes_zero']) and len(strong)==int(rev['n_pair_fdr']),
                name+' Step 10a inconsistency')
        status,options=describe(code)
        summary.append(dict(base,grade_points=show(code),status=status,n_options=len(options),
                            options=' / '.join(map(show,options)),pair_fdr_points=show(qc),
                            n_ci=len(edges),n_pair_fdr=len(strong),food_fdr=f['fdr_robust_signature_core'],
                            rcs_p=f['model2_rcs_nonlinear_p'],rcs_q=f['model2_rcs_nonlinear_fdr'],
                            review_notes=rev['review_notes']))
        for t,r in enumerate(g):
            possible={opt[t] for opt in options}
            implied=next(iter(possible)) if code[t]=='?' and len(possible)==1 else ''
            details.append(dict(r,interval_status=status,implied_only_by_contiguity=implied,
                                possible_labels='|'.join(sorted(possible))))
        for opt in options:
            proposals.append(dict(base,candidate=show(opt),first_one=opt.index('1')+1,last_one=opt.rindex('1')+1,
                                  assumed_grades='|'.join('G'+str(i+1)+'='+opt[i] for i,x in enumerate(code) if x=='?'),
                                  n_one=sum(int(r['n']) for r,c in zip(g,opt) if c=='1'),
                                  n_nominal_contrasts_separated=sum(opt[i-1]!=opt[j-1] for i,j in edges),
                                  n_fdr_contrasts_separated=sum(opt[i-1]!=opt[j-1] for i,j in strong)))
    totals=[sum(r[x] for r in summary) for x in ('n_ci','n_pair_fdr')]
    require(totals==[24,9] and sum(r['grade_points'].count('?') for r in summary)==9,'Unexpected liver totals')
    dst.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'results'
        stage.mkdir()
        for name,rows in [('review',summary),('windows',proposals),('grades',details),('pairs',contrasts)]:
            write(stage/('liver_10b_'+name+'.csv'),rows)
        (stage/'audit.json').write_text(json.dumps(dict(input=str(src),foods=10,grades=41,pairs=66,
            nominal_pairs=24,fdr_pairs=9,options=len(proposals),rule='One nonempty consecutive block of 1s, at least one 0. Preserve Step 10a resolved labels. No final assignments. Blank RCS = unavailable.'),indent=2))
        stage.rename(dst)
    print('Food | Step10a | status | candidates | CI / FDR counts | RCS P / q')
    for r in summary:
        print(r['food_group'],r['grade_points'],r['status'],r['options'] or '-',
              str(r['n_ci'])+'/'+str(r['n_pair_fdr']),(r['rcs_p'] or 'NA')+' / '+(r['rcs_q'] or 'NA'),sep=' | ')
    print('Output:',dst)
    print('Step 10b checks PASSED. Candidate windows only.')


if __name__=='__main__':
    main()
