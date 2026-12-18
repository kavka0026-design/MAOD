"""Liver MODERN-style grade review. No participant scores or final eligibility."""
import argparse
import csv
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT=Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
K='food_group_variable'
Q='fdr_bh_within_model_all_pairwise_tests'


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assign(kind,i,n,best,worst,vs):
    if kind=='Unresolved':
        return '', '未分类'
    if kind in ('Adequacy','Restriction'):
        return int(i!=worst), '最高β等级' if i==worst else '其他等级'
    check(kind=='Moderation' and 1<best<n,'Invalid moderation minimum')
    if i==best:
        return 1,'最低β等级'
    if i==worst:
        return 0,'最高β等级'
    if i in (1,n):
        return 0,'适量型两端'
    above=vs['min'][1]>0
    below=vs['max'][2]<0
    if above!=below:
        return int(below),'仅低于最高β组' if below else '仅高于最低β组'
    return '', '双参照均显著或均不显著，需复核中位数分割'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=ROOT/'10b_liver_modern_classify')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'10c_liver_score_draft')
    a=ap.parse_args()
    src,dst=a.input_dir,a.output_dir
    check(not dst.exists(),'Output exists: '+str(dst))
    audit=json.loads((src/'audit.json').read_text())
    foods,grades,pairs=[read(src/('liver_'+x+'.csv')) for x in ('classes','dual_reference','pairs')]
    check([audit[k] for k in ('organ','outcome','foods','grades','pairs')]==
          ['liver','liver_z_age_gap',10,41,66],'Audit mismatch')
    check([len(t) for t in (foods,grades,pairs)]==[10,41,66] and
          len({r[K] for r in foods})==10 and Counter(r['candidate_class'] for r in foods)==audit['counts'],'Counts')
    check(all(r['organ']=='liver' and r['outcome']=='liver_z_age_gap' and r['model']=='model2'
              for r in foods+grades+pairs),'Wrong metadata')
    summary=[]; detail=[]
    for f in foods:
        name,key,kind=f['food_group'],f[K],f['candidate_class']
        g=sorted([r for r in grades if r[K]==key],key=lambda r:int(r['grade']))
        n=len(g)
        check(n==int(f['n_grades']) and [int(r['grade']) for r in g]==list(range(1,n+1))
              and sum(int(r['n']) for r in g)==18448,name+' grades')
        beta=[float(r['beta_vs_G1']) for r in g]
        check(beta[0]==0 and all(map(math.isfinite,beta)),name+' beta')
        best,worst=beta.index(min(beta))+1,beta.index(max(beta))+1
        check(f['min_beta_grade']=='G'+str(best) and f['max_beta_grade']=='G'+str(worst),
              name+' tied or inconsistent references')
        data={}
        for r in pairs:
            if r[K]!=key:
                continue
            i,j=int(r['reference_grade']),int(r['comparison_grade'])
            b,l,h,p,q=[float(r[x]) for x in ('beta','ci_low','ci_high','p_value',Q)]
            check((i,j) not in data and 1<=i<j<=n and int(r['m'])==5 and int(r['n'])==18448
                  and -math.inf<l<=b<=h<math.inf and 0<=p<=1 and 0<=q<=1
                  and math.isclose(b,beta[j-1]-beta[i-1],abs_tol=1e-8),name+' pair mismatch')
            data[i,j]=b,l,h,p,q
        check(set(data)==set(combinations(range(1,n+1),2)),name+' missing pairs')
        scores=[]; rows=[]
        for i,r in enumerate(g,1):
            check(r['candidate_class']==kind,name+' class')
            vs={}
            for side,j in [('min',best),('max',worst)]:
                if i==j:
                    check(float(r['beta_vs_'+side])==0,name+' reference')
                    continue
                b,l,h,p,q=data[min(i,j),max(i,j)]
                vals=(b,l,h,p,q) if i>j else (-b,-h,-l,p,q)
                check(all(math.isclose(float(r[k+'_vs_'+side]),v,abs_tol=1e-12)
                          for k,v in zip(('beta','ci_low','ci_high','p','q'),vals)),name+' dual reference')
                vs[side]=vals
            score,why=assign(kind,i,n,best,worst,vs)
            scores.append(score)
            rows.append(dict(r,draft_point=score,point_reason=why))
        flags=[]
        if kind=='Unresolved' or '' in scores:
            flags.append('等级待定')
        if name=='wine':
            flags.append('酒类纳入另议')
        if (kind=='Adequacy' and worst!=1) or (kind=='Restriction' and worst!=n):
            flags.append('单一最高β赋零与分类方向冲突')
        if kind=='Moderation' and worst not in (1,n):
            flags.append('最高β位于内部')
        b,l,h,p,q=data[min(best,worst),max(best,worst)]
        if l<=0<=h:
            flags.append('极值比较CI含零')
        status='暂缓' if flags else '待确认草案'
        if kind!='Unresolved' and f['pair_fdr_sensitivity']!=kind:
            flags.append('仅名义分类，FDR未复现')
        notes='；'.join(flags)
        summary.append(dict(f,grade_order=' '.join(str(x) if x!='' else '?' for x in scores),
                            status=status,review=notes,extreme_p=p,extreme_q=q))
        detail.extend(dict(r,status=status,review=notes) for r in rows)
    check(len(detail)==41,'Grade output mismatch')
    info=dict(source=str(src),foods=len(summary),grades=len(detail),status=Counter(r['status'] for r in summary),
              rule='Exploratory single maximum beta interpretation for directional classes. Moderation uses two anchors and zero endpoints. No median imputation. No individual score.',
              unresolved_grades=sum(r['draft_point']=='' for r in detail))
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'results'
        stage.mkdir()
        write(stage/'liver_score_review.csv',summary)
        write(stage/'liver_grade_draft.csv',detail)
        (stage/'audit.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
        stage.rename(dst)
    print('Food | class | G1 to last | review | reasons')
    for r in summary:
        print(r['food_group'],r['candidate_class'],r['grade_order'],r['status'],r['review'],sep=' | ')
    print('Output:',dst)
    print('Step 10c draft checks PASSED. Not final scores.')


if __name__=='__main__':
    main()
