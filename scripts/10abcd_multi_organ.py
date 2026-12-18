#!/usr/bin/env python3
"""MAOD 10a-d. Standalone, aggregate inputs only. No personal score or finalized food list.
MODERN categories: doi:10.1038/s41562-025-02255-w. Endpoint screens, tie handling
and minimum-edit monotone proposals are MAOD conventions carried over from liver.
"""
from collections import Counter
from hashlib import sha256
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

KEY = "food_group_variable"
Q = "fdr_bh_within_model_all_pairwise_tests"
CORE = "fdr_robust_signature_core"



def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def flag(s):
    x = str(s).strip().lower()
    check(x in ("true", "false", "1", "0"), "Invalid flag: " + x)
    return x in ("true", "1")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def points(lower, higher):
    """Only assign a draft when the supported comparisons point in one direction."""
    if lower and higher:
        return "", "既低于部分等级又高于其他等级，待复核"
    if lower:
        return 1, "低于至少一组，无反向显著比较"
    if higher:
        return 0, "高于至少一组，无反向显著比较"
    return "", "所有比较区间均包含零，待复核"


def pattern_of(codes):
    if "" in codes:
        return "存在待定等级"
    if codes == sorted(codes):
        return "较高摄入段得分"
    if codes == sorted(codes,reverse=True):
        return "较低摄入段得分"
    ones = [i for i,c in enumerate(codes) if c==1]
    if ones[-1]-ones[0]+1 == len(ones):
        return "中间摄入段得分"
    return "得分区间不连续，待复核"


def display(codes):
    return " ".join("?" if x=="" else str(x) for x in codes)


def analyze(s, levels, pairs):
    k = s[KEY]
    levels.sort(key=lambda r: int(r["grade"]))
    g = list(range(1, len(levels)+1))
    check(2 <= len(g) <= 5 and [int(r["grade"]) for r in levels] == g, k+" grades")
    n = sum(int(r["n"]) for r in levels)
    last = -math.inf
    for r in levels:
        a, b, c = [float(r[t+"_intake"]) for t in ("lower","median","upper")]
        check(last < a <= b <= c < math.inf and int(r["n"]) > 0 and
              n + int(r["n_missing"]) == 18448, k+" intake or counts")
        last = c
    contrasts = {}
    for r in pairs:
        i, j = int(r["reference_grade"]), int(r["comparison_grade"])
        beta, lo, hi, p, q = [float(r[t]) for t in ("beta","ci_low","ci_high","p_value",Q)]
        check((i,j) not in contrasts and int(r["m"]) == 5 and int(r["n"]) == n,
              k+" duplicate or inconsistent m/n")
        check(-math.inf < lo <= beta <= hi < math.inf and 0 <= p <= 1 and p <= q+1e-10 and 0 <= q <= 1,
              k+" invalid contrast")
        check(math.isclose(p,.05,abs_tol=1e-10) or ((p < .05)==(lo>0 or hi<0)),
              k+" CI and P disagree")
        contrasts[i,j] = beta,lo,hi,p,q
    check(set(contrasts) == set(combinations(g,2)), k+" incomplete contrasts")
    for field,idx in (("model2_min_pairwise_p",3),("model2_min_pairwise_fdr",4)):
        check(math.isclose(min(x[idx] for x in contrasts.values()), float(s[field]),
                           abs_tol=1e-12), k+" disagrees with Step 09 "+field)
    baseline = {1:0.0, **{j:contrasts[1,j][0] for j in g[1:]}}
    for (i,j), (beta,lo,hi,p,q) in contrasts.items():
        check(math.isclose(baseline[j]-baseline[i],beta,abs_tol=1e-8),k+" beta mismatch")
    rows = []
    for i,r in zip(g,levels):
        lower, higher, qlower, qhigher = [],[],[],[]
        comparisons = []
        for j in g:
            if i == j:
                continue
            beta,lo,hi,p,q = contrasts[min(i,j),max(i,j)]
            if i < j:
                beta,lo,hi = -beta,-hi,-lo
            comparisons.append(f"G{i}-G{j} {beta:.6g} [{lo:.6g}, {hi:.6g}] q={q:.5g}")
            if hi < 0:
                lower.append(j)
                if q < .05:
                    qlower.append(j)
            if lo > 0:
                higher.append(j)
                if q < .05:
                    qhigher.append(j)
        score, reason = points(lower,higher)
        qscore,_ = points(qlower,qhigher)
        beta,lo,hi,p,q = contrasts.get((1,i),(0,"","","",""))
        rows.append(dict(r,organ=s["organ"],outcome=s["outcome"],model="model2",food_fdr=flag(s[CORE]),
                         beta_vs_G1=beta,ci_low_vs_G1=lo,ci_high_vs_G1=hi,
                         p_vs_G1=p,q_vs_G1=q,
                         lower_gap_than="|".join("G"+str(j) for j in lower),
                         higher_gap_than="|".join("G"+str(j) for j in higher),
                         all_contrasts_current_minus_other=" | ".join(comparisons),
                         reason=reason,draft_points=score,pair_fdr_points=qscore))
    codes = [r["draft_points"] for r in rows]
    pattern = pattern_of(codes)
    notes = []
    if "" in codes:
        notes.append("有未决等级")
    if "不连续" in pattern:
        notes.append("复核分段")
    if k in {"fg_wine_servings_day","fg_beer_servings_day","fg_liquor_servings_day"}:
        notes.append("酒类单独复核")
    if not any(v[4]<.05 for v in contrasts.values()):
        notes.append("无两两比较通过FDR")
    for row in rows:
        row["review_notes"] = "；".join(notes)
    summary = dict(food_group=s["food_group"], food_group_variable=k, n=n,
                   food_fdr=flag(s[CORE]),rcs_nonlinear_p=s["model2_rcs_nonlinear_p"],
                   grade_points=display(codes), pair_fdr_points=display([r["pair_fdr_points"] for r in rows]),
                   review_notes="；".join(notes),
                   pattern=pattern, unresolved=codes.count(""),
                   n_ci_excludes_zero=sum(v[2]<0 or v[1]>0 for v in contrasts.values()),
                   n_pair_fdr=sum(v[4]<.05 for v in contrasts.values()))
    return rows,summary,contrasts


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


# Frozen Step 09 run tags, signature size and FDR-supported subset.
RUNS = {
    'adipose': ('20260910',9,5), 'pancreas': ('20260912',10,8),
    'kidney': ('20260913',9,4), 'intestine': ('20260914',9,4),
    'muscle': ('20260914',8,3), 'artery': ('20260915',8,7),
    'immune': ('20260915',9,1),
}
ALCOHOL = {'fg_'+k+'_servings_day' for k in ('beer','wine','liquor')}
ROOT = Path(f'{Path.home()}/MAOD/outputs')
ALT = ['organ','outcome',KEY,'food_group','code','edits','n_one','support','reverse',
       'fdr_support','compatible']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def process_food(s,levels,pairs,t):
    base = {k:s[k] for k in ('organ','outcome',KEY,'food_group')}
    base['model']='model2'
    k=s[KEY]
    check(all(r['food_group']==s['food_group'] for r in levels+pairs),k+' name mismatch')
    a,overview,contrasts=analyze(s,levels,pairs)
    t['10a/foods'].append(s)
    t['10a/grades'].extend(a)
    t['10a/review'].append({**base,**overview})
    edges=set()
    strong=set()
    for r in pairs:
        i,j=int(r['reference_grade']),int(r['comparison_grade'])
        b,lo,hi,p,q=contrasts[i,j]
        edge=(j,i) if hi<0 else (i,j) if lo>0 else None
        if edge:
            edges.add(edge)
            if q<.05:
                strong.add(edge)
        t['10a/pairs'].append(dict(r,lower_gap_grade='G'+str(edge[0]) if edge else '',
                                  higher_gap_grade='G'+str(edge[1]) if edge else ''))

    beta=[float(r['beta_vs_G1']) for r in a]
    n=len(a)
    result=classify(beta,edges)
    kind=result['candidate_class']
    fdr_class=classify(beta,strong)['candidate_class']
    rp=optional(s['model2_rcs_nonlinear_p'])
    rq=optional(s['model2_rcs_nonlinear_fdr'])
    check((rp is None)==(rq is None),k+' incomplete RCS metadata')
    check(flag(s[CORE])==(bool(strong) or (rq is not None and rq<.05)),k+' FDR mismatch')
    alcohol=k in ALCOHOL
    notes=[result['flags']]
    if alcohol:
        notes.append('酒类排除')
    if rp is None:
        notes.append('RCS不可用')
    elif rp<.05:
        notes.append('复核RCS非线性形态')
    if not strong:
        notes.append('无两两比较通过FDR')
    result['flags']='；'.join(filter(None,notes))
    cls=dict(base,**result,n=overview['n'],n_grades=n,n_pairs=len(pairs),n_ci=len(edges),
             n_pair_fdr=len(strong),food_fdr=flag(s[CORE]),rcs_p=rp,rcs_q=rq,
             pair_fdr_sensitivity=fdr_class,alcohol=alcohol,betas=' | '.join(map(str,beta)))
    t['10b/classes'].append(cls)
    refs=[result[x+'_beta_grade'] for x in ('min','max')]
    best,worst=[None if '|' in x else int(x[1:]) for x in refs]
    draft=[]
    for i,r in enumerate(a,1):
        row={x:v for x,v in r.items() if x not in ('draft_points','pair_fdr_points','reason','review_notes')}
        row.update(result)
        vs={}
        for side,j in [('min',best),('max',worst)]:
            vals=contrast(contrasts,i,j) if j else ('',)*5
            vs[side]=vals
            for field,v in zip(('beta','ci_low','ci_high','p','q'),vals):
                row[field+'_vs_'+side]=v
        t['10b/dual_reference'].append(row)
        score,why=assign(kind,i,n,best,worst,vs)
        draft.append(dict(row,draft_point=score,point_reason=why))
    raw=''.join(str(r['draft_point']) if r['draft_point']!='' else '?' for r in draft)
    flags=[]
    if '?' in raw:
        flags.append('等级待定')
    if alcohol:
        flags.append('酒类排除')
    if (kind=='Adequacy' and worst!=1) or (kind=='Restriction' and worst!=n):
        flags.append('单一最高β赋零与分类方向冲突')
    if kind=='Moderation' and worst not in (1,n):
        flags.append('最高β位于内部')
    if best is None or worst is None:
        flags.append('并列参照')
        p=q=None
    else:
        _,lo,hi,p,q=contrast(contrasts,best,worst)
        if lo<=0<=hi:
            flags.append('极值比较CI含零')
    status='暂缓' if flags else '待确认草案'
    if kind!='Unresolved' and fdr_class!=kind:
        flags.append('仅名义分类，FDR未复现')
    review='；'.join(flags)
    c=dict(cls,grade_order=' '.join(raw),status=status,review=review,extreme_p=p,extreme_q=q)
    t['10c/score_review'].append(c)
    draft=[dict(r,status=status,review=review) for r in draft]
    t['10c/grade_draft'].extend(draft)

    valid=[]
    for code in options(kind,raw,best,worst):
        support,reverse=compare(code,edges)
        edits=sum(x!=y for x,y in zip(code,raw))
        ok=bool(support and not reverse)
        t['10d/alternatives'].append(dict(organ=s['organ'],outcome=s['outcome'],food_group_variable=k,
            food_group=s['food_group'],code=' '.join(code),edits=edits,
            n_one=sum(int(r['n']) for r,x in zip(a,code) if x=='1'),support=support,reverse=reverse,
            fdr_support=compare(code,strong)[0],compatible=ok))
        if ok:
            valid.append((edits,code))
    valid.sort()
    unique=bool(valid) and (len(valid)==1 or valid[0][0]<valid[1][0])
    code=valid[0][1] if unique else '?'*n
    changed=labels([i for i,(x,y) in enumerate(zip(raw,code),1) if y!='?' and x!=y])
    broken=kind=='Moderation' and unique and '0' in code.strip('0')
    if alcohol:
        action='排除酒类'
    elif kind=='Unresolved':
        action='排除未分类'
    elif not unique or broken:
        action='待定，复核分段'
    elif changed:
        action='方向修正，复核'
    elif status=='暂缓':
        action='保留暂缓'
    else:
        action='保留草案'
    candidate=not alcohol and kind!='Unresolved' and unique and not broken
    count=sum(int(r['n']) for r,x in zip(a,code) if x=='1') if unique else None
    t['10d/rules'].append(dict(c,proposal=' '.join(code),changed_grades=changed,action=action,
        alternatives=' / '.join(' '.join(v) for _,v in valid),proposed_n_one=count,
        review_candidate=candidate,decision='excluded' if alcohol or kind=='Unresolved' else 'pending'))
    for r,x in zip(draft,code):
        t['10d/grades'].append(dict(r,proposal_point=x if x!='?' else '',action=action,
                                     review_candidate=candidate))


def process_organ(root,organ,signature):
    date,num,robust=RUNS[organ]
    src=root/(organ+'_paper_v2_'+date)/'03_food_wide_association_mi_scheme_c_v2'
    files=[src/name for name in ('step03_food_wide_association_mi_summary.json',
                                 'food_group_level_definitions.csv','food_wide_pairwise_rubin_pooled.csv')]
    meta=json.loads(files[0].read_text(encoding='utf-8-sig'))
    y=organ+'_z_age_gap'
    check([meta[k] for k in ('organ','outcome','n_imputations','n_participants','n_food_groups')]
          ==[organ,y,5,18448,34],'Step 03 metadata')
    selected=[r for r in signature if r['organ']==organ]
    check(len(selected)==len({r[KEY] for r in selected})==num and
          sum(flag(r[CORE]) for r in selected)==robust and all(flag(r['selected_for_organ_signature'])
          for r in selected),'Step 09 signature count, FDR or selection mismatch')
    levels=read(files[1])
    pairs=[r for r in read(files[2]) if r['model']=='model2']
    check(len({r[KEY] for r in levels})==34 and {r[KEY] for r in levels}=={r[KEY] for r in pairs},
          'Step 03 incomplete food sets')
    check(all(r['organ']==organ and r['outcome']==y for r in selected+levels+pairs),'Organ/outcome mismatch')
    t={name:[] for name in ('10a/foods','10a/grades','10a/review','10a/pairs','10b/classes',
           '10b/dual_reference','10c/score_review','10c/grade_draft','10d/alternatives','10d/rules','10d/grades')}
    for s in selected:
        try:
            process_food(s,[r for r in levels if r[KEY]==s[KEY]],[r for r in pairs if r[KEY]==s[KEY]],t)
        except Exception as exc:
            raise ValueError(s[KEY]+': '+str(exc)) from exc
    rows=t['10d/rules']
    sizes=Counter(r['candidate_class'] for r in rows)
    ngrades=len(t['10a/grades'])
    check(all(len(t[name])==ngrades for name in ('10b/dual_reference','10c/grade_draft','10d/grades')),
          'Grade row loss')
    check(len(rows)==num and len(t['10a/pairs'])==sum(r['n_grades']*(r['n_grades']-1)//2 for r in rows),
          'Unexpected row count')
    counts=dict(organ=organ,foods=num,food_fdr=robust,grades=ngrades,pairs=len(t['10a/pairs']),
                **{k:sizes[k] for k in ('Adequacy','Moderation','Restriction','Unresolved')},
                alcohol=sum(r['alcohol'] for r in rows),changed=sum(bool(r['changed_grades']) for r in rows),
                excluded=sum(r['decision']=='excluded' for r in rows),
                review_candidates=sum(r['review_candidate'] for r in rows),
                pending_no_window=sum(r['decision']=='pending' and not r['review_candidate'] for r in rows))
    check(counts['review_candidates']+counts['excluded']+counts['pending_no_window']==num,'Disposition mismatch')
    return t,counts,{str(f):digest(f) for f in files}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--signature',type=Path)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--organs',nargs='+',choices=list(RUNS),default=list(RUNS))
    args=ap.parse_args()
    check(len(set(args.organs))==len(args.organs),'Duplicate organ')
    sig=args.signature or args.root/'multi_organ_summary_20261212'/'multi_organ_signature_foods.csv'
    dst=args.output_dir or args.root/'multi_organ_10abcd_review_v1'
    check(not dst.exists(),'Existing results preserved. Use --output-dir with a new directory: '+str(dst))
    signature=read(sig)
    inputs={str(sig):digest(sig)}
    counts=[]; rules=[]; grades=[]; errors=[]
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as temp:
        work=Path(temp)/'review'
        work.mkdir()
        for organ in args.organs:
            try:
                tables,stats,hashes=process_organ(args.root,organ,signature)
                for name,rows in tables.items():
                    path=work/organ/(name+'.csv')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if rows:
                        write(path,rows)
                    else:
                        check(name=='10d/alternatives','Unexpected empty table: '+name)
                        with path.open('w',encoding='utf-8-sig',newline='') as f:
                            csv.writer(f).writerow(ALT)
                counts.append(stats)
                rules.extend(tables['10d/rules'])
                grades.extend(tables['10d/grades'])
                inputs.update(hashes)
                print('[PASS]',json.dumps(stats),flush=True)
            except Exception as exc:
                errors.append(organ+': '+str(exc))
                print('[FAIL]',errors[-1],flush=True)
        check(not errors,'Batch not published. '+' | '.join(errors))
        check(len(rules)==sum(RUNS[o][1] for o in args.organs),'Batch count mismatch')
        write(work/'organ_counts.csv',counts)
        write(work/'all_food_review.csv',rules)
        write(work/'all_grade_evidence.csv',grades)
        with (work/'review.tsv').open('w',encoding='utf-8',newline='') as fp:
            fields=['organ','food_group','candidate_class','min_beta_grade','max_beta_grade',
                    'food_fdr','grade_order','proposal','action','review_candidate']
            writer=csv.DictWriter(fp,fieldnames=fields,delimiter='\t',extrasaction='ignore',lineterminator='\n')
            writer.writeheader()
            writer.writerows(rules)
        report=dict(organs=args.organs,counts=counts,food_organ_rows=len(rules),grade_rows=len(grades),
            inputs_sha256=inputs,script_sha256=digest(Path(__file__)),
            methods='MAOD adaptation of MODERN. Nominal Model 2 CI edges, FDR and RCS annotation. No participant-level scores.',
            policy='Exclude alcohol and unresolved classes. Tied extrema, unresolved windows and non-contiguous moderation require review. Proposals are not approved.')
        (work/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        work.rename(dst)
    print('Output:',dst)
    print('Step 10a-10d PASSED.',len(counts),'organs,',len(rules),'food-organ rows. Review only.')


if __name__=='__main__':
    main()
