#!/usr/bin/env python3
"""Development-cohort associations only. Reuse Step 03 scalar Rubin pooling and covariate coding."""
from tempfile import TemporaryDirectory
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


MODEL1 = [
    "total_energy_kcal_day", "age_at_recruitment", "sex",
    "ethnicity_broad", "townsend_deprivation_index", "education_years",
    "smoking_status", "physical_activity_met_min_week", "bmi",
]
MODEL2_EXTRA = [
    "hypertension_history", "diabetes_history",
    "cerebrovascular_disease_history",
    "other_cardiovascular_disease_history",
]
CATEGORICAL = {"sex", "ethnicity_broad", "smoking_status"}


def rubin(q, u):
    q = np.asarray(q, float)
    u = np.asarray(u, float)
    good = np.isfinite(q) & np.isfinite(u) & (u >= 0)
    q, u = q[good], u[good]
    m = len(q)
    if m == 0:
        return dict(m=0, beta=np.nan, se=np.nan, df=np.nan, statistic=np.nan,
                    p_value=np.nan, ci_low=np.nan, ci_high=np.nan,
                    within_variance=np.nan, between_variance=np.nan,
                    total_variance=np.nan, fraction_missing_information=np.nan)
    qbar = float(q.mean())
    ubar = float(u.mean())
    b = float(q.var(ddof=1)) if m > 1 else 0.0
    total = ubar + (1.0 + 1.0 / m) * b
    se = math.sqrt(max(total, 0.0))
    if b > 0 and ubar > 0 and m > 1:
        r = (1.0 + 1.0 / m) * b / ubar
        df = float((m - 1) * (1.0 + 1.0 / r) ** 2)
    else:
        df = np.inf
    statistic = qbar / se if se > 0 else np.nan
    if np.isfinite(statistic):
        if np.isfinite(df):
            pval = float(2 * stats.t.sf(abs(statistic), df))
            crit = float(stats.t.ppf(0.975, df))
        else:
            pval = float(2 * stats.norm.sf(abs(statistic)))
            crit = float(stats.norm.ppf(0.975))
    else:
        pval, crit = np.nan, np.nan
    fmi = ((1.0 + 1.0 / m) * b / total) if total > 0 else 0.0
    return dict(m=m, beta=qbar, se=se, df=df, statistic=statistic,
                p_value=pval, ci_low=qbar - crit * se, ci_high=qbar + crit * se,
                within_variance=ubar, between_variance=b, total_variance=total,
                fraction_missing_information=fmi)


def category_levels(datasets, columns):
    ans = {}
    for col in columns:
        vals = pd.concat([d[col] for d in datasets], ignore_index=True).dropna().unique()
        ans[col] = sorted(vals.tolist())
    return ans


def covariate_matrix(df, covariates, cat_levels):
    parts = [pd.DataFrame({"intercept": np.ones(len(df))}, index=df.index)]
    for col in covariates:
        if col in cat_levels:
            s = pd.Categorical(df[col], categories=cat_levels[col])
            parts.append(pd.get_dummies(s, prefix=col, drop_first=True, dtype=float)
                         .set_axis(df.index))
        else:
            z = pd.to_numeric(df[col], errors="coerce")
            if z.isna().any():
                raise ValueError(f"missing covariate after MICE: {col}")
            if set(z.unique()).issubset({0, 1}):
                parts.append(z.astype(float).to_frame(col))
            else:
                sd = z.std(ddof=0)
                parts.append(((z - z.mean()) / (sd if sd else 1.0)).to_frame(col))
    return pd.concat(parts, axis=1).to_numpy(float)


ROOT = Path(f'{Path.home()}/MAOD/outputs')
# Step 10f frequencies, first score in each non-reference group.
PLAN = {
    'adipose': ([264,2299,6586,6175,2556,422],[2,3,4]),
    'pancreas': ([18,304,1340,3501,5040,4656,2731,858],[4,5,6]),
    'kidney': ([53,496,1933,4522,5932,4237,1275],[3,4,5]),
    'intestine': ([10,350,1866,5148,6675,3686,567],[3,4,5]),
    'muscle': ([11069,7379],[1]),
    'artery': ([365,2323,6624,6105,2765,266],[2,3,4]),
    'immune': ([174,1640,4552,5732,4478,1872],[2,3,4])
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p, data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def analyze(o, rules, scores, wide, stage):
    counts,bins=PLAN[o]
    Y=o+'_z_age_gap'
    binary=o=='muscle'
    SCORE='MAOD_muscle_low_fat_dairy_indicator' if binary else 'MAOD_'+o+'_primary'
    role={'muscle':'single_component','immune':'exploratory_composite'}.get(o,'primary_composite')
    spec=read(rules/o/'rules.json')
    base=read(rules/o/'audit.json')['inputs']['base']
    prev=read(scores/o/'audit.json')
    check([spec[k] for k in ('organ','outcome','score','role','score_range')]==
          [o,Y,SCORE,role,[0,len(counts)-1]] and prev['rules_sha256']==digest(rules/o/'rules.json'),
          'Score identity or rules changed')
    raw=wide[SCORE].to_numpy(float)
    keep=np.isfinite(raw)
    x=raw[keep]
    N=len(x)
    check(not np.isinf(raw).any() and np.isin(x,range(len(counts))).all() and
          np.bincount(x.astype(int)).tolist()==counts and N==prev['n_complete'], 'Score distribution')
    comps={c['food_group_variable']:c for c in spec['components']}
    check(len(comps)==len(counts)-1,'Component count')
    fixed=[Y]+list(comps)
    cols=['eid']+fixed+MODEL1+MODEL2_EXTRA
    ds=[]
    hashes={}
    for i in range(1,6):
        path=Path(base['path']).parent/f'{o}_modeling_table_imputed_{i:02d}.csv.gz'
        hashes[str(path)]=digest(path)
        if i==1:
            check(hashes[str(path)]==base['sha256']==prev['base_sha256'],'Base changed')
        d=pd.read_csv(path,usecols=cols,low_memory=False,dtype={'eid':str}).set_index('eid')
        check(len(d)==d.index.nunique()==len(wide) and d.index.isin(wide.index).all(),f'eid mismatch {i}')
        d=d.reindex(wide.index)
        check(np.isfinite(d[Y]).all() and not d[MODEL1+MODEL2_EXTRA].isna().any().any(),f'Missing inputs {i}')
        if i==1:
            original=d[fixed].copy()
            total=np.zeros(len(d))
            for k,c in comps.items():
                v=d[k].to_numpy(float)
                valid=~np.isnan(v)
                check(np.isfinite(v[valid]).all() and (v[valid]>=0).all(),k)
                total[~valid]=np.nan
                total[valid]+=np.asarray(c['grade_points'])[np.searchsorted(c['cuts'],v[valid],side='left')]
            check(np.array_equal(total,raw,equal_nan=True),'Reconstructed scores disagree')
        else:
            check(d[fixed].equals(original),f'Outcome or food changed {i}')
        ds.append(d.loc[keep].reset_index(drop=True))
    y=ds[0][Y].to_numpy(float)
    sd=x.std(ddof=1)
    group=np.digitize(x,bins)
    edges=[0]+bins+[len(counts)]
    labels=[str(a) if b==a+1 else f'{a}-{b-1}' for a,b in zip(edges,edges[1:])]
    med=np.array([np.median(x[group==j]) for j in range(len(labels))])
    knots=[]
    ref=0
    if binary:
        designs=[('binary',x[:,None])]
    else:
        knots=np.quantile(x,[.1,.5,.9]).tolist()
        a1,a2,a3=knots
        check(a1<a2<a3,'Repeated spline knots')
        ref=int(a2)
        def spline(t):
            plus=lambda k:np.maximum(t-k,0.)**3
            return ((plus(a1)-plus(a3))/(a3-a1)-(plus(a2)-plus(a3))/(a3-a2))/(a3-a1)
        designs=[('continuous',x[:,None]),('group',np.eye(4)[group,1:]),
                 ('trend',med[group,None]),('rcs',np.column_stack([x,spline(x)]))]
    levels = category_levels(ds,CATEGORICAL)
    models = {'model1':MODEL1,'model2':MODEL1+MODEL2_EXTRA}
    estimates = []
    for model,covs in models.items():
        for imp,d in enumerate(ds,1):
            z = covariate_matrix(d,covs,levels)
            check(np.isfinite(z).all(),'Invalid covariates')
            # Project out the covariates once per imputation. OLS residual df uses full design rank.
            u,s,_ = np.linalg.svd(z,full_matrices=False)
            rank = int((s>s.max()*max(z.shape)*np.finfo(float).eps).sum())
            u = u[:,:rank]
            yr = y-u@(u.T@y)
            for kind,matrix in designs:
                w = matrix-u@(u.T@matrix)
                check(np.linalg.matrix_rank(w)==w.shape[1],kind+' not estimable')
                b = np.linalg.lstsq(w,yr,rcond=None)[0]
                resid = yr-w@b
                cov = np.linalg.inv(w.T@w)*(resid@resid)/(N-rank-len(b))
                if kind=='binary':
                    contrasts = [('1_vs_0',[1.])]
                elif kind=='continuous':
                    contrasts = [('per_point',[1.]),('per_SD',[sd])]
                elif kind=='group':
                    contrasts = [(label+'_vs_'+labels[0],row) for label,row in zip(labels[1:],np.eye(3))]
                elif kind=='trend':
                    contrasts = [('per_group_median_point',[1.])]
                else:
                    contrasts = [('nonlinear_1df',[0.,1.])]+[
                        (f'{i}_vs_{ref}',[i-ref,spline(i)-spline(ref)]) for i in range(len(counts)) if i!=ref]
                for term,c in contrasts:
                    estimates.append(dict(model=model,imputation=imp,analysis=kind,term=term,n=N,
                                          beta=float(c@b),variance=float(c@cov@c)))
    fits = pd.DataFrame(estimates)
    pooled = []
    for (model,kind,term),g in fits.groupby(['model','analysis','term'],sort=False):
        r = rubin(g.beta,g.variance)
        check(r['m']==5 and np.isfinite([r[k] for k in ['beta','se','ci_low','ci_high','p_value']]).all(),
              'Pooling failed '+term)
        pooled.append(dict(model=model,analysis=kind,term=term,n=N,**r))
    table = pd.DataFrame(pooled)
    expected=2 if binary else 2*(7+len(counts)-1)
    check(len(fits)==5*expected and len(table)==expected,'Estimate count')
    if not binary:
        for model in models:
            t=table[(table.model==model)&(table.analysis=='continuous')].set_index('term')
            for field in ['beta','se']:
                check(np.isclose(t.loc['per_SD',field],sd*t.loc['per_point',field]),'Scale mismatch')
    summary=pd.DataFrame(dict(g=group,score=x,gap=y)).groupby('g').agg(
        n=('score','size'),median_score=('score','median'),unadjusted_mean_gap=('gap','mean'),
        unadjusted_sd_gap=('gap','std')).reset_index(drop=True)
    summary.insert(0,'group',labels)
    check(summary.n.tolist()==[sum(counts[a:b]) for a,b in zip(edges,edges[1:])],'Group counts')
    meta=dict(organ=o,outcome=Y,score=SCORE,role=role)
    for df in (fits,table,summary):
        for key,val in reversed(list(meta.items())):
            df.insert(0,key,val)
    dest=stage/o
    dest.mkdir()
    for name,df in [('per_imputation',fits),('pooled',table),('groups',summary)]:
        df.to_csv(dest/(name+'.csv'),index=False)
    save(dest/'audit.json',dict(**meta,n=N,n_missing=len(wide)-N,imputations=5,models=models,
        score_sd=sd,knots=knots,reference_score=ref,groups=labels,group_medians=med.tolist(),
        primary='model2 1_vs_0' if binary else 'model2 per_point',input_sha256=hashes,
        rules_sha256=prev['rules_sha256'],note='Development cohort only. Nominal inference after selection.'))
    return table,summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--output-dir',type=Path)
    args=ap.parse_args()
    rules=args.root/'multi_organ_10e_rules_v1'
    scores=args.root/'multi_organ_10f_scores_v1'
    dst=args.output_dir or args.root/'multi_organ_10g_association_v1'
    check(not dst.exists(),'Existing results preserved: '+str(dst))
    f=read(scores/'audit.json')
    check(f['rules_audit_sha256']==digest(rules/'audit.json'),'Rules audit changed')
    for src in [rules,scores]:
        for name,h in read(src/'audit.json')['outputs_sha256'].items():
            check(digest(src/name)==h,'Changed file: '+str(src/name))
    wide=pd.read_csv(scores/'seven_organ_scores.csv.gz',dtype={'eid':str}).set_index('eid')
    check(len(wide)==wide.index.nunique()==18448 and len(wide.dropna())==18302,'Cohort mismatch')
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'result'
        stage.mkdir()
        results,groups=[],[]
        for organ in PLAN:
            try:
                t,g=analyze(organ,rules,scores,wide,stage)
            except Exception as exc:
                raise ValueError(f'{organ}: {exc}') from exc
            results.append(t)
            groups.append(g)
            print('[PASS]',organ,int(g.n.sum()),'participants',len(t),'pooled estimates',flush=True)
        pooled=pd.concat(results,ignore_index=True)
        primary=pooled[(pooled.model=='model2') & pooled.term.isin(['per_point','1_vs_0'])]
        check(len(primary)==primary.organ.nunique()==7,'Main results')
        pooled.to_csv(stage/'all_pooled.csv',index=False)
        pd.concat(groups,ignore_index=True).to_csv(stage/'all_groups.csv',index=False)
        primary.to_csv(stage/'model2_main.csv',index=False)
        save(stage/'audit.json',dict(script_sha256=digest(Path(__file__)),scores_audit_sha256=digest(scores/'audit.json'),
             n_pooled=len(pooled),n_organs=7,interpretation='Development cohort only. Nominal P and CI. No independent validation.',
             outputs_sha256={str(p.relative_to(stage)):digest(p) for p in stage.rglob('*') if p.is_file()}))
        check(not dst.exists(),'Output appeared during run')
        stage.rename(dst)
    print(primary[['organ','term','n','beta','ci_low','ci_high','p_value']].to_string(index=False))
    print('Step 10g PASSED. Development cohort only.',dst)


if __name__=='__main__':
    main()
