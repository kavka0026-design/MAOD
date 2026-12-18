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


ROOT = Path(f'{Path.home()}/MAOD/outputs/liver_paper_v2_20260906')
SCORE = 'MAOD_liver_primary'
Y = 'liver_z_age_gap'
COUNTS = [159,1077,3424,5766,5179,2274,517,52]
N = sum(COUNTS)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def load_data(root):
    folder = root/'10f_liver_primary_score'
    audit = json.loads((folder/'audit.json').read_text())
    rules = root/'10e_liver_primary_rules'/'liver_primary_rules.json'
    check(sha256(rules.read_bytes()).hexdigest()==audit['rules_sha256'],'Rules changed since Step 10f')
    spec = json.loads(rules.read_text())
    components = {r['food_group_variable']:r for r in spec['components']}
    check(len(components)==7 and spec['score']==SCORE,'Unexpected rules')
    frame = pd.read_csv(folder/'liver_primary_scores.csv.gz',dtype={'eid':str}).set_index('eid')
    check(len(frame)==frame.index.nunique()==N,'Invalid score ids')
    x = frame[SCORE].to_numpy(float)
    check(np.isin(x,range(8)).all() and np.bincount(x.astype(int)).tolist()==COUNTS,'Score distribution changed')
    check(np.isclose(x.std(ddof=1),audit['sd']) and x.sum()==audit['total_points']==60775,'Score audit')
    cols = ['eid',Y]+MODEL1+MODEL2_EXTRA+list(components)
    datasets = []
    for i in range(1,6):
        path = root/'02c_liver_modeling_tables_primary_m5'/f'liver_modeling_table_imputed_{i:02d}.csv.gz'
        if i==1:
            check(sha256(path.read_bytes()).hexdigest()==audit['base_sha256'],'Base input changed')
        d = pd.read_csv(path,usecols=cols,low_memory=False,dtype={'eid':str}).set_index('eid')
        check(len(d)==d.index.nunique()==N and d.index.isin(frame.index).all(),f'eid mismatch {i}')
        d = d.reindex(frame.index).reset_index(drop=True)
        check(not d.isna().any().any() and np.isfinite(d[Y]).all(),f'Invalid inputs {i}')
        fixed = [Y]+list(components)
        if datasets:
            check(d[fixed].equals(datasets[0][fixed]),f'Non-imputed values changed {i}')
        else:
            total = np.zeros(N)
            for col,r in components.items():
                v = d[col].to_numpy(float)
                check(np.isfinite(v).all() and (v>=0).all(),col)
                pts = np.array(r['grade_points'])[np.searchsorted(r['cuts'],v,side='left')]
                check(np.array_equal(pts,frame['point_'+r['food_group'].replace(' ','_')]),col+' mismatch')
                total += pts
            check(np.array_equal(total,x),'Individual totals disagree')
        datasets.append(d)
    return x,datasets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=ROOT)
    ap.add_argument('--output-dir',type=Path)
    a = ap.parse_args()
    dst = a.output_dir or a.run/'10g_liver_association'
    check(not dst.exists(),'Existing results preserved: '+str(dst))
    x,ds = load_data(a.run)
    y = ds[0][Y].to_numpy(float)
    sd = x.std(ddof=1)
    group = np.digitize(x,[3,4,5])
    labels = ['0-2','3','4','5-7']
    med = np.array([np.median(x[group==i]) for i in range(4)])
    knots = np.quantile(x,[.1,.5,.9])
    check(knots.tolist()==[2,3,5],'Unexpected knots')
    a1,a2,a3 = knots
    def spline(t):
        plus = lambda k: np.maximum(t-k,0.)**3
        return ((plus(a1)-plus(a3))/(a3-a1)-(plus(a2)-plus(a3))/(a3-a2))/(a3-a1)
    designs = [('continuous',x[:,None]),('group',np.eye(4)[group,1:]),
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
                if kind=='continuous':
                    contrasts = [('per_point',[1.]),('per_SD',[sd])]
                elif kind=='group':
                    contrasts = [(label+'_vs_0-2',row) for label,row in zip(labels[1:],np.eye(3))]
                elif kind=='trend':
                    contrasts = [('per_group_median_point',[1.])]
                else:
                    contrasts = [('nonlinear_1df',[0.,1.])]+[
                        (f'{i}_vs_3',[i-3,spline(i)-spline(3)]) for i in range(8) if i!=3]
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
    check(len(fits)==140 and len(table)==28,'Missing estimates')
    for model in models:
        t = table[table.model==model].set_index('term')
        check(np.isclose(t.loc['per_SD','beta'],sd*t.loc['per_point','beta']) and
              np.isclose(t.loc['per_SD','se'],sd*t.loc['per_point','se']),'Scaling mismatch')
    summary = pd.DataFrame({'group':[labels[i] for i in group], 'score':x,'gap':y}).groupby('group').agg(
        n=('score','size'),median_score=('score','median'),unadjusted_mean_gap=('gap','mean'),
        unadjusted_sd_gap=('gap','std')).reset_index()
    check(summary.n.tolist()==[4660,5766,5179,2843],'Group counts')
    report = dict(score=SCORE,outcome=Y,n=N,imputations=5,models=models,score_sd=sd,knots=knots.tolist(),
                  reference_score=3,group_medians=med.tolist(),primary='model2 per_point',
                  note='Exploratory development cohort. Nominal inference conditional on selected rules. No selection correction or external validation.')
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp)/'results'
        stage.mkdir()
        fits.to_csv(stage/'per_imputation.csv',index=False)
        table.to_csv(stage/'pooled.csv',index=False)
        summary.to_csv(stage/'groups.csv',index=False)
        (stage/'audit.json').write_text(json.dumps(report,indent=2))
        stage.rename(dst)
    print(summary.to_string(index=False))
    print(table.loc[(table.analysis!='rcs')|(table.term=='nonlinear_1df'),
                    ['model','term','beta','se','ci_low','ci_high','p_value']].to_string(index=False))
    print('Step 10g PASSED. Development cohort only.',dst)


if __name__=='__main__':
    main()
