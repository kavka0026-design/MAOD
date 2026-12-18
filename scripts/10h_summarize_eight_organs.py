#!/usr/bin/env python3
"""Summarize MAOD Step 10g aggregate estimates. No individual inputs."""
import argparse, hashlib, json
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np

PLAN={'liver':(7,'0-2 3 4 5-7'),'adipose':(5,'0-1 2 3 4-5'),
      'pancreas':(7,'0-3 4 5 6-7'),'kidney':(6,'0-2 3 4 5-6'),
      'intestine':(6,'0-2 3 4 5-6'),'muscle':(1,'0 1'),
      'artery':(5,'0-1 2 3 4-5'),'immune':(5,'0-1 2 3 4-5')}

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def summarize(t):
    rows=[]
    for o,(k,groups) in PLAN.items():
        u=t[t.organ==o].set_index('term')
        binary=o=='muscle'
        g=groups.split()
        expected=['1_vs_0'] if binary else ['per_point','per_SD']+[v+'_vs_'+g[0] for v in g[1:]]+['per_group_median_point','nonlinear_1df']
        n=18302 if o in ('adipose','intestine') else 18448
        check(u.index.is_unique and set(u.index)==set(expected) and u.n.eq(n).all(),o+' terms/n')
        check(np.isfinite(u[['beta','ci_low','ci_high','p_value']]).all().all() and
              (u.ci_low<=u.beta).all() and (u.beta<=u.ci_high).all() and u.p_value.between(0,1).all(),o+' estimates')
        main=expected[0]
        row=dict(organ=o,role='single_component' if binary else 'exploratory_composite' if o=='immune' else 'primary_composite',
                 n=n,components=k,main_term=main)
        terms={'main':main}
        if not binary:
            terms.update(per_SD='per_SD',high_low=expected[4])
            row.update(high_low_contrast=expected[4],p_trend=u.loc[expected[5],'p_value'],p_nonlinear=u.loc[expected[6],'p_value'])
        for prefix,term in terms.items():
            for col in ['beta','ci_low','ci_high','p_value']:
                row[prefix+'_'+col]=u.loc[term,col]
        rows.append(row)
    result=pd.DataFrame(rows)
    for col in ['main_p_value','p_nonlinear']:
        a=result[col].dropna().sort_values()
        adj=(a*len(a)/np.arange(1,len(a)+1)).clip(upper=1)
        result[col+'_BH']=adj.iloc[::-1].cummin()
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(f'{Path.home()}/MAOD/outputs'))
    root=p.parse_args().root
    dst=root/'eight_organ_10h_summary_v1'
    check(not dst.exists(),'Output exists: '+str(dst))
    liver=root/'liver_paper_v2_20260906/10g_liver_association'
    other=root/'multi_organ_10g_association_v1'
    audit=json.loads((other/'audit.json').read_text())
    tables=[]; hashes={}
    for a,b in [('pooled.csv','all_pooled.csv'),('groups.csv','all_groups.csv')]:
        for path in (liver/a,other/b):
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        check(hashes[str(other/b)]==audit['outputs_sha256'][b],b+' changed')
        x=pd.read_csv(liver/a).assign(organ='liver',outcome='liver_z_age_gap',score='MAOD_liver_primary',role='primary_composite')
        y=pd.read_csv(other/b)
        check(set(y.organ)==set(PLAN)-{'liver'},b+' organs')
        tables.append(pd.concat([x,y],ignore_index=True))
    t,g=tables
    check(t.m.eq(5).all() and set(t.model)=={'model1','model2'},'Models or imputation count')
    for o,(k,labels) in PLAN.items():
        a=g[g.organ==o]
        check(set(a.group.astype(str))==set(labels.split()) and len(a)==len(labels.split()),o+' groups')
        for df in (t[t.organ==o],a):
            check(df.outcome.eq(o+'_z_age_gap').all() and df.score.eq('MAOD_muscle_low_fat_dairy_indicator' if o=='muscle' else 'MAOD_'+o+'_primary').all(),o+' identity')
        for model in ['model1','model2']:
            u=t[(t.organ==o)&(t.model==model)]
            check(len(u)==(1 if k==1 else 7+k) and u.n.eq(a.n.sum()).all() and not u.duplicated(['analysis','term']).any(),o+' rows')
    core=t[(t.analysis!='rcs')|(t.term=='nonlinear_1df')]
    with TemporaryDirectory(dir=root) as tmp:
        stage=Path(tmp)/'result';stage.mkdir()
        for model in ['model1','model2']:
            s=summarize(core[core.model==model])
            s.to_csv(stage/(model+'_summary.csv'),index=False)
        for name,df in [('pooled',t),('groups',g),('key_estimates',core)]:
            df.to_csv(stage/(name+'.csv'),index=False)
        (stage/'audit.json').write_text(json.dumps(dict(inputs_sha256=hashes,rows=len(t),
            note='Development cohort. Exploratory BH per model separately for eight main contrasts and seven nonlinearity tests. No correction for score development.'),indent=2))
        stage.rename(dst)
    print(s[['organ','main_term','n','main_beta','main_p_value','p_nonlinear_BH']].to_string(index=False))
    print('Step 10h PASSED.',dst)

if __name__=='__main__':
    main()
