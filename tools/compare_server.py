"""Run on Mac with Python 3.9+. Send only the audit program and script hashes over SSH."""
import argparse, csv, hashlib, json, os, subprocess, sys, tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def expected():
    for o,date in zip('liver adipose pancreas kidney intestine muscle artery immune'.split(),
                       '06 10 12 13 14 14 15 15'.split()):
        run=o+'_paper_v2_202609'+date+'/'
        for i in range(1,6):
            yield run+f'02c_{o}_modeling_tables_primary_m5/{o}_modeling_table_imputed_{i:02d}.csv.gz'
        yield run+'03_food_wide_association_mi_scheme_c_v2/food_wide_model2_candidates.csv'
        yield run+'04_spearman_hierarchical_scheme_c/modeling_spearman_selected_food_groups.csv'
        yield run+'05_residualize_lightgbm_rank_mi/lightgbm_feature_importance_mi_averaged.csv'
        yield run+'07_shap_three_tree_models_mi'+('_metadata_v2' if o=='liver' else '')+'/shap_three_model_vote.csv'
        if o=='liver':
            for p in ('10e_liver_primary_rules/liver_primary_rules.json','10f_liver_primary_score/liver_primary_scores.csv.gz','10g_liver_association/pooled.csv'):
                yield run+p
        else:
            for folder,suffix in [('multi_organ_10abcd_review_v1','10d/rules.csv'),('multi_organ_10e_rules_v1','rules.json'),('multi_organ_10f_scores_v1','scores.csv.gz'),('multi_organ_10g_association_v1','pooled.csv')]:
                yield f'{folder}/{o}/{suffix}'
    for p in ('multi_organ_summary_20261212/multi_organ_signature_foods.csv','multi_organ_10abcd_review_v1/all_food_review.csv','multi_organ_10e_rules_v1/all_components.csv','multi_organ_10f_scores_v1/seven_organ_scores.csv.gz','multi_organ_10g_association_v1/all_pooled.csv'):
        yield p
    for name in ('audit.json','groups.csv','key_estimates.csv','model1_summary.csv','model2_summary.csv','pooled.csv'):
        yield 'eight_organ_10h_summary_v1/'+name

def scan(project,ref):
    work=project/'work'
    active=work/'maod_paper_v2_scripts'
    out=project/'outputs'
    for path in (work,active,out):
        if not path.is_dir() or path.is_symlink():
            raise SystemExit('Check directory: '+str(path))
    dest=project/'inventory'
    dest.mkdir(mode=0o700,exist_ok=True)
    target=Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=dest))
    def report(name,header,rows):
        with (target/name).open('x',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f); w.writerow(header.split()); w.writerows(rows)
    errors=[]
    def walk(root):
        def fail(e):
            errors.append((e.filename,e.strerror))
        for top,ds,fs in os.walk(root,onerror=fail,followlinks=False):
            for d in ds[:]:
                p=Path(top)/d
                if p.is_symlink() or d in {'.git','__pycache__','.venv','venv'}:
                    ds.remove(d)
                    errors.append((str(p),'skipped directory'))
            for file in sorted(fs):
                p=Path(top)/file
                if p.is_symlink() or not p.is_file():
                    errors.append((str(p),'skipped link or special file'))
                    continue
                yield p
    scripts={}
    for p in walk(work):
        if p.suffix.lower() in {'.py','.r','.sh','.bash','.ipynb','.rmd','.qmd','.pl'}:
            try:
                scripts[p.relative_to(work).as_posix()]=digest(p)
            except OSError as e:
                errors.append((str(p),e.strerror))
    report('server_scripts.csv','relative_to_work sha256',sorted(scripts.items()))
    local={k.split('/',1)[1]:v for k,v in scripts.items() if k.startswith(active.name+'/')}
    rows=[]; used=set()
    for path,item in sorted(ref['files'].items()):
        name=Path(path).name
        names={name}
        if name=='03_food_wide_association_mi.py':
            names.add('03_food_wide_association_mi_multi_organ.py')
        hits=[k for k,h in local.items() if Path(k).name in names or h in (item['git'],item.get('old'))]
        if not hits:
            rows.append((path,'','missing',item['git'],''))
        for k in hits:
            h=local[k];used.add(k)
            state='exact' if h==item['git'] else item['change'] if h==item.get('old') else 'different'
            rows.append((path,k,state,item['git'],h))
    for k in sorted(set(local)-used):
        rows.append(('',k,'server_only','',local[k]))
    report('comparison.csv','github server status github_sha256 server_sha256',rows)
    totals=defaultdict(lambda:[0,0,0])
    need=set(expected());seen={}
    with (target/'outputs.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['relative_path','bytes','mtime_unix'])
        for p in walk(out):
            try:
                s=p.stat()
            except OSError as e:
                errors.append((str(p),e.strerror));continue
            k=p.relative_to(out).as_posix()
            w.writerow([k,s.st_size,int(s.st_mtime)])
            v=totals[k.split('/')[0] if '/' in k else '.']
            v[0]+=1;v[1]+=s.st_size;v[2]+=int(s.st_size==0)
            if k in need:seen[k]=s.st_size
    report('output_folders.csv','folder files bytes empty_files',[(k,*v) for k,v in sorted(totals.items())])
    milestones=[(k,'missing' if k not in seen else 'empty' if not seen[k] else 'present') for k in sorted(need)]
    report('milestones.csv','path status',milestones)
    report('exceptions.csv','path reason',errors)
    (target/'reference.json').write_text(json.dumps(ref,indent=2))
    print('GitHub main:',ref['commit'])
    print('Server scripts in work:',len(scripts),'in active tree:',len(local))
    print('Comparison rows:',dict(Counter(r[2] for r in rows)))
    for path,k,state,_,_ in rows:
        if state!='exact' or Path(path).name!=Path(k).name:
            print(state,path,'=>',k)
    print('Outputs:',sum(v[0] for v in totals.values()),'files,',sum(v[1] for v in totals.values()),'bytes')
    print('Key outputs:',dict(Counter(x for _,x in milestones)),'Skipped/errors:',len(errors))
    for k,status in milestones:
        if status!='present':print(status,k)
    print('Reports on server:',target)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--originals',type=Path)
    ap.add_argument('--export',type=Path,help='Write standalone checker instead of SSH')
    ap.add_argument('--jump')
    ap.add_argument('--host')
    args=ap.parse_args()
    repo=Path(__file__).resolve().parents[1]
    def git(*a):return subprocess.check_output(['git','-C',str(repo),*a])
    commit=git('rev-parse','origin/main').decode().strip()
    ref={'commit':commit,'files':{}}
    for path in git('ls-tree','-r','--name-only',commit,'--','scripts','checks','legacy','tools').decode().splitlines():
        if not path.endswith(('.py','.R','.sh')):continue
        blob=git('show',commit+':'+path)
        item={'git':hashlib.sha256(blob).hexdigest()}
        if args.originals:
            old=args.originals/Path(path).name
            if old.is_file() and old.read_bytes()!=blob:
                item.update(old=digest(old),change='matches_local_original')
        ref['files'][path]=item
    if not ref['files']:raise SystemExit('No reference scripts')
    code=Path(__file__).read_text().split('def main():')[0]+'\nscan(Path.home()/"MAOD",'+repr(ref)+')\n'
    if args.export:
        with args.export.open('x') as f:f.write(code)
        return
    if not args.host:ap.error('--host required')
    cmd=['ssh']+(['-J',args.jump] if args.jump else [])+[args.host,'~/miniconda3/envs/proteomic_age/bin/python -']
    sys.exit(subprocess.run(cmd,input=code.encode()).returncode)

if __name__=='__main__':
    main()
