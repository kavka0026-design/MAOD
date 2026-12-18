"""Local-only inventory of MAOD outputs and code. Never reads participant data."""
import argparse
import csv
import hashlib
from pathlib import Path

RUNS = dict(liver='20260906', adipose='20260910', pancreas='20260912',
            kidney='20260913', intestine='20260914', muscle='20260914',
            artery='20260915', immune='20260915')
KEYS = ['multi_organ_summary_20261212/multi_organ_signature_foods.csv',
        'multi_organ_10abcd_review_v1/all_food_review.csv',
        'multi_organ_10e_rules_v1/all_components.csv',
        'multi_organ_10f_scores_v1/seven_organ_scores.csv.gz',
        'multi_organ_10g_association_v1/all_pooled.csv',
        'eight_organ_10h_summary_v1/model1_summary.csv',
        'eight_organ_10h_summary_v1/model2_summary.csv']
KEYS += ['liver_paper_v2_20260906/'+x for x in [
    '10e_liver_primary_rules/liver_primary_rules.json',
    '10f_liver_primary_score/liver_primary_scores.csv.gz',
    '10g_liver_association/pooled.csv']]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', type=Path, default=Path.home()/'MAOD')
    a = ap.parse_args()
    out = a.project/'outputs'
    scripts = a.project/'work'/'maod_paper_v2_scripts'
    if not out.is_dir() or not scripts.is_dir():
        ap.error('Expected outputs and work/maod_paper_v2_scripts in project')
    rows = []
    for organ, date in RUNS.items():
        run = f'{organ}_paper_v2_{date}'
        for step in ['02_', '02c_', '03_', '04_', '05_', '07_']:
            paths = sorted(p for p in (out/run).glob(step+'*') if p.is_dir() and not p.is_symlink())
            rows.append((organ, step, 'found' if paths else 'missing',
                         '|'.join(str(p.relative_to(out)) for p in paths)))
    for name in KEYS:
        path = out/name
        ok = path.is_file() and path.stat().st_size > 0
        rows.append(('milestone', 'file', 'found' if ok else 'missing', name))
    for p in sorted(out.iterdir()):
        if p.is_dir() and not p.is_symlink():
            rows.append(('folder', 'top', 'listed', p.name))
    codes = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
             for p in sorted(scripts.iterdir()) if p.suffix in ('.py','.R') and p.is_file() and not p.is_symlink()]
    dest = a.project/'inventory'
    dest.mkdir(mode=0o700,exist_ok=True)
    for file, header, items in [
        ('outputs.csv',['scope','type','status','relative_path'],rows),
        ('server_scripts.csv',['file','sha256'],codes)]:
        with (dest/file).open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(items)
    print('Server scripts:',len(codes),'Missing entries:',sum(r[2]=='missing' for r in rows))
    for r in rows:
        if r[2]=='missing':
            print(*r)
    print('Reports:',dest,'(presence checks only)')


if __name__=='__main__':
    main()
