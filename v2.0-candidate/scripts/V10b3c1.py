"""V10b-3c-1: authenticated aggregate join only. No new classifications or scores."""
import argparse,csv,io,json,hashlib,os,tempfile,math
from collections import Counter
from pathlib import Path
from itertools import combinations

V='v2.0-candidate'
A='84bd948c1dffb8c6dba3944411f129cd3fa578d1eadbb9441008a14b32ace393'
L='ef77e42950bcba542429321781b2fed3f2b284afea08fe36b233fd9b14cbea3d'
B='44569bd08f56487793c1e5ddaaea457b2c5d9cf6fae63e6ccf8085dcdf12644b'
OLD='c68995b0e3813fd5c807ddf4a936f83b11e57b228b1643b9f90ccc19fe528dc0'
ORG='liver adipose pancreas kidney intestine muscle artery immune'.split()
CATS='Adequacy Moderation Restriction Review Alcohol'.split()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p):
    check(p.resolve()==p and p.is_file(),str(p))
    return p.read_bytes()
def decode(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def encode(rows):
    s=io.StringIO()
    w=csv.DictWriter(s,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return s.getvalue().encode('utf-8-sig')
def key(r):return r['organ'],r['food_group']
def index(rows,n):
    d={key(r):r for r in rows}
    check(len(d)==len(rows)==n,'Duplicate or missing key')
    return d
def load(path,step):
    raw=read(path/'audit.json');a=json.loads(raw)
    check((a['version'],a['step'],a['status'])==(V,step,'PASSED'),step)
    if step=='V10a':check(sha(raw)==A,'V10a fingerprint')
    else:
        file,pin=('liver_classes.csv',L) if step=='V10b-2' else ('proposals_62.csv',B)
        check(a['hashes'][file]==pin and a['finalized'] is False and a['scored'] is False,step+' proposals')
    t={}
    for name,h in a['hashes'].items():
        check(Path(name).name==name,'Filename')
        data=read(path/name)
        check(sha(data)==h,name)
        if name.endswith('.csv'):t[name[:-4]]=decode(data)
    return t,sha(raw)

def join(old,labels):
    history={(r['organ'],r['food_key'].replace('_',' ')):r for r in old}
    check(len(history)==len(old)==72 and history.keys()==labels.keys(),'History mismatch')
    rows=[]
    for k,r in history.items():
        x=labels[k];c=x['proposal'];kept=r['决定']=='保留'
        check(c in CATS and (c=='Alcohol')==(r['排除原因']=='酒类'),str(k))
        move=('alcohol' if c=='Alcohol' else 'open' if c=='Review' else
              'continued' if kept else 'reopened')
        rows.append(dict(organ=k[0],food_group=k[1],organ_cn=r['器官'],food_cn=r['食物组'],
                         proposal=c,status=x['status'],basis=x.get('basis','liver'),
                         note=x.get('rationale',x.get('reason','')),review_note=x.get('review_note',''),
                         v1_kept=int(kept),v1_class=r['候选分类'] if kept else '',
                         v1_code=r['v1规则代码'],v1_reason=r['v1未计分依据'],transition=move))
    check(Counter(r['proposal'] for r in rows)==dict(zip(CATS,[23,9,17,12,11])),'Category counts')
    check(Counter(r['transition'] for r in rows)==dict(continued=42,reopened=7,open=12,alcohol=11)
          and sum(r['v1_kept'] for r in rows)==42,'Transition counts')
    return rows

def summarize(rows):
    result=[]
    for o in ORG:
        sub=[r for r in rows if r['organ']==o]
        ct=Counter(r['proposal'] for r in sub)
        result.append(dict(organ=o,n=len(sub),v1=sum(int(r['v1_kept']) for r in sub),
                           proposed=sum(ct[c] for c in CATS[:3]),**{c:ct[c] for c in CATS}))
    return result

def build(a,l,b,old):
    labels=index(l['liver_classes']+b['proposals_62'],72)
    rows=join(old,labels)
    foods=index(a['foods'],72);rc=index(a['rcs'],72)
    check(foods.keys()==labels.keys()==rc.keys(),'Evidence keys')
    check(index(a['review_61'],61).keys()=={k for k,v in labels.items() if v['proposal']!='Alcohol'},'Eligibility')
    for r in rows:
        k=key(r);f=foods[k];z=rc[k]
        check(f['food_group_variable']==labels[k]['food_group_variable'] and f['model']=='model2'
              and f['outcome']==k[0]+'_z_age_gap','Identity')
        r.update({x:f[x] for x in ('food_group_variable','n','n_missing','grades','pairs','min_beta_grades',
                  'max_beta_grades','fdr_supported','rcs_available','model2_min_pairwise_p','model2_min_pairwise_fdr')})
        r.update(rcs_p=z['nonlinear_p_value'],rcs_q=z['nonlinear_q'],rcs_reason=z['skip_reason'])
        g=sorted([x for x in a['grades'] if key(x)==k],key=lambda x:int(x['grade']))
        ids=list(range(1,int(f['grades'])+1))
        check([int(x['grade']) for x in g]==ids and sum(int(x['n']) for x in g)==int(f['n'])
              and int(f['n'])+int(f['n_missing'])==18448,str(k))
        pairs=[x for x in a['pairs'] if key(x)==k]
        check(len(pairs)==len(ids)*(len(ids)-1)//2 and
              {(int(x['reference_grade']),int(x['comparison_grade'])) for x in pairs}==set(combinations(ids,2)),str(k))
        for p in pairs:
            i,j=int(p['reference_grade']),int(p['comparison_grade'])
            check(int(p['m'])==5 and math.isclose(float(p['beta']),float(g[j-1]['beta_vs_G1'])-
                  float(g[i-1]['beta_vs_G1']),abs_tol=1e-10),str(k))
        r.update(grade_beta=' | '.join(x['beta_vs_G1'] for x in g),grade_n=' | '.join(x['n'] for x in g))
    result={'master_72':rows,'organ_counts':summarize(rows),'pending_12':[r for r in rows if r['proposal']=='Review'],
            'brief_33':[r for r in rows if r['basis']=='brief33'],
            'decisions_61':[dict(r,decision='',justification='',reviewer='',date='') for r in rows if r['proposal']!='Alcohol']}
    for name,n in [('grades',291),('pairs',462),('directed',924),('rcs',72)]:
        check(len(a[name])==n,name)
        result[name]=[dict(x,proposal=labels[key(x)]['proposal']) for x in a[name]]
    check(len(result['brief_33'])==33 and len(result['decisions_61'])==61,'Review count')
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['evidence','liver','seven','history','verify']:
        ap.add_argument('--'+k,type=Path,required=k!='verify')
    args=ap.parse_args();os.umask(0o077)
    paths=[p.absolute() for p in [args.evidence,args.liver,args.seven]]
    parent=paths[0].parent
    check(parent.name=='outputs' and parent.parent.name==V and all(p.parent==parent for p in paths),'Paths')
    (a,ha),(l,hl),(b,hb)=[load(p,s) for p,s in zip(paths,['V10a','V10b-2','V10b-3b'])]
    hist=read(args.history.absolute());check(sha(hist)==OLD,'v1 mapping')
    t=build(a,l,b,decode(hist))
    blobs={k+'.csv':encode(rows) for k,rows in t.items()}
    report=dict(step='V10b-3c-1',version=V,status='PASSED',scored=False,finalized=False,
                script_sha256=sha(Path(__file__).read_bytes()),history_sha256=OLD,
                sources=dict(zip([p.name for p in paths],[ha,hl,hb])),rows={k:len(v) for k,v in t.items()},
                hashes={k:sha(v) for k,v in blobs.items()})
    blobs['audit.json']=json.dumps(report,indent=2,sort_keys=True).encode()
    out=args.verify.absolute() if args.verify else Path(tempfile.mkdtemp(prefix='V10b3c1_',dir=parent))
    check(out.parent==parent and out.name.startswith('V10b3c1_') and out.resolve()==out,'Destination')
    print('Output',out)
    for k,data in blobs.items():
        if not args.verify:
            with (out/k).open('xb') as f:f.write(data)
        check(read(out/k)==data,k)
    print(report['rows'])
    print('V10b-3c-1 verification PASSED' if args.verify else 'V10b-3c-1 PASSED')
if __name__=='__main__': main()
