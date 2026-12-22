"""Join provisional human labels to verified V10b-3a aggregate evidence.
No model fit, p/q filter, final decision or scoring. Python 3.9+.
"""
import argparse, csv, hashlib, io, json, os, tempfile
from collections import Counter
from pathlib import Path

VERSION="v2.0-candidate"
ENGINE="69ed9170aaff2990bfa829e52ffa07842fe375a3302f7c7da099da4d4d0a9ab1"
PRIOR="84bd948c1dffb8c6dba3944411f129cd3fa578d1eadbb9441008a14b32ace393"
SIZES=dict(organ_counts=7,evidence_62=62,review_52=52,grades=250,pairs=396,directed=792,rcs=62)
CATS=["Adequacy","Moderation","Restriction","Review","Alcohol"]


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    check(p.is_file() and p.resolve()==p,str(p))
    return p.read_bytes()


def decode(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))


def encode(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def key(r):
    return r["organ"],r["food_group"]


def load(src):
    data=read(src/"audit.json")
    a=json.loads(data)
    check([a[k] for k in ("version","step","status","script_sha256","prior_sha256","rows")]==
          [VERSION,"V10b-3a","PASSED",ENGINE,PRIOR,SIZES],"V10b-3a provenance")
    tables={}
    for name in [k+".csv" for k in SIZES]+["review_brief.txt"]:
        blob=read(src/name)
        check(sha(blob)==a["hashes"][name],name)
        if name.endswith(".csv"):
            k=name[:-4]
            tables[k]=decode(blob)
            check(len(tables[k])==SIZES[k],k)
    return tables,sha(data)


def build(t,plan):
    notes={key(r):r for r in plan}
    food=t["evidence_62"]
    check(len(notes)==len(plan)==len(set(map(key,food)))==62 and set(notes)==set(map(key,food)),"Keys")
    check(Counter(r["basis"] for r in plan)==dict(detail19=19,brief33=33,alcohol=10),"Review scope")
    result=[]
    for r in food:
        p=notes[key(r)]
        cat=p["proposal"]
        alcohol=r["alcohol"]=="True"
        check((cat=="Alcohol")==alcohol==(p["basis"]=="alcohol") and cat in CATS and p["note"].strip(),"Proposal")
        check(r["model"]=="model2" and r["outcome"]==r["organ"]+"_z_age_gap","Outcome")
        b=list(map(float,r["grade_beta"].split("|")))
        # Match the five-decimal display originally reviewed. Never use it as a scoring cut.
        check(len(b)==int(r["grades"]) and " / ".join(f"{x:+.5f}" for x in b)==p["beta_printed"],
              "Recheck displayed beta "+str(key(r)))
        status=("policy" if alcohol else "open" if cat=="Review" else
                "proposed" if p["basis"]=="detail19" else "preliminary")
        result.append(dict(organ=r["organ"],food_group_variable=r["food_group_variable"],
                           food_group=r["food_group"],proposal=cat,status=status,basis=p["basis"],
                           rationale=p["note"],decision="",reviewer="",date=""))
    review=[r for r in result if r["proposal"]!="Alcohol"]
    check(len(review)==52 and set(map(key,review))==set(map(key,t["review_52"])),"Eligibility")
    stats=[]
    for o in dict.fromkeys(r["organ"] for r in result):
        rows=[r for r in result if r["organ"]==o]
        counts=Counter(r["proposal"] for r in rows)
        stats.append(dict(organ=o,n=len(rows),**{k:counts[k] for k in CATS}))
    check(len(stats)==7,"Organ count")
    return dict(proposals_62=result,review_52=review,open_review=[r for r in review if r["status"]=="open"],
                organ_counts=stats)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior",type=Path,required=True)
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--verify",type=Path)
    args=ap.parse_args()
    os.umask(0o077)
    src=args.prior.absolute()
    parent=src.parent
    check(parent.parent.name==VERSION and parent.name=="outputs" and src.name.startswith("V10b3a_"),"Directory")
    t,h=load(src)
    data=read(args.plan.absolute())
    plan=decode(data)
    results=build(t,plan)
    minimal=dict(t,evidence_62=[{k:r[k] for k in ("organ","food_group","food_group_variable","grade_beta",
                 "alcohol","grades","model","outcome")} for r in t["evidence_62"]])
    check(build(minimal,plan)==results,"Unexpected statistical dependency")
    blobs={k+".csv":encode(rows) for k,rows in results.items() if rows}
    blobs["plan_snapshot.csv"]=data
    report=dict(version=VERSION,step="V10b-3b",status="PASSED",prior=src.name,prior_sha256=h,
                script_sha256=sha(Path(__file__).read_bytes()),finalized=False,scored=False,
                method="Human suggestions. Display beta identity check. No p/q gate.",
                rows={k:len(v) for k,v in results.items()},hashes={k:sha(v) for k,v in blobs.items()})
    blobs["audit.json"]=json.dumps(report,sort_keys=True,indent=2).encode()
    out=args.verify.absolute() if args.verify else Path(tempfile.mkdtemp(prefix="V10b3b_",dir=parent))
    check(out.parent==parent and out.name.startswith("V10b3b_") and out.resolve()==out,"Output directory")
    print("Output",out,flush=True)
    for name,blob in blobs.items():
        path=out/name
        if not args.verify:
            with path.open("xb") as f:
                f.write(blob)
        check(read(path)==blob,"Output mismatch "+name)
    print(report["rows"])
    print("V10b-3b verification PASSED" if args.verify else "V10b-3b PASSED")


if __name__=="__main__":
    main()
