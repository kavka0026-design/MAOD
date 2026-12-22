#!/usr/bin/env python3
"""V10b-3a | Seven-organ evidence packet, no classification or scoring.
Read frozen aggregate CSVs only. Python 3.9+, standard library.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from itertools import combinations, permutations
from pathlib import Path

VERSION = "v2.0-candidate"
AUDIT = "84bd948c1dffb8c6dba3944411f129cd3fa578d1eadbb9441008a14b32ace393"
EXPECTED = dict(adipose=(9,38,63,1,6), pancreas=(10,40,63,1,3),
                kidney=(9,37,59,1,5), intestine=(9,38,65,1,4),
                muscle=(8,33,53,2,3), artery=(8,29,41,2,2), immune=(9,35,52,2,2))
KEY = "food_group_variable"
SIZES = dict(foods=72, grades=291, pairs=462, directed=924, rcs=72, review_61=61, organ_counts=8)


def check(test,message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    check(path.resolve()==path and path.is_file(),str(path))
    return path.read_bytes()


def encode(rows):
    s=io.StringIO()
    w=csv.DictWriter(s,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def load(src):
    raw=read(src/"audit.json")
    check(digest(raw)==AUDIT,"V10a audit differs from the input verified by V10b-2")
    a=json.loads(raw)
    check((a["version"],a["step"],a["status"],a["rows"])==(VERSION,"V10a","PASSED",SIZES),"V10a metadata")
    result={}
    for name,n in SIZES.items():
        fn=name+".csv"
        blob=read(src/fn)
        check(digest(blob)==a["hashes"][fn],"Changed input "+fn)
        data=list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))
        check(len(data)==n and {r["organ"] for r in data}==set(EXPECTED)|{"liver"},fn)
        result[name]=[r for r in data if r["organ"]!="liver"]
    return result


def near(x,y):
    check(math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-8),"Contrast mismatch")


def build(t):
    summary,review,counts,lines=[],[],[],[]
    for o,expected in EXPECTED.items():
        def sub(table):
            return [r for r in t[table] if r["organ"]==o]
        foods=sub("foods")
        keys={f[KEY] for f in foods}
        check(len(keys)==len(foods),o+" duplicate")
        alcohol={f[KEY] for f in foods if f["alcohol"]=="True"}
        check(alcohol==({"fg_wine_servings_day","fg_beer_servings_day"} if expected[3]==2
                       else {"fg_wine_servings_day"}),o+" alcohol")
        check(len(sub("review_61"))==len(keys-alcohol) and
              {r[KEY] for r in sub("review_61")}==keys-alcohol,o+" review")
        for tab in ("grades","pairs","directed","rcs"):
            check({r[KEY] for r in sub(tab)}==keys,o+" "+tab)
        actual=(len(foods),len(sub("grades")),len(sub("pairs")),len(alcohol),
                sum(r["available"]=="True" for r in sub("rcs")))
        check(actual==expected and len(sub("directed"))==2*expected[2],o+" totals")
        counts.append(dict(organ=o,foods=actual[0],grades=actual[1],pairs=actual[2],
                           alcohol=actual[3],review=len(keys-alcohol),rcs_available=actual[4]))
        lines.append("===== "+o.upper()+" =====")
        for f in foods:
            key=f[KEY]
            def rows(tab):
                return [r for r in sub(tab) if r[KEY]==key]
            g=sorted(rows("grades"),key=lambda r:int(r["grade"]))
            rc,=rows("rcs")
            n=sum(int(r["n"]) for r in g)
            ids=list(range(1,len(g)+1))
            check([int(r["grade"]) for r in g]==ids and len(ids)==int(f["grades"]) and
                  n==int(f["n"]) and n+int(f["n_missing"])==18448,key+" grades")
            for r in [f,rc]+g+rows("pairs")+rows("directed"):
                check(r["model"]=="model2" and r["outcome"]==o+"_z_age_gap" and
                      r["food_group"]==f["food_group"] and r["review_non_alcohol"]==str(key not in alcohol),key)
            b=[float(r["beta_vs_G1"]) for r in g]
            check(b[0]==0 and all(map(math.isfinite,b)) and all(int(r["n"])>0 for r in g),key+" beta")
            check(rc["available"]==f["rcs_available"] and
                  bool(rc["skip_reason"])==(rc["available"]=="False"),key+" RCS")
            def index(tab,x,y,required):
                z={(int(r[x]),int(r[y])):r for r in rows(tab)}
                check(set(z)==set(required) and len(z)==len(rows(tab)),key+" pairs")
                for (i,j),r in z.items():
                    check(int(r["n"])==n and int(r["m"])==5 and
                          float(r["ci_low"])<=float(r["beta"])<=float(r["ci_high"]),key+" CI")
                    near(r["beta"],b[i-1]-b[j-1])
                return z
            p=index("pairs","comparison_grade","reference_grade",((j,i) for i,j in combinations(ids,2)))
            d=index("directed","current_grade","other_grade",permutations(ids,2))
            for (i,j),r in p.items():
                for col in ("beta","ci_low","ci_high","p_value","q"):
                    near(r[col],d[i,j][col])
                    if j==1:
                        near(r[col],g[i-1][col+"_vs_G1"])
                near(r["ci_low"],-float(d[j,i]["ci_high"]))
                near(r["ci_high"],-float(d[j,i]["ci_low"]))
                for col in ("p_value","q"):
                    near(r[col],d[j,i][col])
            low,high=[ [i for i in ids if abs(b[i-1]-fn(b))<=1e-12] for fn in (min,max)]
            check(["|".join(map(str,x)) for x in (low,high)]==
                  [f["min_beta_grades"],f["max_beta_grades"]],key+" extrema")
            def fmt(r):
                return "{:.4f} [{:.4f}, {:.4f}]".format(*(float(r[x]) for x in ("beta","ci_low","ci_high")))
            def seq(col):
                return " | ".join(r[col] for r in g)
            profile=" | ".join(["G1 ref"]+["G%d %s"%(i,fmt(d[i,1])) for i in ids[1:]])
            current=dict(f,grade_n=seq("n"),grade_medians=seq("median_intake"),grade_beta=seq("beta_vs_G1"),
                         profile=profile,rcs_reason=rc["skip_reason"],
                         first_to_last=fmt(d[ids[-1],1]),
                         adjacent=" | ".join("G%d-G%d %s"%(i,i-1,fmt(d[i,i-1])) for i in ids[1:]),
                         min_vs_ends=" | ".join("G%d-G%d %s"%(i,j,fmt(d[i,j]))
                                   for i in low for j in (1,ids[-1]) if i!=j))
            summary.append(current)
            if key not in alcohol:
                review.append(dict(current,proposed_class="",rationale="",uncertainty="",reviewer="",date=""))
            lines.append(f["food_group"]+" | "+("ALCOHOL" if key in alcohol else "REVIEW")+" | "+
                         " ".join("G%d=%+.5f"%(i,b[i-1]) for i in ids)+
                         " | min G"+f["min_beta_grades"]+" max G"+f["max_beta_grades"]+
                         " | RCS P="+(rc["nonlinear_p_value"] or "NA"))
    result=dict(organ_counts=counts,evidence_62=summary,review_52=review,
                grades=t["grades"],pairs=t["pairs"],directed=t["directed"],rcs=t["rcs"])
    check([len(x) for x in result.values()]==[7,62,52,250,396,792,62],"Batch counts")
    return result,"\n".join(lines)+"\n"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior",required=True,type=Path)
    ap.add_argument("--verify",type=Path)
    args=ap.parse_args()
    os.umask(0o077)
    src=args.prior.absolute()
    parent=src.parent
    check(src.resolve()==src and parent.name=="outputs" and parent.parent.name==VERSION,"Input directory")
    result,brief=build(load(src))
    blobs={k+".csv":encode(rows) for k,rows in result.items()}
    blobs["review_brief.txt"]=brief.encode()
    report=dict(step="V10b-3a",version=VERSION,status="PASSED",prior=src.name,prior_sha256=AUDIT,
                script_sha256=digest(Path(__file__).read_bytes()),classified=False,scored=False,
                rows={k:len(v) for k,v in result.items()},hashes={k:digest(v) for k,v in blobs.items()},
                note="Current minus other. Descriptive profiles only. No significance filters.")
    blobs["audit.json"]=json.dumps(report,indent=2,sort_keys=True).encode()
    out=args.verify.absolute() if args.verify else Path(tempfile.mkdtemp(prefix="V10b3a_",dir=parent))
    check(out.parent==parent and out.name.startswith("V10b3a_") and out.resolve()==out,"Output path")
    print("Output",out,flush=True)
    for fn,data in blobs.items():
        path=out/fn
        if not args.verify:
            with path.open("xb") as stream:
                stream.write(data)
        check(read(path)==data,"Mismatch "+fn)
    print(report["rows"])
    print("V10b-3a verification PASSED" if args.verify else "V10b-3a PASSED")


if __name__=="__main__":
    main()
