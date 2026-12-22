#!/usr/bin/env python3
"""MAOD V10b-2 | liver-specific review proposals only, Python 3.9+.
The named contrasts document a human reading of V10a, not a general learner.
No scoring, significance filters, fitting or individual records.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

VERSION = "v2.0-candidate"
SOURCE = "8589d3cc545631f09963cae3d84a8750fd3b8b145e3213440fb26b2a89787334"
MANIFEST = "552f1e285d7b18ccb4bf5022792365d3d75abcba205a4bc39983fd6e0b1182e4"
ALL = dict(foods=72, grades=291, pairs=462, directed=924, rcs=72, review_61=61, organ_counts=8)
LIVER = dict(foods=10, grades=41, pairs=66, directed=132, rcs=10, review_61=9, organ_counts=1)
KEY = "food_group_variable"
# Review notes, not final decisions. Tuples use current grade minus other grade.
PLAN = {
    "wine": ("Alcohol",4,[], "按研究方案单列酒类，保留全部证据", "酒类不计分"),
    "poultry": ("Adequacy",3,[(2,1),(3,1),(3,2)], "两个摄入组均低于零摄入组，G3最低", ""),
    "processed meats": ("Moderation",4,[(3,1),(3,2),(4,3)], "G3为内部低谷，G4回升",
                        "G2人数较少，双参照及右侧回升需复核"),
    "high fat dairy products": ("Review",5,[(3,2),(4,3),(5,4),(5,1)],
                                "多个局部转折，总体方向待定", "保留候选，暂不指定类型"),
    "fish and other seafood": ("Adequacy",4,[(4,1),(3,2),(4,3)],
                               "非零组均低于G1，G4最低", "G2样本较小，区间较宽"),
    "eggs": ("Adequacy",3,[(3,1),(3,2),(2,1)], "高摄入组较低，G1与G2接近", "复核G1与G2最高值选择"),
    "sweetened beverages": ("Restriction",4,[(2,1),(4,1),(4,2)],
                            "非零组均高于G1，G2与G4接近", "复核G2与G4最高值选择"),
    "margarine": ("Restriction",4,[(4,1),(4,2),(4,3)], "G1至G3接近，高摄入端抬升", ""),
    "low fat dairy products": ("Adequacy",5,[(3,1),(3,2),(4,3),(5,4),(5,3),(5,1),(2,1)],
                               "倾向充足型，G3后回升未持续，G5仍较低", "类型待重点复核，比较G1与G2"),
    "snacks and pastries": ("Restriction",5,[(5,1),(5,2),(4,2)], "G2至G5总体升高", ""),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(p):
    check(p.resolve()==p and p.is_file(), str(p))
    return p.read_bytes()


def encode(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def load(src):
    audit = read(src/"audit.json")
    a = json.loads(audit)
    check([a[k] for k in ("version","step","status","script_sha256","manifest_sha256","verified","rows")]
          == [VERSION,"V10a","PASSED",SOURCE,MANIFEST,78,ALL], "V10a metadata")
    check(set(a["hashes"])=={k+".csv" for k in ALL}, "V10a files")
    tables = {}
    for k,n in ALL.items():
        filename = k+".csv"
        data = read(src/filename)
        check(sha(data)==a["hashes"][filename], "Input hash "+filename)
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        liver = [r for r in rows if r["organ"]=="liver"]
        check(len(rows)==n and len(liver)==LIVER[k], "Count "+k)
        if k!="organ_counts":
            for r in liver:
                name = r["food_group"]
                check(name in PLAN and r[KEY]=="fg_"+name.replace(" ","_")+"_servings_day"
                      and r["model"]=="model2" and r["outcome"]=="liver_z_age_gap"
                      and r["alcohol"]==str(name=="wine") and r["review_non_alcohol"]==str(name!="wine"),
                      "Identity "+k+" "+name)
        tables[k] = liver
    check({r["food_group"] for r in tables["foods"]}==set(PLAN), "Food keys")
    check({r["food_group"] for r in tables["review_61"]}==set(PLAN)-{"wine"}, "Review keys")
    check(int(tables["organ_counts"][0]["rcs_available"])==4 and
          sum(r["available"]=="True" for r in tables["rcs"])==4, "RCS coverage")
    return tables,sha(audit)


def proposal(name, b):
    """Guard the previously reviewed qualitative patterns with beta only.
    A mismatch reopens review; it never removes a non-alcohol candidate.
    """
    cat,k,_,reason,note = PLAN[name]
    check(len(b)==k and b[0]==0 and all(map(math.isfinite,b)), name+" beta")
    if name=="wine":
        return cat,"policy",reason,note
    if name=="high fat dairy products":
        return cat,"open",reason,note
    # One-based indices. No p, q, CI bounds or significance flags are inputs.
    x = [None]+list(b)
    if name=="poultry":
        ok = x[2]<=x[1] and x[3]<=x[2]
    elif name=="processed meats":
        ok = x[3]<=min(x[1],x[2],x[4]) and x[4]>x[3] and x[1]>x[3]
    elif name=="fish and other seafood":
        ok = max(b[1:])<=0 and x[4]==min(b)
    elif name=="eggs":
        ok = x[3]<=min(x[1],x[2])
    elif name=="sweetened beverages":
        ok = min(b[1:])>=0
    elif name=="margarine":
        ok = x[4]==max(b) and x[4]>0
    elif name=="low fat dairy products":
        ok = max(b[2:])<0 and x[3]<=x[4] and x[5]<=x[4]
    elif name=="snacks and pastries":
        ok = x[5]>0 and x[2]<=x[3]<=x[4]<=x[5]
    else:
        raise ValueError(name)
    if not ok or max(b)==min(b):
        return "Review","open","与原复核形态不符","重新审阅完整等级证据"
    return cat,("tentative" if name=="low fat dairy products" else "proposed"),reason,note


def near(a,b):
    check(math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-8),f"Contrast {a} vs {b}")


def build(t):
    classes,focus,decisions = [],[],[]
    for name,(_,k,targets,_,_) in PLAN.items():
        def rows(table):
            return [r for r in t[table] if r["food_group"]==name]
        f, = rows("foods")
        rc, = rows("rcs")
        g = sorted(rows("grades"),key=lambda r:int(r["grade"]))
        ids = list(range(1,k+1))
        check([int(r["grade"]) for r in g]==ids and int(f["grades"])==k and
              sum(int(r["n"]) for r in g)==int(f["n"])==18448 and int(f["n_missing"])==0, name+" grades")
        check(rc["available"]==f["rcs_available"] and
              (bool(rc["skip_reason"])==(rc["available"]=="False")),name+" RCS")
        b = [float(r["beta_vs_G1"]) for r in g]
        def index(table,a,c,expected):
            data = {(int(r[a]),int(r[c])):r for r in rows(table)}
            check(len(data)==len(rows(table)) and set(data)==set(expected),name+" "+table)
            for (i,j),r in data.items():
                check(int(r["n"])==18448 and int(r["m"])==5 and
                      float(r["ci_low"])<=float(r["beta"])<=float(r["ci_high"]), name+" interval")
                near(r["beta"],b[i-1]-b[j-1])
            return data
        p = index("pairs","comparison_grade","reference_grade",((j,i) for i,j in combinations(ids,2)))
        d = index("directed","current_grade","other_grade",permutations(ids,2))
        for (i,j),r in p.items():
            for col in ("beta","ci_low","ci_high"):
                near(r[col],d[i,j][col])
                if j==1:
                    near(r[col],g[i-1][col+"_vs_G1"])
            near(r["ci_low"],-float(d[j,i]["ci_high"]))
            near(r["ci_high"],-float(d[j,i]["ci_low"]))
        cat,status,reason,note = proposal(name,b)
        extremes = ["|".join(str(i) for i in ids if abs(b[i-1]-fn(b))<=1e-12) for fn in (min,max)]
        check(extremes==[f["min_beta_grades"],f["max_beta_grades"]],name+" extrema")
        tied = any("|" in z for z in extremes)
        if tied:
            note += "；并列等级全部保留，参照待复核"
        key = dict(organ="liver",food_group_variable=f[KEY],food_group=name)
        classes.append(dict(**key,proposal=cat,status=status,reason=reason,review_note=note,
                            tied_extrema=tied,beta_by_grade="|".join(r["beta_vs_G1"] for r in g),
                            n_by_grade="|".join(r["n"] for r in g),min_grades=extremes[0],max_grades=extremes[1],
                            rcs_available=rc["available"],rcs_p=rc["nonlinear_p_value"],rcs_q=rc["nonlinear_q"],
                            fdr_supported=f["fdr_supported"],review_non_alcohol=f["review_non_alcohol"]))
        focus.extend(d[i,j] for i,j in targets)
        if name!="wine":
            decisions.append(dict(**key,proposal=cat,status=status,review_note=note,decision="",
                                  rationale="",reviewer="",date="",version=VERSION))
    check(len(decisions)==9 and all(r["decision"]=="" for r in decisions),"Review ledger")
    return dict(liver_classes=classes,review_template=decisions,focus_contrasts=focus,
                liver_grades=t["grades"],liver_pairs=t["pairs"],liver_rcs=t["rcs"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior",type=Path,required=True,help="Verified V10a output directory")
    ap.add_argument("--verify",type=Path,help="Read-only comparison against an existing run")
    args = ap.parse_args()
    os.umask(0o077)
    src = args.prior.absolute()
    parent = src.parent
    check(src.resolve()==src and src.name.startswith("V10a_") and parent.name=="outputs"
          and parent.parent.name==VERSION,"V10a path")
    tables,prior_sha = load(src)
    result = build(tables)
    # Regression check: remove significance metadata and repeat classification.
    stripped = {k:[{a:("" if a in ("q","p_value","fdr_supported","lower_gap_than","higher_gap_than")
                              or a.startswith(("q_","p_value_","model2_")) or a.endswith(("_q","_p_value")) else v)
                    for a,v in r.items()} for r in rs] for k,rs in tables.items()}
    replay = build(stripped)
    check(replay["review_template"]==result["review_template"],"P/FDR invariance")
    blobs = {k+".csv":encode(rows) for k,rows in result.items()}
    counts = dict(Counter(r["proposal"] for r in result["liver_classes"]))
    audit = dict(status="PASSED",version=VERSION,step="V10b-2",organ="liver",
                 script_sha256=sha(Path(__file__).read_bytes()),prior=src.name,prior_sha256=prior_sha,
                 verified_files=7,classification="liver-specific human proposals with beta consistency checks",
                 p_fdr_invariance=True,finalized=False,scored=False,counts=counts,
                 rows={k:len(v) for k,v in result.items()},hashes={k:sha(v) for k,v in blobs.items()})
    blobs["audit.json"] = json.dumps(audit,indent=2,sort_keys=True).encode()
    out = args.verify.absolute() if args.verify else Path(tempfile.mkdtemp(prefix="V10b2_",dir=parent))
    check(out.parent==parent and out.name.startswith("V10b2_") and out.resolve()==out,"Output path")
    print("Output",out,flush=True)
    for filename,data in blobs.items():
        p = out/filename
        if not args.verify:
            with p.open("xb") as stream:
                stream.write(data)
        check(read(p)==data,"Mismatch "+filename)
    for r in result["liver_classes"]:
        print(r["food_group"],r["proposal"],r["status"],sep=" | ")
    print(counts)
    print("V10b-2 verification PASSED" if args.verify else "V10b-2 PASSED")


if __name__=="__main__":
    main()
