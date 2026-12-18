"""Liver grade evidence and exploratory points. No participant records required."""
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
Y = "liver_z_age_gap"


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
    if lower and higher:
        return 1, "两侧均有差异"
    if lower:
        return 2, "仅有较低证据"
    if higher:
        return 0, "仅有较高证据"
    return "", "差异未明确"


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
        check(-math.inf < lo <= beta <= hi < math.inf and 0 <= p <= q+1e-10 and 0 <= q <= 1,
              k+" invalid contrast")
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
        for j in g:
            if i == j:
                continue
            beta,lo,hi,p,q = contrasts[min(i,j),max(i,j)]
            if i < j:
                lo,hi = -hi,-lo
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
        rows.append(dict(r,organ="liver",outcome=Y,model="model2",food_fdr=flag(s[CORE]),
                         beta_vs_G1=beta,ci_low_vs_G1=lo,ci_high_vs_G1=hi,
                         p_vs_G1=p,q_vs_G1=q,
                         lower_gap_than="|".join("G"+str(j) for j in lower),
                         higher_gap_than="|".join("G"+str(j) for j in higher),
                         reason=reason,draft_points=score,pair_fdr_points=qscore))
    codes = [r["draft_points"] for r in rows]
    complete = "" not in codes
    pattern = "待复核"
    if complete:
        pattern = ("随摄入递增" if codes == sorted(codes) else
                   "随摄入递减" if codes == sorted(codes,reverse=True) else "非单调")
    summary = dict(food_group=s["food_group"], food_group_variable=k, n=n,
                   food_fdr=flag(s[CORE]),rcs_nonlinear_p=s["model2_rcs_nonlinear_p"],
                   grade_points="/".join(str(x) if x!="" else "?" for x in codes),
                   pattern=pattern, unresolved=codes.count(""),
                   n_ci_excludes_zero=sum(v[2]<0 or v[1]>0 for v in contrasts.values()),
                   n_pair_fdr=sum(v[4]<.05 for v in contrasts.values()))
    return rows,summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(f"{Path.home()}/MAOD/outputs"))
    args = parser.parse_args()
    liver = args.root/"liver_paper_v2_20260906"
    src = liver/"03_food_wide_association_mi_scheme_c_v2"
    dst = liver/"10a_liver_grade_evidence"
    sig = args.root/"multi_organ_summary_20261212"/"multi_organ_signature_foods.csv"
    meta = json.loads((src/"step03_food_wide_association_mi_summary.json").read_text())
    check((meta["organ"],meta["outcome"],meta["n_imputations"],meta["n_participants"]) ==
          ("liver",Y,5,18448),"Unexpected Step 03 metadata")
    selected = [r for r in read(sig) if r["organ"]=="liver"]
    check(len(selected)==len({r[KEY] for r in selected})==10 and
          all(r["outcome"]==Y and flag(r["selected_for_organ_signature"]) for r in selected)
          and sum(flag(r[CORE]) for r in selected)==5,"Unexpected liver signature")
    levels = read(src/"food_group_level_definitions.csv")
    pairs = [r for r in read(src/"food_wide_pairwise_rubin_pooled.csv") if r["model"]=="model2"]
    for table in (levels,pairs):
        check(len({r[KEY] for r in table})==34 and all(r.get("organ","liver")=="liver" and
              r.get("outcome",Y)==Y for r in table),"Unexpected Step 03 table")
    evidence,detail,overview = [],[],[]
    for s in selected:
        ls = [r for r in levels if r[KEY]==s[KEY]]
        ps = [r for r in pairs if r[KEY]==s[KEY]]
        rows,summary = analyze(s,ls,ps)
        evidence.extend(rows)
        overview.append(summary)
        detail.extend(dict(r,organ="liver",outcome=Y) for r in ps)
    check(not dst.exists(),"Existing output preserved: "+str(dst))
    with TemporaryDirectory(dir=liver) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        for name,data in (("foods",selected),("pairs",detail),("grades",evidence),("review",overview)):
            write(stage/("liver_"+name+".csv"),data)
        stage.rename(dst)
    print("Step 10a checks PASSED. Exploratory only. Output:",dst)
    print("Food | G1 to highest (? = unresolved) | pattern | pairs CI excludes 0 / pairs q<0.05")
    for r in overview:
        print(r["food_group"],r["grade_points"],r["pattern"],str(r["n_ci_excludes_zero"])+"/"+str(r["n_pair_fdr"]),sep=" | ")
    print("Grade | n | observed servings/day | beta vs G1 [95% CI] | lower than | higher than | draft")
    for r in evidence:
        effect = "Ref" if int(r["grade"])==1 else "{beta_vs_G1:.5f} [{ci_low_vs_G1:.5f}, {ci_high_vs_G1:.5f}]".format(**r)
        print(r["food_group"],"G"+r["grade"],r["n"],r["lower_intake"]+"~"+r["upper_intake"],
              effect,r["lower_gap_than"] or "-",r["higher_gap_than"] or "-",
              "?" if r["draft_points"]=="" else r["draft_points"],sep=" | ")


if __name__=="__main__":
    main()
