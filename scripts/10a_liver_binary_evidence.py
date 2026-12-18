"""Liver grade evidence and exploratory binary points (0/1, blank pending review). No participant records required."""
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
    """Only assign a draft when the supported comparisons point in one direction."""
    if lower and higher:
        return "", "既低于部分等级又高于其他等级，待复核"
    if lower:
        return 1, "低于至少一组，无反向显著比较"
    if higher:
        return 0, "高于至少一组，无反向显著比较"
    return "", "所有比较区间均包含零，待复核"


def pattern_of(codes):
    if "" in codes:
        return "存在待定等级"
    if codes == sorted(codes):
        return "较高摄入段得分"
    if codes == sorted(codes,reverse=True):
        return "较低摄入段得分"
    ones = [i for i,c in enumerate(codes) if c==1]
    if ones[-1]-ones[0]+1 == len(ones):
        return "中间摄入段得分"
    return "得分区间不连续，待复核"


def display(codes):
    return " ".join("?" if x=="" else str(x) for x in codes)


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
        check(-math.inf < lo <= beta <= hi < math.inf and 0 <= p <= 1 and p <= q+1e-10 and 0 <= q <= 1,
              k+" invalid contrast")
        check(math.isclose(p,.05,abs_tol=1e-10) or ((p < .05)==(lo>0 or hi<0)),
              k+" CI and P disagree")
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
        comparisons = []
        for j in g:
            if i == j:
                continue
            beta,lo,hi,p,q = contrasts[min(i,j),max(i,j)]
            if i < j:
                beta,lo,hi = -beta,-hi,-lo
            comparisons.append(f"G{i}-G{j} {beta:.6g} [{lo:.6g}, {hi:.6g}] q={q:.5g}")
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
                         all_contrasts_current_minus_other=" | ".join(comparisons),
                         reason=reason,draft_points=score,pair_fdr_points=qscore))
    codes = [r["draft_points"] for r in rows]
    pattern = pattern_of(codes)
    notes = []
    if "" in codes:
        notes.append("有未决等级")
    if "不连续" in pattern:
        notes.append("复核分段")
    if k in {"fg_wine_servings_day","fg_beer_servings_day","fg_liquor_servings_day"}:
        notes.append("酒类单独复核")
    if not any(v[4]<.05 for v in contrasts.values()):
        notes.append("无两两比较通过FDR")
    for row in rows:
        row["review_notes"] = "；".join(notes)
    summary = dict(food_group=s["food_group"], food_group_variable=k, n=n,
                   food_fdr=flag(s[CORE]),rcs_nonlinear_p=s["model2_rcs_nonlinear_p"],
                   grade_points=display(codes), pair_fdr_points=display([r["pair_fdr_points"] for r in rows]),
                   review_notes="；".join(notes),
                   pattern=pattern, unresolved=codes.count(""),
                   n_ci_excludes_zero=sum(v[2]<0 or v[1]>0 for v in contrasts.values()),
                   n_pair_fdr=sum(v[4]<.05 for v in contrasts.values()))
    return rows,summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(f"{Path.home()}/MAOD/outputs"))
    parser.add_argument("--output-dir",type=Path,help="New output directory")
    args = parser.parse_args()
    liver = args.root/"liver_paper_v2_20260906"
    src = liver/"03_food_wide_association_mi_scheme_c_v2"
    dst = args.output_dir or liver/"10a_liver_binary_evidence"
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
    check({r[KEY] for r in levels} == {r[KEY] for r in pairs},"Different food sets")
    evidence,detail,overview = [],[],[]
    for s in selected:
        ls = [r for r in levels if r[KEY]==s[KEY]]
        ps = [r for r in pairs if r[KEY]==s[KEY]]
        check(all(r["food_group"]==s["food_group"] for r in ls+ps),s[KEY]+" food label mismatch")
        rows,summary = analyze(s,ls,ps)
        evidence.extend(rows)
        overview.append(summary)
        detail.extend(dict(r,organ="liver",outcome=Y) for r in ps)
    check(not dst.exists(),"Existing output preserved: "+str(dst))
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        for name,data in (("foods",selected),("pairs",detail),("grades",evidence),("review",overview)):
            write(stage/("liver_"+name+".csv"),data)
        audit = dict(organ="liver",outcome=Y,model="model2",step03=str(src),signature=str(sig),
                     n_foods=len(selected),n_pairs=len(detail),n_grades=len(evidence),
                     n_unresolved=sum(r["unresolved"] for r in overview),
                     rule="Current grade minus each other grade. At least one CI entirely below 0 and none above: 1. Reverse: 0. Mixed or none: blank.",
                     sensitivity="Apply the same direction rule using only BH q < 0.05 pairs.",
                     caution="Exploratory nominal 95% CIs after selection. Intake min/max are observations. No individual scores.")
        (stage/"liver_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
        stage.rename(dst)
    print("Output:",dst)
    print("Food | G1 to highest (? = unresolved) | pattern | pairs CI excludes 0 / pairs q<0.05 | review")
    for r in overview:
        print(r["food_group"],r["grade_points"],r["pattern"],str(r["n_ci_excludes_zero"])+"/"+str(r["n_pair_fdr"]),r["review_notes"],sep=" | ")
    print("Food | Grade | n | observed servings/day | beta vs G1 [95% CI] | lower than | higher than | draft | reason")
    for r in evidence:
        effect = "Ref" if int(r["grade"])==1 else "{beta_vs_G1:.5f} [{ci_low_vs_G1:.5f}, {ci_high_vs_G1:.5f}]".format(**r)
        print(r["food_group"],"G"+r["grade"],r["n"],r["lower_intake"]+"~"+r["upper_intake"],
              effect,r["lower_gap_than"] or "-",r["higher_gap_than"] or "-",
              "?" if r["draft_points"]=="" else r["draft_points"],r["reason"],sep=" | ")
    print("Unresolved grades:",audit["n_unresolved"])
    print("Step 10a binary evidence checks PASSED. Exploratory only.")


if __name__=="__main__":
    main()
