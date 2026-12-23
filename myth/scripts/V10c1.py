"""MYTH V10c-1. Human proposals. No fitting or participant scores."""

from pathlib import Path
import pandas as pd
import numpy as np
import hashlib, json, argparse, tempfile, os, itertools

# class, lowest grade, proposed grades, clinical interpretation deliberately excluded
RULES = {
    "poultry": (
        "Encouraged",
        3,
        [2, 3],
        "G2、G3均低于零摄入，G3与G2差异不明确。合并两个正摄入等级，不能据此认为摄入越多越好。",
    ),
    "processed meats": (
        "Moderate",
        3,
        [3],
        "G3低于G1，G4相对G3回升。G2仅789人，G3与G2差异未明确。无连续曲线，暂列中段低谷，需重点复核。",
    ),
    "high fat dairy products": (
        "Review",
        2,
        [],
        "G2最低，G3高于G2，G4又回落。RCS中心段先升后略降，不支持G2低谷。仅保留G2观察窗口，暂不定义得分区间。",
    ),
    "fish and other seafood": (
        "Encouraged",
        4,
        [4],
        "正摄入各级方向均为负，G4最低。G2仅386人，G4与G3差异不明确。沿用G4下界，边界依据较弱。",
    ),
    "eggs": (
        "Encouraged",
        3,
        [3],
        "G2接近G1，G3较低，G3与G2的区间跨零。暂取最高级，不能断言存在突变点。",
    ),
    "sweetened beverages": (
        "Discouraged",
        1,
        [1],
        "G2至G4均高于G1，G2和G4接近，G3局部回落。RCS上升。保留问卷记录零摄入，避免中间挖空。",
    ),
    "margarine": (
        "Discouraged",
        2,
        [1, 2, 3],
        "G1至G3接近，G4高于G1和G3。无RCS，暂取G3上界，无依据要求最低正摄入。",
    ),
    "low fat dairy products": (
        "Encouraged",
        3,
        [3, 4, 5],
        "G3和G5均低于G1，G4回升但仍为负。RCS下降，G5与G3差异不明确。暂以G3下界起算，保留G4，重点复核。",
    ),
    "snacks and pastries": (
        "Discouraged",
        2,
        [1, 2],
        "G1与G2接近，G3起逐级升高。G3相对G2已升高，连续曲线上升，取G2上界。",
    ),
}


def check(v, msg):
    if not v:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def liver(d):
    return d[(d.organ == "liver") & (~d.alcohol) & (d.model == "model2")].copy()


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    for k in ["grades", "curves", "levels", "pairs", "out", "verify"]:
        ap.add_argument("--" + k, type=Path, required=k != "verify")
    a = ap.parse_args()
    source = {k: sha(getattr(a, k)) for k in ["grades", "curves", "levels", "pairs"]}
    check(
        source["grades"]
        == "be6952f80ce6934c5e4865663b26b1e650f2d06bb6b434eac616e796eb5fa780"
        and source["curves"]
        == "6237b7f95975ed05214bb91f9084db9838b1aec2cb38aab5a9f866a1812abd7d",
        "V10b3",
    )
    g = liver(read(a.grades))
    l = liver(read(a.levels))
    p = liver(read(a.pairs))
    c = read(a.curves)
    c = c[c.organ == "liver"]
    check(
        len(g) == len(l) == 37
        and len(p) == 60
        and set(g.food_group) == set(RULES)
        and set(c.food_group_variable) == set(g[g.available].food_group_variable)
        and c.food_group_variable.nunique() == 4,
        "coverage",
    )
    for field in [
        "n",
        "lower_intake",
        "upper_intake",
        "median_intake",
        "beta_vs_G1",
        "ci_low_vs_G1",
        "ci_high_vs_G1",
    ]:

        def arr(d):
            return d.sort_values(["food_group_variable", "grade"])[field].to_numpy()

        np.testing.assert_allclose(arr(l), arr(g), rtol=0, atol=1e-12, equal_nan=True)
    reviews = []
    details = []
    notes = [
        "# 肝脏九项食物复核 · MYTH V10c-1",
        "开发样本 18,448 人。Model 2，五次插补。G1 为参照，等级区间为名义 95% CI。RCS 以 G1 中位数为参照，没有曲线置信带。单位为份/日。只列观察性候选，不构成膳食建议。",
        "[MYTH 原文](https://doi.org/10.1038/s41538-026-01048-3) 第 11 页及图 3C 提供范围确定框架。以下等级合并、开闭边界和复核状态均为 MAOD 人工提案。等级切点沿用 Step 03，等号归较低等级。缺失保持缺失。",
    ]
    for food, (cat, m, keep, why) in RULES.items():
        h = g[g.food_group == food].sort_values("grade").copy()
        v = h.food_group_variable.iloc[0]
        u = c[c.food_group_variable == v]
        q = p[p.food_group == food]
        check(h[h.minimum_beta].grade.tolist() == [m] and h.n.sum() == 18448, food)
        check(
            set(zip(q.reference_grade, q.comparison_grade))
            == set(itertools.combinations(h.grade, 2)),
            food,
        )
        for z in q.itertuples():
            check(
                z.m == 5
                and abs(
                    z.beta
                    - (
                        h.beta_vs_G1.iloc[z.comparison_grade - 1]
                        - h.beta_vs_G1.iloc[z.reference_grade - 1]
                    )
                )
                < 1e-12
                and z.ci_low <= z.beta <= z.ci_high,
                food,
            )
            if z.reference_grade == 1:
                np.testing.assert_allclose(
                    [z.ci_low, z.ci_high],
                    h[["ci_low_vs_G1", "ci_high_vs_G1"]].iloc[z.comparison_grade - 1],
                    atol=1e-12,
                    rtol=0,
                )
        t = l[l.food_group == food].sort_values("grade")
        cuts = sorted(set(t.iloc[0][f"quintile_{i}"] for i in range(0, 101, 20)))[:-1]
        if len(cuts) == len(h):
            cuts = cuts[1:]
        check(
            len(cuts) == len(h) - 1
            and all(
                h.upper_intake.iloc[i] <= x < h.lower_intake.iloc[i + 1]
                for i, x in enumerate(cuts)
            ),
            food + " boundary",
        )
        lo = cuts[min(keep) - 2] if keep and min(keep) > 1 else None
        hi = cuts[max(keep) - 1] if keep and max(keep) < len(h) else None
        rule = (
            "待判"
            if not keep
            else (
                "x = 0"
                if hi == 0
                else (
                    f"x ≤ {hi}"
                    if lo is None
                    else (f"x > {lo}" if hi is None else f"{lo} < x ≤ {hi}")
                )
            )
        )
        h["rcs_at_median"] = np.nan
        if len(u):
            for j, row in h.iterrows():
                ix = (u.intake - row.median_intake).abs().idxmin()
                check(abs(u.intake[ix] - row.median_intake) < 1e-10, food)
                h.loc[j, "rcs_at_median"] = u.delta_gap[ix]
        details.append(h)
        reviews.append(
            dict(
                food=food,
                category=cat,
                min_grade=m,
                candidate_grades="|".join(map(str, keep)),
                candidate_rule=rule,
                lower_exclusive=lo,
                upper_inclusive=hi,
                nonlinear_p=h.nonlinear_p_value.iloc[0],
                reason=why,
                status="open" if not keep else "proposed",
            )
        )
        notes.extend(
            [
                "",
                f"## {food} · {cat} · {rule}",
                why,
                (
                    "无可用 RCS。"
                    if u.empty
                    else f"非线性 P = {h.nonlinear_p_value.iloc[0]:.4f}。"
                ),
                "",
                "|等级|人数|观测范围|β（95% CI）|中位数处 RCS|",
                "|---|---:|---|---|---:|",
            ]
        )
        for r in h.itertuples():
            e = (
                "0（参照）"
                if r.grade == 1
                else f"{r.beta_vs_G1:.4f} [{r.ci_low_vs_G1:.4f}, {r.ci_high_vs_G1:.4f}]"
            )
            y = "—" if u.empty else f"{r.rcs_at_median:.4f}"
            notes.append(
                f'|G{r.grade}{" ★" if r.minimum_beta else ""}|{r.n}|{r.lower_intake:.5g}–{r.upper_intake:.5g}|{e}|{y}|'
            )
        notes.extend(["", "★ 标出最低 β 等级。直接比较如下。", ""])
        for z in q.itertuples():
            notes.append(
                f"- G{z.comparison_grade} − G{z.reference_grade} 为 {z.beta:.4f} [{z.ci_low:.4f}, {z.ci_high:.4f}]，BH q = {z.q:.4g}"
            )
    a.out.mkdir(exist_ok=True, parents=True)
    out = a.verify or Path(tempfile.mkdtemp(dir=a.out, prefix="V10c1_"))
    files = {"review.md": ("\n".join(notes) + "\n").encode()}
    for name, d in [
        ("decisions", pd.DataFrame(reviews)),
        ("grades", pd.concat(details)),
        (
            "pairs",
            p[
                [
                    "food_group",
                    "reference_grade",
                    "comparison_grade",
                    "beta",
                    "ci_low",
                    "ci_high",
                    "p_value",
                    "q",
                ]
            ],
        ),
    ]:
        files[name + ".csv"] = d.to_csv(index=False).encode("utf-8-sig")
    audit = dict(
        step="V10c-1",
        version="v2.0-candidate",
        status="PASSED",
        script=sha(Path(__file__)),
        inputs=source,
        finalized=False,
        scored=False,
        counts=dict(
            pd.Series([r["category"] for r in reviews]).value_counts().to_dict()
        ),
        hashes={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    files["audit.json"] = json.dumps(audit, indent=2).encode()
    for k, v in files.items():
        if not a.verify:
            with (out / k).open("xb") as f:
                f.write(v)
        check((out / k).read_bytes() == v, k)
    print("Output", out)
    print(
        "V10c-1",
        "verification" if a.verify else "generation",
        "PASSED",
        audit["counts"],
    )


if __name__ == "__main__":
    main()
