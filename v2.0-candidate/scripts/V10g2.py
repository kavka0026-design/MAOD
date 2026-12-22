"""V10g-2 | Fixed MAOD scores, same-organ development associations.
Standalone. Uses frozen V10g-1 input checks, covariate encoding and Rubin pooling."""

from itertools import combinations
import sys, os, platform, tempfile, scipy
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


MODEL1 = [
    "total_energy_kcal_day",
    "age_at_recruitment",
    "sex",
    "ethnicity_broad",
    "townsend_deprivation_index",
    "education_years",
    "smoking_status",
    "physical_activity_met_min_week",
    "bmi",
]
MODEL2_EXTRA = [
    "hypertension_history",
    "diabetes_history",
    "cerebrovascular_disease_history",
    "other_cardiovascular_disease_history",
]
CATEGORICAL = {"sex", "ethnicity_broad", "smoking_status"}


def rubin(q, u):
    q = np.asarray(q, float)
    u = np.asarray(u, float)
    good = np.isfinite(q) & np.isfinite(u) & (u >= 0)
    q, u = q[good], u[good]
    m = len(q)
    if m == 0:
        return dict(
            m=0,
            beta=np.nan,
            se=np.nan,
            df=np.nan,
            statistic=np.nan,
            p_value=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            within_variance=np.nan,
            between_variance=np.nan,
            total_variance=np.nan,
            fraction_missing_information=np.nan,
        )
    qbar = float(q.mean())
    ubar = float(u.mean())
    b = float(q.var(ddof=1)) if m > 1 else 0.0
    total = ubar + (1.0 + 1.0 / m) * b
    se = math.sqrt(max(total, 0.0))
    if b > 0 and ubar > 0 and m > 1:
        r = (1.0 + 1.0 / m) * b / ubar
        df = float((m - 1) * (1.0 + 1.0 / r) ** 2)
    else:
        df = np.inf
    statistic = qbar / se if se > 0 else np.nan
    if np.isfinite(statistic):
        if np.isfinite(df):
            pval = float(2 * stats.t.sf(abs(statistic), df))
            crit = float(stats.t.ppf(0.975, df))
        else:
            pval = float(2 * stats.norm.sf(abs(statistic)))
            crit = float(stats.norm.ppf(0.975))
    else:
        pval, crit = np.nan, np.nan
    fmi = ((1.0 + 1.0 / m) * b / total) if total > 0 else 0.0
    return dict(
        m=m,
        beta=qbar,
        se=se,
        df=df,
        statistic=statistic,
        p_value=pval,
        ci_low=qbar - crit * se,
        ci_high=qbar + crit * se,
        within_variance=ubar,
        between_variance=b,
        total_variance=total,
        fraction_missing_information=fmi,
    )


def category_levels(datasets, columns):
    ans = {}
    for col in columns:
        vals = (
            pd.concat([d[col] for d in datasets], ignore_index=True).dropna().unique()
        )
        ans[col] = sorted(vals.tolist())
    return ans


def covariate_matrix(df, covariates, cat_levels):
    parts = [pd.DataFrame({"intercept": np.ones(len(df))}, index=df.index)]
    for col in covariates:
        if col in cat_levels:
            s = pd.Categorical(df[col], categories=cat_levels[col])
            parts.append(
                pd.get_dummies(s, prefix=col, drop_first=True, dtype=float).set_axis(
                    df.index
                )
            )
        else:
            z = pd.to_numeric(df[col], errors="coerce")
            if z.isna().any():
                raise ValueError(f"missing covariate after MICE: {col}")
            if set(z.unique()).issubset({0, 1}):
                parts.append(z.astype(float).to_frame(col))
            else:
                sd = z.std(ddof=0)
                parts.append(((z - z.mean()) / (sd if sd else 1.0)).to_frame(col))
    return pd.concat(parts, axis=1).to_numpy(float)


VERSION = "v2.0-candidate"
N = dict(
    liver=8, adipose=6, pancreas=9, kidney=7, intestine=6, muscle=3, artery=5, immune=5
)
RULES = "V10c_l8eoztib"
SCORES = "V10f_08dtmtdk"
PINS = {
    "liver1": (
        "liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5/liver_modeling_table_imputed_01.csv.gz",
        "9233311217791aacb4c8e71164bd0d63296349d8ca1954a8d2932f921c1dd8f4",
    ),
    "liver2": (
        "liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5/liver_modeling_table_imputed_02.csv.gz",
        "0d72e6a234b019bf93d2678ffd9b3f6931d22c8b4bebffe1b6be9ab2d9eac81e",
    ),
    "liver3": (
        "liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5/liver_modeling_table_imputed_03.csv.gz",
        "b1e517dd887d2572ecc600f327a7e3c31355cf32cebac2fe38a65b3b162a0751",
    ),
    "liver4": (
        "liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5/liver_modeling_table_imputed_04.csv.gz",
        "f6a9cab732d0fd319ab4e6f712a1b36a0451c58f84a3f09447d80db1e379a105",
    ),
    "liver5": (
        "liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5/liver_modeling_table_imputed_05.csv.gz",
        "594b6161353a8928b12f691e2ec3169d78ce90965b5dd4af3e25490f04f01bd2",
    ),
    "adipose1": (
        "adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5/adipose_modeling_table_imputed_01.csv.gz",
        "aa91af41b34b8c60cdcfafc0fe442cdb5bacc76778ad79dc47172a6b9877cdb1",
    ),
    "adipose2": (
        "adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5/adipose_modeling_table_imputed_02.csv.gz",
        "f218c93268c1d818198f61ff07ac14899709539e3e85d0101b3d6630f912d9ff",
    ),
    "adipose3": (
        "adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5/adipose_modeling_table_imputed_03.csv.gz",
        "1709df6f5eccf1d2f5e48fca86c3cfd6e7f2528e3154dd00cfc0a04c5a10cb82",
    ),
    "adipose4": (
        "adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5/adipose_modeling_table_imputed_04.csv.gz",
        "f667d280375ed67abcd33ea47c861289f233043d849e3ef2c4d251c2b26adb20",
    ),
    "adipose5": (
        "adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5/adipose_modeling_table_imputed_05.csv.gz",
        "6c3c900a20f537f9c4d2cee0f2385951ca4e7608b695558926006ab0d0ffbb9f",
    ),
    "pancreas1": (
        "pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5/pancreas_modeling_table_imputed_01.csv.gz",
        "bf658c94659a5634cfa139a4c7fe770c802bc4b64b4f8c8aac8aec1f89d4cf53",
    ),
    "pancreas2": (
        "pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5/pancreas_modeling_table_imputed_02.csv.gz",
        "cef9f29e708d57b20347fc741c2e5292e970f315c3db3bf5a3fc986601e72fae",
    ),
    "pancreas3": (
        "pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5/pancreas_modeling_table_imputed_03.csv.gz",
        "c38409344baa571e9999f54e89d282cc6abefd70bf321c2388718330d3c8679d",
    ),
    "pancreas4": (
        "pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5/pancreas_modeling_table_imputed_04.csv.gz",
        "87eb5fc8062d195cc69b166c8d22d01d91614c1eabff6bc9d5cfc674d616a6be",
    ),
    "pancreas5": (
        "pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5/pancreas_modeling_table_imputed_05.csv.gz",
        "a49cb4feb3cdc4d280ffca12b2c30d1e5d622307112e7b3aff4640aebadd9367",
    ),
    "kidney1": (
        "kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5/kidney_modeling_table_imputed_01.csv.gz",
        "1c6f75e3c6a4f65d36d6f2e53bf664bae971079d998c04df587d2a311e9a8fe0",
    ),
    "kidney2": (
        "kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5/kidney_modeling_table_imputed_02.csv.gz",
        "2a08b40aa17464e00b62f4227e1e16afe39fbb868220efa6fc802dacff7554a2",
    ),
    "kidney3": (
        "kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5/kidney_modeling_table_imputed_03.csv.gz",
        "db678ce6d8c8974b3891d6ecda7e269a5d9c9a3acad332fec219e3ae415924ae",
    ),
    "kidney4": (
        "kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5/kidney_modeling_table_imputed_04.csv.gz",
        "66fbcf23abe8333e48c1aed3d3b91225e51b8163d9038df2e6b79635ddabbf75",
    ),
    "kidney5": (
        "kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5/kidney_modeling_table_imputed_05.csv.gz",
        "5ed24c3c1e47496ee98336e79af9b090401ccfebd8e0f633e4e5488d13123608",
    ),
    "intestine1": (
        "intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5/intestine_modeling_table_imputed_01.csv.gz",
        "3ad369397c1cda4d066b4a96191d5cdb059a529b32278c6a5b95495ec8af8560",
    ),
    "intestine2": (
        "intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5/intestine_modeling_table_imputed_02.csv.gz",
        "d12b83bfc01deca67a5a1e3e76c65c63ce2774ec45872d2334ee8c792b09e0fd",
    ),
    "intestine3": (
        "intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5/intestine_modeling_table_imputed_03.csv.gz",
        "bc22dd656efbcd15e4a201cf6288b830c506f36a5fdbb3d5395588df104a8b60",
    ),
    "intestine4": (
        "intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5/intestine_modeling_table_imputed_04.csv.gz",
        "2f54e941f3a93445cc25fe03b10784b10c531b1541a8253e6447468671449aae",
    ),
    "intestine5": (
        "intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5/intestine_modeling_table_imputed_05.csv.gz",
        "bf19322e7540600943ca25134be74329849d13f13fd8b3b8971ff6c5ffb6672f",
    ),
    "muscle1": (
        "muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5/muscle_modeling_table_imputed_01.csv.gz",
        "ab3f67456f3b7397d608f788d27cd7db6d813355e0c1fe3ea5b7904d21e7d958",
    ),
    "muscle2": (
        "muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5/muscle_modeling_table_imputed_02.csv.gz",
        "9fc907824bf46abd86279e4e7c6321b92ea257f3327cb5928f58c5a41393f6a4",
    ),
    "muscle3": (
        "muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5/muscle_modeling_table_imputed_03.csv.gz",
        "dee62b0f2f86502a3c8375adc7ce22199d8a0ed984179666c856d6eaf7bd9d9a",
    ),
    "muscle4": (
        "muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5/muscle_modeling_table_imputed_04.csv.gz",
        "a64209c1f7fe0e9b707393f6828aba04039a07ffffb4d1fa5db39ea602ee6fec",
    ),
    "muscle5": (
        "muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5/muscle_modeling_table_imputed_05.csv.gz",
        "89d8c069a4e2e3a15b21f6ce098b3d014777e88bf207f688f16a40ffa71c9f3c",
    ),
    "artery1": (
        "artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5/artery_modeling_table_imputed_01.csv.gz",
        "f47fb0652f8eba83f5657b704b532ce40b3de6229cd51e64b2635ecbd8719746",
    ),
    "artery2": (
        "artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5/artery_modeling_table_imputed_02.csv.gz",
        "b8d3ec9ca9e2b368af66c5c07380755766e1b6b3e4817fe112a6d07a68aff6b9",
    ),
    "artery3": (
        "artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5/artery_modeling_table_imputed_03.csv.gz",
        "6feb6f9ef87d1c358fc6b0e83be0e51f7a4ed29c1f074032a77428a35a21c29e",
    ),
    "artery4": (
        "artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5/artery_modeling_table_imputed_04.csv.gz",
        "e89284320f528c2e9115eac477976247dfc8227ebd1f632614c72171399226a8",
    ),
    "artery5": (
        "artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5/artery_modeling_table_imputed_05.csv.gz",
        "6e15d1b7b272fbf89d084a12fda73caee611db45df2a48449bf8dec4e30c71d0",
    ),
    "immune1": (
        "immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5/immune_modeling_table_imputed_01.csv.gz",
        "e5555407bc109196a67dd2a17da4f81ed965a29062ef6a80564d4e29c3b2d473",
    ),
    "immune2": (
        "immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5/immune_modeling_table_imputed_02.csv.gz",
        "905cefb805223f47ee9e4170d8854e6e1680954bf97497f3b65c7e56e35d0cd2",
    ),
    "immune3": (
        "immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5/immune_modeling_table_imputed_03.csv.gz",
        "80dd90e36ff2f78c6a6f6f16d01154d66e78c5211bdcd31c0c3037055389fffa",
    ),
    "immune4": (
        "immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5/immune_modeling_table_imputed_04.csv.gz",
        "6a880cd506f71b8a975afaceed02d68baf55741828f128ebd96582a159375a60",
    ),
    "immune5": (
        "immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5/immune_modeling_table_imputed_05.csv.gz",
        "52db8ed8c398028c9a9ecff89aa49866e57d3f3e84b573eedb83ee9fae2ce79a",
    ),
}
UP = {
    "status": "PASSED",
    "step": "V10c",
    "version": "v2.0-candidate",
    "prior": "dfda598e36d23690c3c7bd42456630da0e70ae9d14b8851e0b12a7a72c775442",
    "script": "687eeea379a2e34e0e7af0047ebd901339e209f8d6b30ca646dbc59670849b9d",
    "components": 49,
    "grades": 198,
    "intervals": 200,
    "scored": False,
    "hashes": {
        "decisions_72.csv": "8e6a5df2c0e1e1e9a0f0b5ca513ace0d3a8f07b486b5a2f3b115af609a44be25",
        "rules_49.csv": "1a073b679890b495c4729c984973b03a833b8ca482f0bcc5153c52efc9dcd8e5",
        "intervals.csv": "c6c29bc281ac3105781b949141741e467df9431daf5d476deeb591b226de99ad",
        "organ_counts.csv": "1a455db06d1c3b7b206e3f657057d80de98323546490abfd1ded641f32a53a37",
        "rules.json": "e8eeea4b4133a28ebedc42d0008cd29e3bfdcc0454ab6b62aba30bf3e536eda4",
    },
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    h = sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(p, cols=None):
    d = pd.read_csv(p, dtype={"eid": str}, low_memory=False, usecols=cols)
    check(
        len(d) == 18448
        and d.eid.is_unique
        and d.eid.str.fullmatch("[0-9]+", na=False).all(),
        p.name + " identity",
    )
    return d.set_index("eid").sort_index()


def sources(base):
    r = base / RULES
    s = base / SCORES
    files = {}
    for folder in [r, s]:
        p = folder / "audit.json"
        a = json.loads(p.read_bytes())
        files[folder.name + "/audit.json"] = digest(p)
        if folder == r:
            check(a == UP, "V10c mismatch")
        else:
            check(
                all(
                    a[k] == UP[k]
                    for k in [
                        "version",
                        "prior",
                        "script",
                        "components",
                        "grades",
                        "intervals",
                        "status",
                    ]
                )
                and a["step"] == "V10f"
                and a["scored"] is True
                and a["rules"] == UP["hashes"]["rules.json"],
                "V10f mismatch",
            )
            check(
                set(a["hashes"])
                == {
                    "components.csv.gz",
                    "scores.csv.gz",
                    "component_checks.csv",
                    "summary.csv",
                },
                "Score manifest",
            )
        for k, h in a["hashes"].items():
            check(Path(k).name == k and digest(folder / k) == h, k)
            files[folder.name + "/" + k] = h
    rules = pd.read_csv(r / "rules_49.csv").to_dict("records")
    comp = read(s / "components.csv.gz")
    tot = read(s / "scores.csv.gz")
    counts = pd.read_csv(s / "component_checks.csv").set_index(
        "component", verify_integrity=True
    )
    check(
        comp.index.equals(tot.index) and set(tot) == {"MAOD_v2_" + o for o in N},
        "score index",
    )
    names = [x["organ"] + "__" + x["food_group_variable"] for x in rules]
    check(
        len(set(names)) == len(rules) == 49
        and set(names) == set(comp) == set(counts.index),
        "components",
    )
    for k in names:
        x = comp[k]
        check(
            set(x.dropna().unique()) == {0, 1}
            and [int((x == 1).sum()), int((x == 0).sum()), int(x.isna().sum())]
            == counts.loc[k, ["ones", "zeros", "missing"]].tolist(),
            k,
        )
    return rules, comp, tot, files


def bh(p):
    x = np.asarray(p, float)
    order = np.argsort(x)
    q = np.empty(len(x))
    q[order] = np.minimum.accumulate(
        (x[order] * len(x) / np.arange(1, len(x) + 1))[::-1]
    )[::-1].clip(0, 1)
    check(np.all(q >= x - 1e-14) and np.all(np.diff(q[order]) >= 0), "BH")
    return q


def grouping(x):
    vals, cnt = np.unique(x, return_counts=True)
    check(len(vals) >= 4, "Fewer than four observed scores")
    ends = np.r_[0, np.cumsum(cnt)]

    def cost(c):
        sizes = np.diff(ends[[0, *c, len(vals)]])
        return (int(np.sum((4 * sizes - len(x)) ** 2)), c)

    cuts = min(combinations(range(1, len(vals)), 3), key=cost)
    group = np.searchsorted(vals[list(cuts)], x, side="right")
    med = np.array([np.median(x[group == j]) for j in range(4)])
    check(np.all(np.diff(med) > 0), "Invalid medians")
    return group, med


def spline(x):
    a, b, c = np.quantile(x, [0.1, 0.5, 0.9])
    if not a < b < c:
        return None, "repeated_knots"
    pos = lambda t: np.maximum(x - t, 0.0) ** 3
    h = ((pos(a) - pos(c)) / (c - a) - (pos(b) - pos(c)) / (c - b)) / (c - a)
    if np.linalg.matrix_rank(np.column_stack([np.ones(len(x)), x, h])) != 3:
        return None, "rank_deficient"
    return h, "ok"


def estimate(C, Z, y, verify):
    X = np.column_stack([C, Z])
    p = X.shape[1]
    k = Z.shape[1]
    check(np.linalg.matrix_rank(X) == p, "Singular design")
    if verify:
        u, s, v = np.linalg.svd(X, full_matrices=False)
        inv = v.T / s
        b = inv @ (u.T @ y)
        cov = inv @ inv.T
    else:
        q, r = np.linalg.qr(X, mode="reduced")
        b = np.linalg.solve(r, q.T @ y)
        inv = np.linalg.inv(r)
        cov = inv @ inv.T
    e = y - X @ b
    return b[-k:], cov[-k:, -k:] * (e @ e) / (len(y) - p)


def analyze(root, verify):
    base = root / VERSION / "outputs"
    rules, comp, tot, files = sources(base)
    prior = base / "V10g1_hostisdd"
    a = json.loads((prior / "audit.json").read_bytes())
    check(
        a["step"] == "V10g-1"
        and a["status"] == "PASSED"
        and a["version"] == VERSION
        and a["script"]
        == "17b74ca9cadca01d8e16e6555d18b2816c298f0938fcc1d28bcc48f493dc349a"
        and a["rows"]["pooled"] == 147,
        "V10g-1 provenance",
    )
    check(
        len(a["hashes"]) == 7
        and all(
            Path(k).name == k and digest(prior / k) == v for k, v in a["hashes"].items()
        ),
        "V10g-1 files",
    )
    rows = []
    groups = []
    distribution = []
    flow = []
    for o, k in N.items():
        yname = o + "_z_age_gap"
        rr = [r for r in rules if r["organ"] == o]
        names = [o + "__" + r["food_group_variable"] for r in rr]
        xx = comp[names]
        keep = xx.notna().all(axis=1)
        n = int(keep.sum())
        check(
            len(names) == k
            and n == (18302 if o in ("adipose", "intestine") else 18448)
            and np.array_equal(
                xx.sum(axis=1, min_count=k).to_numpy(float),
                tot["MAOD_v2_" + o].to_numpy(float),
                equal_nan=True,
            ),
            o + " score",
        )
        X = xx.loc[keep].to_numpy(float)
        check(np.all((X.sum(0) > 0) & (X.sum(0) < n)), o + " binary variation")
        ds = []
        for i in range(1, 6):
            name, h = PINS[o + str(i)]
            p = root / "outputs" / name
            check(digest(p) == h, "MICE hash " + name)
            files[name] = h
            d = read(p, ["eid", yname] + MODEL1 + MODEL2_EXTRA)
            check(
                d.index.equals(comp.index)
                and not d.isna().any().any()
                and np.isfinite(d[yname]).all(),
                o + " input",
            )
            if i == 1:
                original = d[yname].copy()
            else:
                check(d[yname].equals(original), o + " outcome changed")
            ds.append(d.loc[keep].reset_index(drop=True))
        levels = category_levels(ds, sorted(CATEGORICAL))
        y = ds[0][yname].to_numpy(float)
        x = tot.loc[keep, "MAOD_v2_" + o].to_numpy(float)
        sd = x.std(ddof=1)
        check(
            x.min() == 0 and x.max() == k and sd > 0 and np.all(x == x.astype(int)),
            o + " range",
        )
        group, med = grouping(x)
        labels = []
        for j in range(4):
            sel = group == j
            lo, hi = int(x[sel].min()), int(x[sel].max())
            label = str(lo) if lo == hi else f"{lo}-{hi}"
            labels.append(label)
            groups.append(
                dict(
                    organ=o,
                    group=j + 1,
                    label=label,
                    n=int(sel.sum()),
                    percent=100 * sel.mean(),
                    median_score=med[j],
                    unadjusted_mean_gap=y[sel].mean(),
                    unadjusted_sd_gap=y[sel].std(ddof=1),
                )
            )
        for score in range(k + 1):
            distribution.append(
                dict(
                    organ=o,
                    score=score,
                    n=int((x == score).sum()),
                    percent=100 * (x == score).mean(),
                )
            )
        h, status = spline(x)
        knots = np.quantile(x, [0.1, 0.5, 0.9])
        matrices = {
            (model, i): covariate_matrix(d, cols, levels)
            for model, cols in [("model1", MODEL1), ("model2", MODEL1 + MODEL2_EXTRA)]
            for i, d in enumerate(ds, 1)
        }
        if h is not None and any(
            np.linalg.matrix_rank(np.column_stack([C, x, h])) != C.shape[1] + 2
            for C in matrices.values()
        ):
            h = None
            status = "adjusted_rank_deficient"
        flow.append(
            dict(
                organ=o,
                components=k,
                n=n,
                excluded=18448 - n,
                mean=x.mean(),
                sd=sd,
                p10=knots[0],
                p50=knots[1],
                p90=knots[2],
                rcs_status=status,
            )
        )
        designs = [
            ("continuous", x[:, None], [("per_point", [1]), ("per_SD", [sd])]),
            (
                "group",
                np.eye(4)[group, 1:],
                [(f"G{j+2}_vs_G1", z) for j, z in enumerate(np.eye(3))],
            ),
            ("trend", med[group, None], [("per_group_median_point", [1])]),
        ]
        if h is not None:
            ref = np.flatnonzero(x == 0)[0]
            contrasts = [("nonlinear_1df", [0, 1])]
            for m in np.unique(x)[1:]:
                contrasts.append(
                    (f"score_{int(m)}_vs_0", [m, h[np.flatnonzero(x == m)[0]] - h[ref]])
                )
            designs.append(("rcs", np.column_stack([x, h]), contrasts))
        for (model, i), C in matrices.items():
            check(np.isfinite(C).all(), "Covariates")
            for kind, Z, terms in designs:
                b, cov = estimate(C, Z, y, verify)
                for term, w in terms:
                    beta = float(w @ b)
                    var = float(w @ cov @ w)
                    check(np.isfinite([beta, var]).all() and var > 0, "OLS")
                    rows.append(
                        dict(
                            organ=o,
                            outcome=yname,
                            score="MAOD_v2_" + o,
                            model=model,
                            analysis=kind,
                            term=term,
                            n=n,
                            imputation=i,
                            beta=beta,
                            variance=var,
                            se=math.sqrt(var),
                        )
                    )
        print(o, n, labels, status, flush=True)
    check(files == a["inputs"], "Input hashes differ from V10g-1")
    files[prior.name + "/audit.json"] = digest(prior / "audit.json")
    per = pd.DataFrame(rows)
    out = []
    for keys, g in per.groupby(["organ", "model", "analysis", "term"], sort=False):
        check(g.imputation.tolist() == [1, 2, 3, 4, 5], "Incomplete MI")
        r = g.iloc[0, :7].to_dict()
        r.update(rubin(g.beta, g.variance))
        out.append(r)
    t = pd.DataFrame(out)
    check(
        len(per) == 5 * len(t)
        and (t.m == 5).all()
        and np.isfinite(
            t[["beta", "se", "ci_low", "ci_high", "p_value"]].to_numpy()
        ).all()
        and t.p_value.between(0, 1).all()
        and (t.ci_low < t.beta).all()
        and (t.ci_high > t.beta).all(),
        "Pooling",
    )
    for r in flow:
        for m in ["model1", "model2"]:
            z = t[(t.organ == r["organ"]) & (t.model == m)].set_index("term")
            check(
                len(z)
                == 6
                + (
                    sum(d["n"] > 0 for d in distribution if d["organ"] == r["organ"])
                    if r["rcs_status"] == "ok"
                    else 0
                ),
                "Term count",
            )
            for col in ["beta", "se", "ci_low", "ci_high"]:
                check(
                    np.isclose(
                        z.loc["per_SD", col],
                        r["sd"] * z.loc["per_point", col],
                        rtol=1e-8,
                        atol=1e-10,
                    ),
                    "Scale",
                )
            check(
                abs(z.loc["per_SD", "p_value"] - z.loc["per_point", "p_value"]) < 1e-9,
                "P scale",
            )
    t["q_secondary"] = np.nan
    t["bh_n"] = 0
    use = (t.organ != "liver") & ((t.analysis != "rcs") | (t.term == "nonlinear_1df"))
    for _, g in t[use].groupby(["model", "term"]):
        t.loc[g.index, "q_secondary"] = bh(g.p_value)
        t.loc[g.index, "bh_n"] = len(g)
    key = t[(t.analysis != "rcs") | (t.term == "nonlinear_1df")].copy()
    main = key[(key.model == "model2") & (key.term == "per_point")]
    check(
        len(main) == 8
        and len(key) == 96 + 2 * sum(r["rcs_status"] == "ok" for r in flow),
        "Key counts",
    )
    return (
        dict(
            flow=pd.DataFrame(flow),
            groups=pd.DataFrame(groups),
            distribution=pd.DataFrame(distribution),
            per_imputation=per,
            pooled=t,
            key_estimates=key,
            main=main,
            liver=key[key.organ == "liver"],
            secondary=key[key.organ != "liver"],
        ),
        files,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "MAOD")
    ap.add_argument("--verify", type=Path)
    args = ap.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    base = root / VERSION / "outputs"
    check(base.is_dir() and base.resolve() == base, "output folder")
    out = (
        args.verify.resolve(strict=True)
        if args.verify
        else Path(tempfile.mkdtemp(prefix="V10g2_", dir=base))
    )
    check(out.parent == base and out.name.startswith("V10g2_"), "destination")
    print("Output", out, flush=True)
    tables, files = analyze(root, bool(args.verify))
    report = dict(
        status="PASSED",
        step="V10g-2",
        version=VERSION,
        script=digest(Path(__file__)),
        inputs=files,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        rows={k: len(v) for k, v in tables.items()},
        covariates1=MODEL1,
        extra2=MODEL2_EXTRA,
        categorical=sorted(CATEGORICAL),
        method="Development only. OLS conventional SE; Rubin m=5; nominal CIs. Primary liver model2 per_point. BH per model and endpoint among evaluable secondary organs. Groups minimize squared size deviations without splitting ties, lexicographically first cuts. RCS P10/50/90; omit nonestimable spline.",
        hashes={},
    )
    audit = out / "audit.json"
    for name, t in tables.items():
        p = out / (name + ".csv")
        if not args.verify:
            t.to_csv(p, index=False, encoding="utf-8-sig")
        old = pd.read_csv(
            p, keep_default_na=False, na_values=[""], dtype={"label": str}
        )
        pd.testing.assert_frame_equal(
            old.reset_index(drop=True),
            t.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-7,
            atol=1e-11,
        )
        report["hashes"][p.name] = digest(p)
    if not args.verify:
        audit.write_text(json.dumps(report, indent=2, allow_nan=False))
    check(json.loads(audit.read_bytes()) == report, "Reconstruction or hash mismatch")
    print(report["rows"])
    print("V10g-2 verification PASSED" if args.verify else "V10g-2 PASSED")


if __name__ == "__main__":
    main()
