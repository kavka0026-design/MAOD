"""V12a: adapted 17-group hPDI with matched UKB comparisons. See doi:10.1038/s41514-025-00306-0 and PMC10051114. Outputs stay on server."""

import scipy
import sys
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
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


class AuditError(ValueError):
    pass


def check(ok, msg):
    if not ok:
        raise AuditError(msg)


ORGANS = [
    "liver",
    "adipose",
    "pancreas",
    "kidney",
    "intestine",
    "muscle",
    "artery",
    "immune",
]
PINS = {
    "groups": (
        "liver_paper_v2_20260906/01_food_206_34_decoded/food_groups_34_after_webq_qc.csv",
        "03c5271b1b545a50bfd56763231dec4ce25c7a7c07a34ac2f1688a3e4f15be61",
    ),
    "items": (
        "liver_paper_v2_20260906/01_food_206_34_decoded/food_items_206_after_webq_qc.csv",
        "5542ef7a5d772cd354e51175f989205b4a5732424a0f8b53db1d0580fedf2248",
    ),
    "manifest": (
        "liver_paper_v2_20260906/01_food_206_34_decoded/food_item_decoder_manifest.csv",
        "253321d0b8d1f96fc9a0f5e82661e517cf222501909e8ee48b23ed1526188418",
    ),
    "sex": (
        "liver_paper_v2_20260906/00_webq_qc_corrected/webq_qc_participants.csv",
        "c216f90ecd3513922aeab1f7bdcf749f18ad617b311165e411b7251cefa017cb",
    ),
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
    "membership": (
        "phase2/11d4_pmkvb16z/cohort_membership.csv.gz",
        "32cad3fd0503cb8d48ece702958ca10ff6439d853104d7d0e089b64a96b8a92b",
    ),
}
DASH = "DASH_WebQ"
AMED = "aMED_WebQ"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(p, cols=None):
    d = pd.read_csv(
        p,
        usecols=None if cols is None else ["eid"] + list(cols),
        dtype={"eid": str},
        low_memory=False,
    )
    check(
        d.eid.is_unique and d.eid.str.fullmatch("[0-9]+", na=False).all(), "invalid eid"
    )
    return d.set_index("eid")


def aligned(d, idx):
    check(len(d) == len(idx) and idx.isin(d.index).all(), "cohort mismatch")
    return d.loc[idx]


def bh(values):
    p = np.asarray(values, float)
    check(np.all((p >= 0) & (p <= 1)), "bad P")
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate(
        (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1]
    )[::-1]
    return q


def solve(a, y):
    check(
        len(y) > a.shape[1] and np.linalg.matrix_rank(a) == a.shape[1], "rank deficient"
    )
    q, r = np.linalg.qr(a, mode="reduced")
    left = np.linalg.solve(r, q.T)
    b = left @ y
    e = y - a @ b
    return b, left * e, (left**2).sum(axis=1) * (e @ e) / (len(y) - len(b))


def vif(a):
    x = a[:, 1:]
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    corr = z.T @ z / len(x)
    v = np.diag(np.linalg.inv(corr))
    check(np.isfinite(v).all() and min(v) >= 1 - 1e-7, "VIF")
    return v


def holm(p):
    p = np.asarray(p, float)
    idx = np.argsort(p)
    adj = np.empty_like(p)
    adj[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return adj


HP = "hPDI17_WebQ_adapted"
LABELS = ["MAOD", "DASH", "aMED", "hPDI17"]
MODELS = dict(
    A=[0],
    B=[1],
    C=[2],
    D=[0, 1],
    E=[0, 2],
    F=[0, 1, 2],
    G=[3],
    H=[0, 3],
    I=[0, 1, 2, 3],
)
MAP = {
    "whole": "whole_grains",
    "fruit": "berries citrus_fruits other_fruits",
    "vegetables": "green_leafy_vegetables red_orange_vegetables other_vegetables",
    "nuts": "nuts",
    "legumes": "legumes",
    "tea_coffee": "tea coffee",
    "juice": "fruit_juices",
    "refined": "refined_grains",
    "potatoes": "potatoes",
    "sweet_drinks_proxy": "sweetened_beverages",
    "dessert_proxy": "snacks_and_pastries",
    "animal_fat_proxy": "butter",
    "dairy": "low_fat_dairy_products high_fat_dairy_products",
    "eggs": "eggs",
    "seafood": "fish_and_other_seafood",
    "meat": "red_meats processed_meats poultry organ_meats",
    "misc_animal_proxy": "pizza",
}
VER = "v2.0-candidate"
V11 = "V11b_4bozefxq"
PINS["traditional"] = (
    "phase2/12_dash_amed_v2_klm9z30e/benchmark_scores.csv.gz",
    "6e41634d6f3d7b22df11a8e739a1c0780174ad354070e3db6025e557bde64a14",
)


def build(food):
    pts = pd.DataFrame(index=food.index)
    thresholds = []
    for i, (group, cols) in enumerate(MAP.items()):
        names = ["fg_" + x + "_servings_day" for x in cols.split()]
        data = food[names]
        check(
            not (data < 0).any().any() and not np.isinf(data.to_numpy(float)).any(),
            group,
        )
        x = data.sum(axis=1, min_count=len(names))
        z = x.dropna()
        check(len(z) and z.max() > 0, group)
        # Five ranks: zero plus four positive-intake quartiles; do not split ties.
        cuts = z[z > 0].quantile([0.25, 0.50, 0.75]).tolist()
        q = 1 + (x > 0).astype(float)
        for t in cuts:
            q += (x > t).astype(float)
        pts[group] = (q if i < 6 else 6 - q).where(x.notna())
        check(
            pts[group].nunique() > 1 and pts[group].dropna().between(1, 5).all(), group
        )
        thresholds.append(
            dict(
                group=group,
                columns="|".join(names),
                direction="positive" if i < 6 else "reverse",
                n=len(z),
                zero=int((z == 0).sum()),
                missing=int(x.isna().sum()),
                positive_q25=cuts[0],
                positive_q50=cuts[1],
                positive_q75=cuts[2],
                distinct_levels=pts[group].nunique(),
            )
        )
    return pts, pd.DataFrame(thresholds)


def compare(raw, frames, outcome):
    check(
        len(frames) == 5
        and all(
            d.index.equals(raw.index)
            and d[outcome].equals(frames[0][outcome])
            and not d.isna().any().any()
            for d in frames
        ),
        "MICE alignment",
    )
    check((raw.std() > 0).all() and not raw.isna().any().any(), "score variation")
    x = ((raw - raw.mean()) / raw.std()).to_numpy(float)
    y = frames[0][outcome].to_numpy(float)
    levels = category_levels(frames, sorted(CATEGORICAL))
    fits = []
    vifs = []
    for i, d in enumerate(frames, 1):
        z = covariate_matrix(d, MODEL1 + MODEL2_EXTRA, levels)
        check(np.isfinite(z).all() and np.isfinite(y).all(), "design")
        work = {}
        for model, ids in MODELS.items():
            X = np.column_stack([z, x[:, ids]])
            b, psi, _ = solve(X, y)
            for j, k in enumerate(ids, start=z.shape[1]):
                work[model, k] = (b[j], psi[j])
                fits.append(
                    dict(
                        model=model,
                        term=LABELS[k],
                        imputation=i,
                        beta=b[j],
                        variance=psi[j] @ psi[j],
                    )
                )
            if model == "I":
                for label, val in zip(LABELS, vif(X)[-4:]):
                    vifs.append(dict(term=label, imputation=i, vif=val))
        for k in (1, 2, 3):
            a, u = work["A", 0]
            b, v = work["ABCG"[k], k]
            fits.append(
                dict(
                    model="paired_single",
                    term="MAOD_minus_" + LABELS[k],
                    imputation=i,
                    beta=a - b,
                    variance=(u - v) @ (u - v),
                )
            )
    per = pd.DataFrame(fits)
    pooled = []
    for (m, t), g in per.groupby(["model", "term"], sort=False):
        p = rubin(g.beta, g.variance)
        check(
            p["m"] == 5
            and p["ci_low"] < p["beta"] < p["ci_high"]
            and 0 <= p["p_value"] <= 1,
            "pool",
        )
        pooled.append(dict(model=m, term=t, **p))
    return pd.DataFrame(pooled), per, pd.DataFrame(vifs)


def run(root, out):
    base = root / VER / "outputs" / V11
    info = json.loads((base / "audit.json").read_bytes())
    check(
        info["status"] == "PASSED"
        and info["version"] == VER
        and info["step"] == "V11b"
        and info["script"]
        == "7407103c34de5cdc59b0cc41858105b01cc0dbfbc6847ffaedccff6495bc2bd0",
        "V11b",
    )
    ma = base / "eight_organ_scores.csv.gz"
    check(sha(ma) == info["hashes"][ma.name], "MAOD")
    paths = {}
    for k, (rel, pin) in PINS.items():
        if k not in ["groups", "membership", "traditional"] and k[:-1] not in ORGANS:
            continue
        p = root / "outputs" / rel
        check(sha(p) == pin, k)
        paths[k] = p
    check(len(paths) == 43, "paths")
    member = read(paths["membership"])
    idx = member.index
    dev = idx[member.cohort == "development"]
    check(len(idx) == 185026 and len(dev) == 18448, "membership")
    food = aligned(read(paths["groups"]), idx)
    pts, thresholds = build(food)
    scores = aligned(read(paths["traditional"]), idx)[[DASH, AMED]]
    scores[HP] = pts.sum(axis=1, min_count=17)
    check(scores[HP].dropna().between(17, 85).all(), "hPDI range")
    all_scores = aligned(read(ma), idx).join(scores)
    common = all_scores.dropna().index
    check(
        len(common) == 183534
        and set(common) == set(idx[member.complete_all_eight == 1]),
        "common mask",
    )
    sample = dev[dev.isin(common)]
    check(len(sample) == 18302, "development common")
    for name, data in [("hpdi_points", pts), ("traditional_scores", scores)]:
        p = out / (name + ".csv.gz")
        data.astype("Int64").to_csv(p, compression="gzip")
        reread = aligned(read(p), idx)
        check(
            data.columns.equals(reread.columns)
            and np.array_equal(
                data.to_numpy(float), reread.to_numpy(float), equal_nan=True
            ),
            "readback",
        )
    thresholds.to_csv(out / "thresholds.csv", index=False)
    summaries = []
    for cohort in ["all", "development", "outside_development"]:
        part = scores if cohort == "all" else scores.loc[member.cohort == cohort]
        for k in part:
            x = part[k].dropna()
            summaries.append(
                dict(
                    cohort=cohort,
                    score=k,
                    n=len(x),
                    missing=len(part) - len(x),
                    mean=x.mean(),
                    sd=x.std(),
                    minimum=x.min(),
                    maximum=x.max(),
                )
            )
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    print("Scoring PASSED", len(common), len(sample))
    tables = [[], [], []]
    corr = []
    for o in ORGANS:
        y = o + "_z_age_gap"
        raw = all_scores.loc[sample, ["MAOD_v2_" + o, DASH, AMED, HP]].copy()
        raw.columns = LABELS
        frames = [
            aligned(read(paths[o + str(i)], MODEL1 + MODEL2_EXTRA + [y]), dev).loc[
                sample
            ]
            for i in range(1, 6)
        ]
        for store, d in zip(tables, compare(raw, frames, y)):
            store.append(d.assign(organ=o, n=len(raw)))
        rho = raw.corr(method="spearman")
        for j, a in enumerate(LABELS):
            for b in LABELS[j + 1 :]:
                corr.append(
                    dict(organ=o, score1=a, score2=b, rho=rho.loc[a, b], n=len(raw))
                )
        print(o, len(raw), "OK")
    pool, per, vs = [pd.concat(t, ignore_index=True) for t in tables]
    check((len(pool), len(per), len(vs)) == (160, 800, 160), "model grid")
    pool["adjusted_p"] = np.nan
    sec = pool.organ != "liver"
    contrast = pool.model == "paired_single"
    for _, g in pool[sec & ~contrast].groupby(["model", "term"]):
        check(len(g) == 7, "secondary family")
        pool.loc[g.index, "adjusted_p"] = bh(g.p_value)
    pool.loc[sec & contrast, "adjusted_p"] = bh(pool.loc[sec & contrast, "p_value"])
    pool.loc[~sec & contrast, "adjusted_p"] = holm(pool.loc[~sec & contrast, "p_value"])
    pool["adjustment"] = np.where(
        sec, np.where(contrast, "BH21", "BH7"), np.where(contrast, "Holm3", "nominal")
    )
    for name, d in dict(
        pooled=pool,
        individual_models=pool[pool.model.isin(["A", "B", "C", "G"])],
        paired_contrasts=pool[contrast],
        liver=pool[~sec],
        per_imputation=per,
        vif_I=vs,
        correlations=pd.DataFrame(corr),
    ).items():
        d.to_csv(out / (name + ".csv"), index=False)
    print(
        pool.loc[
            ~sec,
            ["model", "term", "beta", "ci_low", "ci_high", "p_value", "adjusted_p"],
        ].to_string(index=False)
    )
    audit = dict(
        status="PASSED",
        step="V12a",
        version=VER,
        script=sha(Path(__file__)),
        v11b=sha(base / "audit.json"),
        inputs={k: PINS[k][1] for k in paths},
        n=len(sample),
        common=len(common),
        models=MODELS,
        labels=LABELS,
        method="Development only; sample SD, HC0, Rubin m=5. Signed paired single-model contrasts. No selection correction.",
        hashes={p.name: sha(p) for p in out.iterdir()},
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2))


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--verify", type=Path)
    a = ap.parse_args()
    base = a.root.resolve() / VER / "outputs"
    if a.verify:
        out = a.verify.resolve()
        check(out.parent == base and out.name.startswith("V12a_"), "path")
        info = json.loads((out / "audit.json").read_bytes())
        check(
            info["status"] == "PASSED"
            and info["script"] == sha(Path(__file__))
            and len(info["hashes"]) == 11
            and all(
                Path(k).name == k and sha(out / k) == v
                for k, v in info["hashes"].items()
            ),
            "manifest",
        )
        print("V12a verification PASSED", out)
        return
    out = Path(tempfile.mkdtemp(prefix="V12a_", dir=base))
    print("Output", out, flush=True)
    run(a.root.resolve(), out)
    print("V12a PASSED")


if __name__ == "__main__":
    main()
