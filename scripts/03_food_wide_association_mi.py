#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


MODEL1 = [
    "total_energy_kcal_day", "age_at_recruitment", "sex",
    "ethnicity_broad", "townsend_deprivation_index", "education_years",
    "smoking_status", "physical_activity_met_min_week", "bmi",
]
MODEL2_EXTRA = [
    "hypertension_history", "diabetes_history",
    "cerebrovascular_disease_history",
    "other_cardiovascular_disease_history",
]
CATEGORICAL = {"sex", "ethnicity_broad", "smoking_status"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--organ", required=True)
    p.add_argument("--n-imputations", type=int, default=5)
    p.add_argument("--score-col", default="liver_z_age_gap")
    return p.parse_args()


def label_food(col):
    return col.removeprefix("fg_").removesuffix("_servings_day").replace("_", " ")


def bh(values):
    p = np.asarray(values, float)
    out = np.full(len(p), np.nan)
    good = np.isfinite(p)
    if not good.any():
        return out
    idx = np.where(good)[0]
    order = idx[np.argsort(p[idx])]
    ranked = p[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out[order] = np.minimum(adj, 1.0)
    return out


def fit_ols(y, x):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    xtx_inverse = np.linalg.pinv(x.T @ x)
    beta = xtx_inverse @ (x.T @ y)
    resid = y - x @ beta
    rank = np.linalg.matrix_rank(x)
    df = max(len(y) - rank, 1)
    sigma2 = float(resid @ resid / df)
    cov = sigma2 * xtx_inverse
    return beta, cov, df


def rubin(q, u):
    q = np.asarray(q, float)
    u = np.asarray(u, float)
    good = np.isfinite(q) & np.isfinite(u) & (u >= 0)
    q, u = q[good], u[good]
    m = len(q)
    if m == 0:
        return dict(m=0, beta=np.nan, se=np.nan, df=np.nan, statistic=np.nan,
                    p_value=np.nan, ci_low=np.nan, ci_high=np.nan,
                    within_variance=np.nan, between_variance=np.nan,
                    total_variance=np.nan, fraction_missing_information=np.nan)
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
    return dict(m=m, beta=qbar, se=se, df=df, statistic=statistic,
                p_value=pval, ci_low=qbar - crit * se, ci_high=qbar + crit * se,
                within_variance=ubar, between_variance=b, total_variance=total,
                fraction_missing_information=fmi)


def paper_levels(series):
    x = pd.to_numeric(series, errors="coerce")
    observed = x.dropna()
    if observed.nunique() < 2:
        raise ValueError("fewer than two observed intake values")
    breaks = np.quantile(observed, np.linspace(0, 1, 6))
    unique_breaks = np.unique(breaks)
    labels = pd.Series(pd.NA, index=x.index, dtype="Int64")
    if len(unique_breaks) == 2:
        if (observed == 0).any():
            labels.loc[x.notna()] = (x.loc[x.notna()] > 0).astype(int) + 1
            rule = "binary_nonintake_vs_intake"
        else:
            labels.loc[x.notna()] = (
                x.loc[x.notna()] > float(observed.min())
            ).astype(int) + 1
            rule = "binary_lower_vs_higher_observed_intake"
    elif len(unique_breaks) < 6:
        first = float(observed.min()) - max(1.0, abs(float(observed.min())) * 1e-6)
        edges = np.r_[first, unique_breaks]
        labels.loc[x.notna()] = (
            pd.cut(x.loc[x.notna()], bins=edges, labels=False,
                   include_lowest=True).astype(int) + 1
        )
        rule = "unique_quintile_breaks_with_repeated_zero_quintiles_combined"
    else:
        labels.loc[x.notna()] = (
            pd.cut(x.loc[x.notna()], bins=unique_breaks, labels=False,
                   include_lowest=True).astype(int) + 1
        )
        rule = "five_quintile_levels"
    info = []
    for grade in sorted(labels.dropna().astype(int).unique()):
        values = x[labels == grade]
        info.append(dict(
            grade=int(grade), n=int(len(values)), median_intake=float(values.median()),
            lower_intake=float(values.min()), upper_intake=float(values.max()),
            zero_only=bool((values == 0).all()),
        ))
    return labels, pd.DataFrame(info), breaks, rule


def rcs_basis(x, knots):
    x = np.asarray(x, float)
    k1, k2, k3 = np.asarray(knots, float)
    def pc(v, k):
        return np.maximum(v - k, 0.0) ** 3
    nonlinear = ((pc(x, k1) - pc(x, k3)) / (k3 - k1)
                 - (pc(x, k2) - pc(x, k3)) / (k3 - k2))
    basis = np.column_stack([x, nonlinear])
    for j in range(2):
        sd = basis[:, j].std(ddof=0)
        basis[:, j] = (basis[:, j] - basis[:, j].mean()) / (sd if sd else 1.0)
    return basis


def category_levels(datasets, columns):
    ans = {}
    for col in columns:
        vals = pd.concat([d[col] for d in datasets], ignore_index=True).dropna().unique()
        ans[col] = sorted(vals.tolist())
    return ans


def covariate_matrix(df, covariates, cat_levels):
    parts = [pd.DataFrame({"intercept": np.ones(len(df))}, index=df.index)]
    for col in covariates:
        if col in cat_levels:
            s = pd.Categorical(df[col], categories=cat_levels[col])
            parts.append(pd.get_dummies(s, prefix=col, drop_first=True, dtype=float)
                         .set_axis(df.index))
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


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.n_imputations != 5:
        raise ValueError("Primary paper-aligned analysis requires --n-imputations 5")

    paths = [args.input_dir / f"{args.organ}_modeling_table_imputed_{i:02d}.csv.gz"
             for i in range(1, args.n_imputations + 1)]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    datasets = [pd.read_csv(path, low_memory=False) for path in paths]
    base = datasets[0]
    foods = sorted(c for c in base if c.startswith("fg_") and c.endswith("_servings_day"))
    required = ["eid", args.score_col] + foods + MODEL1 + MODEL2_EXTRA
    missing = [c for c in required if c not in base]
    if missing or len(foods) != 34:
        raise ValueError(f"schema error; missing={missing}; n_foods={len(foods)}")
    for i, df in enumerate(datasets, 1):
        if len(df) != len(base) or df.eid.nunique() != len(df):
            raise ValueError(f"imputation {i}: row/eid integrity failure")
        if not df.eid.equals(base.eid):
            raise ValueError(f"imputation {i}: eid order differs")
        if not df[args.score_col].equals(base[args.score_col]):
            raise ValueError(f"imputation {i}: outcome differs")
        if not df[foods].equals(base[foods]):
            raise ValueError(f"imputation {i}: food data differ")
        if df[MODEL1 + MODEL2_EXTRA].isna().any().any():
            raise ValueError(f"imputation {i}: covariate missingness remains")

    cat_levels = category_levels(datasets, CATEGORICAL)
    model_defs = {"model1": MODEL1, "model2": MODEL1 + MODEL2_EXTRA}
    pair_imp, rcs_imp, level_defs, skipped = [], [], [], []

    for food_number, food in enumerate(foods, 1):
        print(
            f"[{food_number:02d}/{len(foods):02d}] analysing {label_food(food)}",
            flush=True,
        )
        try:
            levels, info, quintiles, level_rule = paper_levels(base[food])
        except ValueError as exc:
            skipped.append(dict(food_group_variable=food, food_group=label_food(food), reason=str(exc)))
            continue
        observed = levels.notna()
        grades = sorted(levels[observed].astype(int).unique())
        for _, row in info.iterrows():
            level_defs.append(dict(
                food_group_variable=food, food_group=label_food(food),
                level_rule=level_rule,
                quintile_0=float(quintiles[0]), quintile_20=float(quintiles[1]),
                quintile_40=float(quintiles[2]), quintile_60=float(quintiles[3]),
                quintile_80=float(quintiles[4]), quintile_100=float(quintiles[5]),
                n_missing=int((~observed).sum()), **row.to_dict(),
            ))
        dummy = np.column_stack([(levels[observed].astype(int).to_numpy() == g).astype(float)
                                 for g in grades[1:]])
        xobs = pd.to_numeric(base.loc[observed, food], errors="raise").to_numpy(float)
        knots = np.quantile(xobs, [0.10, 0.50, 0.90])
        rcs_ok = len(np.unique(knots)) == 3

        for model, covars in model_defs.items():
            for imp_no, df in enumerate(datasets, 1):
                y = pd.to_numeric(df.loc[observed, args.score_col], errors="raise").to_numpy(float)
                covx = covariate_matrix(df.loc[observed], covars, cat_levels)
                design = np.column_stack([dummy, covx])
                beta, covariance, resid_df = fit_ols(y, design)
                grade_index = {g: (None if g == grades[0] else grades[1:].index(g)) for g in grades}
                for a_pos, reference in enumerate(grades[:-1]):
                    for comparison in grades[a_pos + 1:]:
                        contrast = np.zeros(len(beta))
                        if grade_index[comparison] is not None:
                            contrast[grade_index[comparison]] += 1
                        if grade_index[reference] is not None:
                            contrast[grade_index[reference]] -= 1
                        estimate = float(contrast @ beta)
                        variance = float(contrast @ covariance @ contrast)
                        pair_imp.append(dict(
                            model=model, imputation=imp_no,
                            food_group_variable=food, food_group=label_food(food),
                            reference_grade=int(reference), comparison_grade=int(comparison),
                            n=int(observed.sum()), beta=estimate, variance=max(variance, 0.0),
                            complete_data_df=int(resid_df),
                        ))
                if rcs_ok:
                    design_r = np.column_stack([rcs_basis(xobs, knots), covx])
                    beta_r, cov_r, resid_df_r = fit_ols(y, design_r)
                    for term, idx in [("linear", 0), ("nonlinear", 1)]:
                        rcs_imp.append(dict(
                            model=model, imputation=imp_no,
                            food_group_variable=food, food_group=label_food(food),
                            term=term, n=int(observed.sum()),
                            knot_10=float(knots[0]), knot_50=float(knots[1]),
                            knot_90=float(knots[2]), beta=float(beta_r[idx]),
                            variance=max(float(cov_r[idx, idx]), 0.0),
                            complete_data_df=int(resid_df_r),
                        ))
                elif imp_no == 1:
                    skipped.append(dict(
                        food_group_variable=food, food_group=label_food(food), model=model,
                        reason="RCS skipped: non-unique 10th/50th/90th knots",
                    ))

    pair_imp_df = pd.DataFrame(pair_imp)
    pooled_pairs = []
    keys = ["model", "food_group_variable", "food_group", "reference_grade", "comparison_grade"]
    for key, group in pair_imp_df.groupby(keys, sort=False):
        result = rubin(group.beta, group.variance)
        pooled_pairs.append(dict(zip(keys, key), n=int(group.n.iloc[0]), **result))
    pairs = pd.DataFrame(pooled_pairs)
    pairs["direction"] = np.where(
        pairs.beta < 0, "comparison_grade_lower_outcome",
        "comparison_grade_higher_outcome")
    pairs["fdr_bh_within_model_all_pairwise_tests"] = np.nan
    for model in model_defs:
        use = pairs.model == model
        pairs.loc[use, "fdr_bh_within_model_all_pairwise_tests"] = bh(pairs.loc[use, "p_value"])

    rcs_imp_df = pd.DataFrame(rcs_imp)
    pooled_rcs = []
    if not rcs_imp_df.empty:
        rkeys = ["model", "food_group_variable", "food_group", "term"]
        for key, group in rcs_imp_df.groupby(rkeys, sort=False):
            result = rubin(group.beta, group.variance)
            pooled_rcs.append(dict(
                **dict(zip(rkeys, key)), n=int(group.n.iloc[0]),
                knot_10=float(group.knot_10.iloc[0]), knot_50=float(group.knot_50.iloc[0]),
                knot_90=float(group.knot_90.iloc[0]), **result,
            ))
    rcs = pd.DataFrame(pooled_rcs)
    rcs["fdr_bh_within_model_and_term"] = np.nan
    for model in model_defs:
        for term in ["linear", "nonlinear"]:
            use = (rcs.model == model) & (rcs.term == term)
            rcs.loc[use, "fdr_bh_within_model_and_term"] = bh(rcs.loc[use, "p_value"])

    candidates = []
    for food in foods:
        p2 = pairs[(pairs.model == "model2") & (pairs.food_group_variable == food)]
        n2 = rcs[(rcs.model == "model2") & (rcs.food_group_variable == food) &
                 (rcs.term == "nonlinear")]
        min_pair_p = float(p2.p_value.min()) if len(p2) else np.nan
        min_pair_fdr = float(p2.fdr_bh_within_model_all_pairwise_tests.min()) if len(p2) else np.nan
        nonlinear_p = float(n2.p_value.iloc[0]) if len(n2) else np.nan
        nonlinear_fdr = float(n2.fdr_bh_within_model_and_term.iloc[0]) if len(n2) else np.nan
        discrete_signal = bool(np.isfinite(min_pair_p) and min_pair_p < 0.05)
        nonlinear_signal = bool(np.isfinite(nonlinear_p) and nonlinear_p < 0.05)
        nominal = discrete_signal or nonlinear_signal
        robust = ((np.isfinite(min_pair_fdr) and min_pair_fdr < 0.05) or
                  (np.isfinite(nonlinear_fdr) and nonlinear_fdr < 0.05))
        candidates.append(dict(
            food_group_variable=food, food_group=label_food(food),
            model2_min_pairwise_p=min_pair_p, model2_min_pairwise_fdr=min_pair_fdr,
            model2_rcs_nonlinear_p=nonlinear_p,
            model2_rcs_nonlinear_fdr=nonlinear_fdr,
            model2_any_discrete_pairwise_p_lt_0_05=discrete_signal,
            model2_rcs_nonlinearity_p_lt_0_05=nonlinear_signal,
            scheme_c_candidate=nominal,
            robust_fdr_lt_0_05=robust,
            selection_rule=(
                "User-prespecified scheme C: Model 2 any Rubin-pooled discrete "
                "pairwise P<0.05 OR Rubin-pooled RCS nonlinear P<0.05"
            ),
        ))
    candidate_df = pd.DataFrame(candidates).sort_values(
        ["scheme_c_candidate", "model2_min_pairwise_p"], ascending=[False, True])

    level_defs_df = pd.DataFrame(level_defs)
    skipped_df = pd.DataFrame(skipped)
    for frame in [level_defs_df, pair_imp_df, pairs, rcs_imp_df, rcs,
                  candidate_df, skipped_df]:
        if not frame.empty:
            frame.insert(0, "outcome", args.score_col)
            frame.insert(0, "organ", args.organ)

    outputs = {
        "level_definitions": args.output_dir / "food_group_level_definitions.csv",
        "pairwise_per_imputation": args.output_dir / "food_wide_pairwise_per_imputation.csv.gz",
        "pairwise_pooled": args.output_dir / "food_wide_pairwise_rubin_pooled.csv",
        "rcs_per_imputation": args.output_dir / "food_wide_rcs_per_imputation.csv.gz",
        "rcs_pooled": args.output_dir / "food_wide_rcs_rubin_pooled.csv",
        "candidates": args.output_dir / "food_wide_model2_candidates.csv",
        "skipped": args.output_dir / "food_wide_skipped_tests.csv",
    }
    level_defs_df.to_csv(outputs["level_definitions"], index=False)
    pair_imp_df.to_csv(outputs["pairwise_per_imputation"], index=False, compression="gzip")
    pairs.to_csv(outputs["pairwise_pooled"], index=False)
    rcs_imp_df.to_csv(outputs["rcs_per_imputation"], index=False, compression="gzip")
    rcs.to_csv(outputs["rcs_pooled"], index=False)
    candidate_df.to_csv(outputs["candidates"], index=False)
    skipped_df.to_csv(outputs["skipped"], index=False)

    summary = {
        "organ": args.organ, "outcome": args.score_col,
        "input_files": [str(path) for path in paths],
        "n_imputations": args.n_imputations, "n_participants": len(base),
        "n_food_groups": len(foods), "model1_covariates": MODEL1,
        "model2_extra_covariates": MODEL2_EXTRA,
        "apoe_status": "unavailable_not_imputed_not_adjusted",
        "food_missing_rule": "food-specific complete cases; never replace missing food with zero",
        "discrete_rule": "paper-style quintiles with repeated zero quintile boundaries combined",
        "pairwise_rule": "all unique grade pairs; beta is comparison grade minus reference grade",
        "rcs_rule": "three knots at observed 10th, 50th, and 90th percentiles",
        "pooling": "Rubin scalar pooling across five imputations",
        "candidate_rule": (
            "User-prespecified scheme C: Model 2 any Rubin-pooled discrete "
            "pairwise P<0.05 OR Rubin-pooled RCS nonlinear P<0.05"
        ),
        "candidate_rule_source_status": (
            "pragmatic reconstruction chosen by user; not explicitly stated "
            "as a Boolean rule in the article or public code"
        ),
        "fdr_role": "reported as robustness annotation, not the primary candidate gate",
        "n_model2_scheme_c_candidates": int(candidate_df.scheme_c_candidate.sum()),
        "n_model2_fdr_robust": int(candidate_df.robust_fdr_lt_0_05.sum()),
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    summary_path = args.output_dir / "step03_food_wide_association_mi_summary.json"
    summary["outputs"]["summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("Step 03 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
