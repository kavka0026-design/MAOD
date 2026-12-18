#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leakage-safe LightGBM food-group ranking across multiply imputed datasets.

Primary analysis design
-----------------------
* Read exactly five organ-specific modeling tables produced by Step 02c.
* Read the representative food groups selected by Step 04.
* Restrict every imputation to the same complete-case set for the selected foods.
* Create one deterministic 10-fold partition and reuse it in all imputations.
* Within every imputation and fold, regress each food intake on the Model-2
  covariates using training participants only. Apply that fitted regression to
  training and validation participants and standardize with training residuals.
* Fit the paper-parameterized LightGBM model and normalize gain/split importance
  within each fitted model before averaging over folds and imputations.

The paper used binary dementia classification. Here the outcome is a continuous
organ age-gap score, so LGBMRegressor and regression metrics are required.
No forward feature stopping is performed in this ranking step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


MODEL2_COVARIATES = [
    "total_energy_kcal_day",
    "age_at_recruitment",
    "sex",
    "ethnicity_broad",
    "townsend_deprivation_index",
    "education_years",
    "smoking_status",
    "physical_activity_met_min_week",
    "bmi",
    "hypertension_history",
    "diabetes_history",
    "cerebrovascular_disease_history",
    "other_cardiovascular_disease_history",
]

CATEGORICAL_COVARIATES = {
    "sex",
    "ethnicity_broad",
    "smoking_status",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Residualize Step-04 foods and rank with LightGBM across MICE datasets."
    )
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--selected-foods-csv", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--score-col", default="liver_z_age_gap")
    p.add_argument("--organ", default="liver")
    p.add_argument("--n-imputations", type=int, default=5)
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=20260910)
    return p.parse_args()


def food_label(col: str) -> str:
    return col.removeprefix("fg_").removesuffix("_servings_day").replace("_", " ")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def stable_eid_hash(eids: pd.Series) -> str:
    payload = "\n".join(eids.astype(str).tolist()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalized_importance(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    total = float(values.sum())
    if total <= 0:
        return np.zeros_like(values, dtype=float)
    return values / total


@dataclass
class CovariateEncoder:
    covariates: list[str]
    categorical: set[str]
    category_levels: dict[str, list[str]]
    numeric_mean: dict[str, float]
    numeric_sd: dict[str, float]
    columns: list[str]

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        covariates: list[str],
        categorical: set[str],
    ) -> "CovariateEncoder":
        category_levels: dict[str, list[str]] = {}
        numeric_mean: dict[str, float] = {}
        numeric_sd: dict[str, float] = {}
        columns = ["intercept"]

        for col in covariates:
            if df[col].isna().any():
                raise ValueError(f"Covariate still has missing values after MICE: {col}")
            if col in categorical:
                levels = sorted(df[col].astype(str).unique().tolist())
                if not levels:
                    raise ValueError(f"Categorical covariate has no observed level: {col}")
                category_levels[col] = levels
                columns.extend([f"{col}=={level}" for level in levels[1:]])
            else:
                values = pd.to_numeric(df[col], errors="coerce")
                if values.isna().any():
                    raise ValueError(f"Non-numeric value found in numeric covariate: {col}")
                mean = float(values.mean())
                sd = float(values.std(ddof=0))
                numeric_mean[col] = mean
                numeric_sd[col] = sd if np.isfinite(sd) and sd > 0 else 1.0
                columns.append(col)

        return cls(
            covariates=covariates,
            categorical=categorical,
            category_levels=category_levels,
            numeric_mean=numeric_mean,
            numeric_sd=numeric_sd,
            columns=columns,
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = [np.ones((len(df), 1), dtype=float)]
        for col in self.covariates:
            if df[col].isna().any():
                raise ValueError(f"Covariate has missing values during transform: {col}")
            if col in self.categorical:
                values = df[col].astype(str).to_numpy()
                known = set(self.category_levels[col])
                unknown = sorted(set(values) - known)
                if unknown:
                    raise ValueError(
                        f"Validation fold contains unseen levels for {col}: {unknown}"
                    )
                for level in self.category_levels[col][1:]:
                    parts.append((values == level).astype(float).reshape(-1, 1))
            else:
                values = pd.to_numeric(df[col], errors="raise").to_numpy(float)
                values = (values - self.numeric_mean[col]) / self.numeric_sd[col]
                parts.append(values.reshape(-1, 1))
        matrix = np.hstack(parts)
        if matrix.shape[1] != len(self.columns):
            raise RuntimeError("Covariate design-matrix column mismatch")
        if not np.isfinite(matrix).all():
            raise ValueError("Covariate design matrix contains non-finite values")
        return matrix


def residualize_fold(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    foods: list[str],
    covariates: list[str],
    categorical: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    encoder = CovariateEncoder.fit(train_df, covariates, categorical)
    c_train = encoder.transform(train_df)
    c_valid = encoder.transform(valid_df)
    x_train: dict[str, np.ndarray] = {}
    x_valid: dict[str, np.ndarray] = {}
    diagnostics: list[dict] = []

    for food in foods:
        y_train = pd.to_numeric(train_df[food], errors="raise").to_numpy(float)
        y_valid = pd.to_numeric(valid_df[food], errors="raise").to_numpy(float)
        beta, *_ = np.linalg.lstsq(c_train, y_train, rcond=None)
        resid_train = y_train - c_train @ beta
        resid_valid = y_valid - c_valid @ beta
        train_mean = float(resid_train.mean())
        train_sd = float(resid_train.std(ddof=0))
        if not np.isfinite(train_sd) or train_sd <= 0:
            raise ValueError(f"Zero/non-finite training residual SD for {food}")
        feature = "resid_" + food
        x_train[feature] = (resid_train - train_mean) / train_sd
        x_valid[feature] = (resid_valid - train_mean) / train_sd

        ss_total = float(np.sum((y_train - y_train.mean()) ** 2))
        ols_r2 = (
            1.0 - float(np.sum(resid_train**2)) / ss_total if ss_total > 0 else np.nan
        )
        diagnostics.append(
            {
                "food_group_variable": food,
                "food_group": food_label(food),
                "residual_feature": feature,
                "training_food_mean": float(y_train.mean()),
                "training_food_sd": float(y_train.std(ddof=0)),
                "training_residual_mean": train_mean,
                "training_residual_sd": train_sd,
                "validation_residual_mean_before_scaling": float(resid_valid.mean()),
                "validation_residual_sd_before_scaling": float(resid_valid.std(ddof=0)),
                "training_ols_r_squared": float(ols_r2),
            }
        )

    return pd.DataFrame(x_train), pd.DataFrame(x_valid), diagnostics


def residualize_full_dataset(
    df: pd.DataFrame,
    foods: list[str],
    covariates: list[str],
    categorical: set[str],
    score_col: str,
    fold_ids: np.ndarray,
) -> tuple[pd.DataFrame, list[dict]]:
    encoder = CovariateEncoder.fit(df, covariates, categorical)
    c_all = encoder.transform(df)
    output: dict[str, object] = {
        "eid": df["eid"].to_numpy(),
        score_col: pd.to_numeric(df[score_col], errors="raise").to_numpy(float),
        "cv_fold": fold_ids,
    }
    diagnostics: list[dict] = []
    for food in foods:
        y_food = pd.to_numeric(df[food], errors="raise").to_numpy(float)
        beta, *_ = np.linalg.lstsq(c_all, y_food, rcond=None)
        residual = y_food - c_all @ beta
        mean = float(residual.mean())
        sd = float(residual.std(ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Zero/non-finite full-data residual SD for {food}")
        feature = "resid_" + food
        output[feature] = (residual - mean) / sd
        ss_total = float(np.sum((y_food - y_food.mean()) ** 2))
        diagnostics.append(
            {
                "food_group_variable": food,
                "food_group": food_label(food),
                "residual_feature": feature,
                "n": int(len(df)),
                "raw_mean": float(y_food.mean()),
                "raw_sd": float(y_food.std(ddof=0)),
                "residual_mean_before_scaling": mean,
                "residual_sd_before_scaling": sd,
                "ols_r_squared": (
                    1.0 - float(np.sum(residual**2)) / ss_total
                    if ss_total > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(output), diagnostics


def validate_and_align_inputs(
    paths: list[Path],
    foods: list[str],
    score_col: str,
    covariates: list[str],
) -> tuple[list[pd.DataFrame], dict]:
    required = ["eid", score_col] + foods + covariates
    datasets: list[pd.DataFrame] = []
    for imputation, path in enumerate(paths, start=1):
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        missing_columns = [col for col in required if col not in df.columns]
        if missing_columns:
            raise ValueError(
                f"Imputation {imputation:02d} is missing columns: {missing_columns}"
            )
        if df["eid"].duplicated().any():
            raise ValueError(f"Duplicate eid in imputation {imputation:02d}")
        datasets.append(df[required].copy())

    first = datasets[0].sort_values("eid").reset_index(drop=True)
    first_eids = first["eid"].astype(str).tolist()
    for imputation, df in enumerate(datasets[1:], start=2):
        aligned = df.sort_values("eid").reset_index(drop=True)
        if aligned["eid"].astype(str).tolist() != first_eids:
            raise ValueError(f"eid set/order differs in imputation {imputation:02d}")
        for col in [score_col] + foods:
            a = pd.to_numeric(first[col], errors="coerce").to_numpy(float)
            b = pd.to_numeric(aligned[col], errors="coerce").to_numpy(float)
            if not np.allclose(a, b, equal_nan=True):
                raise ValueError(
                    f"Non-imputed analysis column differs across imputations: {col}"
                )
        datasets[imputation - 1] = aligned
    datasets[0] = first

    complete_mask = first[[score_col] + foods].notna().all(axis=1)
    n_before = int(len(first))
    excluded = first.loc[~complete_mask, ["eid"]].copy()
    excluded["reason"] = "missing_outcome_or_at_least_one_selected_food"
    datasets = [df.loc[complete_mask].reset_index(drop=True) for df in datasets]

    for imputation, df in enumerate(datasets, start=1):
        if df[required].isna().any().any():
            missing = df[required].isna().sum()
            missing = missing[missing > 0].to_dict()
            raise ValueError(
                f"Unexpected missing values after complete-case restriction in "
                f"imputation {imputation:02d}: {missing}"
            )

    audit = {
        "n_before_selected_food_complete_cases": n_before,
        "n_after_selected_food_complete_cases": int(len(datasets[0])),
        "n_excluded_for_selected_food_or_outcome_missing": int((~complete_mask).sum()),
        "eid_sha256_after_sort_and_filter": stable_eid_hash(datasets[0]["eid"]),
        "excluded_eids": excluded,
    }
    return datasets, audit


def main() -> None:
    args = parse_args()
    if args.n_imputations != 5:
        raise ValueError("Primary paper-aligned analysis requires --n-imputations 5")
    if args.n_splits != 10:
        raise ValueError("Primary paper-aligned analysis requires --n-splits 10")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = pd.read_csv(args.selected_foods_csv)
    if "food_group_variable" not in selected.columns:
        raise ValueError("Selected-food table lacks food_group_variable")
    if "organ" not in selected.columns or "outcome" not in selected.columns:
        raise ValueError("Selected-food table must contain organ and outcome columns")
    if set(selected["organ"].dropna().astype(str)) != {args.organ}:
        raise ValueError("Selected-food table organ does not match --organ")
    if set(selected["outcome"].dropna().astype(str)) != {args.score_col}:
        raise ValueError("Selected-food table outcome does not match --score-col")
    if "selected_for_modeling" in selected.columns:
        flag = selected["selected_for_modeling"]
        if flag.dtype == object:
            flag = flag.astype(str).str.lower().map({"true": True, "false": False})
        selected = selected.loc[flag.fillna(False).astype(bool)].copy()
    foods = selected["food_group_variable"].astype(str).tolist()
    if not foods or len(foods) != len(set(foods)):
        raise ValueError("Selected food list is empty or contains duplicates")

    paths = [
        args.input_dir / f"{args.organ}_modeling_table_imputed_{i:02d}.csv.gz"
        for i in range(1, args.n_imputations + 1)
    ]
    datasets, audit = validate_and_align_inputs(
        paths, foods, args.score_col, MODEL2_COVARIATES
    )
    excluded_path = args.output_dir / "step05_excluded_incomplete_selected_food_eids.csv"
    audit["excluded_eids"].to_csv(excluded_path, index=False)
    del audit["excluded_eids"]

    n = len(datasets[0])
    fold_ids = np.full(n, -1, dtype=int)
    splitter = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    splits = []
    dummy_y = np.zeros(n)
    for fold_zero, (train_idx, valid_idx) in enumerate(
        splitter.split(np.arange(n), dummy_y)
    ):
        fold_ids[valid_idx] = fold_zero + 1
        splits.append((train_idx, valid_idx))
    if (fold_ids < 1).any():
        raise RuntimeError("Some participants were not assigned to a validation fold")

    fold_assignment = pd.DataFrame(
        {"eid": datasets[0]["eid"], "cv_fold": fold_ids}
    )
    fold_path = args.output_dir / "lightgbm_cv_fold_assignment.csv.gz"
    fold_assignment.to_csv(fold_path, index=False)

    # Published ranking hyperparameters. Classification-specific settings are
    # replaced with a regression objective because organ age gap is continuous.
    params = {
        "objective": "regression",
        "metric": "rmse",
        "n_estimators": 300,
        "max_depth": 10,
        "num_leaves": 10,
        "subsample": 0.7,
        "learning_rate": 0.01,
        "colsample_bytree": 0.7,
        "random_state": args.seed,
        "n_jobs": args.n_jobs,
        "verbosity": -1,
    }

    importance_rows: list[dict] = []
    metric_rows: list[dict] = []
    residual_diag_rows: list[dict] = []
    full_residual_diag_rows: list[dict] = []
    oof_by_imputation: list[np.ndarray] = []

    for imputation, df in enumerate(datasets, start=1):
        print(f"[{imputation}/{args.n_imputations}] imputation", flush=True)
        y = pd.to_numeric(df[args.score_col], errors="raise").to_numpy(float)
        oof = np.full(n, np.nan, dtype=float)

        for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
            train_df = df.iloc[train_idx].reset_index(drop=True)
            valid_df = df.iloc[valid_idx].reset_index(drop=True)
            x_train, x_valid, fold_diag = residualize_fold(
                train_df,
                valid_df,
                foods,
                MODEL2_COVARIATES,
                CATEGORICAL_COVARIATES,
            )
            for row in fold_diag:
                row.update({"imputation": imputation, "fold": fold})
                residual_diag_rows.append(row)

            model = lgb.LGBMRegressor(
                **{**params, "random_state": args.seed + 1000 * imputation + fold}
            )
            model.fit(x_train, y[train_idx], feature_name=x_train.columns.tolist())
            prediction = model.predict(x_valid)
            oof[valid_idx] = prediction

            fold_rmse = rmse(y[valid_idx], prediction)
            fold_mae = float(mean_absolute_error(y[valid_idx], prediction))
            fold_r2 = float(r2_score(y[valid_idx], prediction))
            metric_rows.append(
                {
                    "imputation": imputation,
                    "fold": fold,
                    "n_train": int(len(train_idx)),
                    "n_valid": int(len(valid_idx)),
                    "rmse": fold_rmse,
                    "mae": fold_mae,
                    "r2": fold_r2,
                }
            )

            booster = model.booster_
            raw_gain = booster.feature_importance(importance_type="gain")
            raw_split = booster.feature_importance(importance_type="split")
            norm_gain = normalized_importance(raw_gain)
            norm_split = normalized_importance(raw_split)
            for feature, gain, split, gain_norm, split_norm in zip(
                x_train.columns, raw_gain, raw_split, norm_gain, norm_split
            ):
                food = feature.removeprefix("resid_")
                importance_rows.append(
                    {
                        "imputation": imputation,
                        "fold": fold,
                        "feature": feature,
                        "food_group_variable": food,
                        "food_group": food_label(food),
                        "gain_raw": float(gain),
                        "split_raw": int(split),
                        "gain_normalized_within_model": float(gain_norm),
                        "split_normalized_within_model": float(split_norm),
                    }
                )
            print(
                f"  fold {fold:02d}/{args.n_splits}: "
                f"n_valid={len(valid_idx)}, rmse={fold_rmse:.6f}",
                flush=True,
            )

        if not np.isfinite(oof).all():
            raise RuntimeError(f"Incomplete OOF predictions for imputation {imputation}")
        oof_by_imputation.append(oof)
        metric_rows.append(
            {
                "imputation": imputation,
                "fold": "overall_oof",
                "n_train": np.nan,
                "n_valid": int(n),
                "rmse": rmse(y, oof),
                "mae": float(mean_absolute_error(y, oof)),
                "r2": float(r2_score(y, oof)),
            }
        )

        full_residual_df, full_diag = residualize_full_dataset(
            df,
            foods,
            MODEL2_COVARIATES,
            CATEGORICAL_COVARIATES,
            args.score_col,
            fold_ids,
        )
        for row in full_diag:
            row["imputation"] = imputation
            full_residual_diag_rows.append(row)
        full_residual_path = (
            args.output_dir
            / f"ml_full_data_residualized_food_groups_imputed_{imputation:02d}.csv.gz"
        )
        full_residual_df.to_csv(full_residual_path, index=False)

    importance = pd.DataFrame(importance_rows)
    metrics = pd.DataFrame(metric_rows)
    residual_diag = pd.DataFrame(residual_diag_rows)
    full_residual_diag = pd.DataFrame(full_residual_diag_rows)

    per_imputation = (
        importance.groupby(
            ["imputation", "feature", "food_group_variable", "food_group"],
            as_index=False,
        )
        .agg(
            gain_normalized_mean=("gain_normalized_within_model", "mean"),
            gain_normalized_sd=("gain_normalized_within_model", "std"),
            split_normalized_mean=("split_normalized_within_model", "mean"),
            split_normalized_sd=("split_normalized_within_model", "std"),
            gain_raw_mean=("gain_raw", "mean"),
            split_raw_mean=("split_raw", "mean"),
        )
    )
    per_imputation["rank_by_gain_within_imputation"] = (
        per_imputation.groupby("imputation")["gain_normalized_mean"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    ranking = (
        importance.groupby(
            ["feature", "food_group_variable", "food_group"], as_index=False
        )
        .agg(
            gain_normalized_mean_50_models=(
                "gain_normalized_within_model",
                "mean",
            ),
            gain_normalized_sd_50_models=("gain_normalized_within_model", "std"),
            split_normalized_mean_50_models=(
                "split_normalized_within_model",
                "mean",
            ),
            split_normalized_sd_50_models=("split_normalized_within_model", "std"),
            gain_raw_mean_50_models=("gain_raw", "mean"),
            split_raw_mean_50_models=("split_raw", "mean"),
        )
        .sort_values(
            ["gain_normalized_mean_50_models", "split_normalized_mean_50_models"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )
    ranking.insert(0, "rank_by_lightgbm_gain", np.arange(1, len(ranking) + 1))

    rank_stability = (
        per_imputation.groupby(
            ["feature", "food_group_variable", "food_group"], as_index=False
        )
        .agg(
            rank_across_imputations_mean=(
                "rank_by_gain_within_imputation",
                "mean",
            ),
            rank_across_imputations_sd=("rank_by_gain_within_imputation", "std"),
            rank_across_imputations_min=("rank_by_gain_within_imputation", "min"),
            rank_across_imputations_max=("rank_by_gain_within_imputation", "max"),
        )
    )
    ranking = ranking.merge(
        rank_stability,
        on=["feature", "food_group_variable", "food_group"],
        how="left",
        validate="one_to_one",
    )

    oof_matrix = np.column_stack(oof_by_imputation)
    pooled_oof = oof_matrix.mean(axis=1)
    y_reference = pd.to_numeric(
        datasets[0][args.score_col], errors="raise"
    ).to_numpy(float)
    pooled_metric = pd.DataFrame(
        [
            {
                "method": "mean_prediction_across_5_imputations",
                "n": int(n),
                "rmse": rmse(y_reference, pooled_oof),
                "mae": float(mean_absolute_error(y_reference, pooled_oof)),
                "r2": float(r2_score(y_reference, pooled_oof)),
                "note": (
                    "Descriptive pooled OOF performance; normalized feature "
                    "importance is averaged rather than Rubin-pooled"
                ),
            }
        ]
    )
    oof_output = pd.DataFrame(
        {
            "eid": datasets[0]["eid"],
            args.score_col: y_reference,
            "cv_fold": fold_ids,
            **{
                f"oof_prediction_imputation_{i:02d}": oof_by_imputation[i - 1]
                for i in range(1, args.n_imputations + 1)
            },
            "oof_prediction_mean_5_imputations": pooled_oof,
        }
    )

    paths_out = {
        "importance_per_model": args.output_dir
        / "lightgbm_importance_per_imputation_fold.csv.gz",
        "importance_per_imputation": args.output_dir
        / "lightgbm_importance_per_imputation.csv",
        "ranking": args.output_dir / "lightgbm_feature_importance_mi_averaged.csv",
        "metrics": args.output_dir / "lightgbm_cv_metrics_per_imputation.csv",
        "pooled_metrics": args.output_dir / "lightgbm_cv_metrics_pooled_prediction.csv",
        "oof_predictions": args.output_dir / "lightgbm_oof_predictions_mi.csv.gz",
        "fold_residualization_diagnostics": args.output_dir
        / "ml_fold_residualization_diagnostics.csv.gz",
        "full_residualization_diagnostics": args.output_dir
        / "ml_full_data_residualization_diagnostics.csv",
        "summary": args.output_dir / "step05_residualize_lightgbm_mi_summary.json",
    }
    importance.to_csv(paths_out["importance_per_model"], index=False)
    per_imputation.to_csv(paths_out["importance_per_imputation"], index=False)
    ranking.to_csv(paths_out["ranking"], index=False)
    metrics.to_csv(paths_out["metrics"], index=False)
    pooled_metric.to_csv(paths_out["pooled_metrics"], index=False)
    oof_output.to_csv(paths_out["oof_predictions"], index=False)
    residual_diag.to_csv(paths_out["fold_residualization_diagnostics"], index=False)
    full_residual_diag.to_csv(paths_out["full_residualization_diagnostics"], index=False)

    summary = {
        "organ": args.organ,
        "outcome": args.score_col,
        "input_directory": str(args.input_dir),
        "input_files": [str(path) for path in paths],
        "selected_foods_file": str(args.selected_foods_csv),
        "n_imputations": args.n_imputations,
        "n_splits": args.n_splits,
        "n_lightgbm_models": args.n_imputations * args.n_splits,
        "n_selected_food_groups": len(foods),
        "selected_food_groups": foods,
        **audit,
        "covariates": MODEL2_COVARIATES,
        "categorical_covariates": sorted(CATEGORICAL_COVARIATES),
        "apoe_status": "unavailable_not_imputed_not_adjusted",
        "food_missing_rule": (
            "common complete cases across outcome and all Step-04 selected foods; "
            "food missingness is never replaced by zero"
        ),
        "cv_strategy": (
            "one shuffled deterministic 10-fold KFold assignment by sorted eid, "
            "reused across all five imputations"
        ),
        "residualization_for_cv": (
            "fit on each training fold and applied to its validation fold; "
            "training residual mean/SD used for both partitions"
        ),
        "importance_aggregation": (
            "gain and split normalized to sum to one within each of 50 models, "
            "then averaged across 10 folds and 5 imputations"
        ),
        "multiple_imputation_note": (
            "Predictive feature importance has no Rubin pooling rule; model-wise "
            "normalized importance is averaged and rank stability is reported"
        ),
        "paper_alignment": {
            "retained": (
                "LightGBM, 10-fold ranking, fixed 300-tree hyperparameters, "
                "and within-model normalized gain/split"
            ),
            "necessary_adaptations": (
                "LGBMRegressor for continuous organ age gap; five-imputation "
                "aggregation; random folds because paper Region_code is unavailable; "
                "fold-local residualization to prevent leakage"
            ),
            "forward_stopping": "not performed; this step ranks all selected foods",
            "shap": (
                "deferred to the prespecified three-tree-model SHAP voting step; "
                "the paper computed LightGBM SHAP in its importance-ranking script"
            ),
        },
        "lightgbm_parameters": params,
        "full_data_residual_files_note": (
            "Saved once per imputation for downstream descriptive/final-model use; "
            "they are not used to calculate the leakage-safe CV metrics in this step"
        ),
        "outputs": {key: str(value) for key, value in paths_out.items()},
        "fold_assignment": str(fold_path),
        "excluded_eids": str(excluded_path),
    }
    paths_out["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nLightGBM MI-averaged ranking:", flush=True)
    print(ranking.to_string(index=False), flush=True)
    print("\nPooled OOF performance:", flush=True)
    print(pooled_metric.to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Step 05 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
