#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Held-out SHAP ranking and three-model voting across five imputations.

This script reuses the exact complete-case, covariate encoding, and fold-local
residualization functions from the frozen Step 05 script. It fits LightGBM,
XGBoost, and Random Forest regressors in the same 5-imputation x 10-fold
framework. SHAP values are evaluated only on held-out validation participants.

Two distinct results are saved:
1. Paper-style LightGBM gain/split/SHAP ensemble (adapted to regression and MI).
2. User-prespecified extension: Top-K SHAP voting across three tree families.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


EXPECTED_STEP05_SHA256 = (
    "aed7a9cba95d995701366c4db8d7d82df666c08022e31c0fbcfd67441b049c8c"
)
MODEL_NAMES = ["LightGBM", "XGBoost", "RandomForest"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Three-tree held-out SHAP ranking and voting across MICE datasets."
    )
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--selected-foods-csv", type=Path, required=True)
    p.add_argument("--step05-script", type=Path, required=True)
    p.add_argument("--step05-output-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--score-col", default="liver_z_age_gap")
    p.add_argument("--organ", default="liver")
    p.add_argument("--n-imputations", type=int, default=5)
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=20260910)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-shap-samples-per-fold", type=int, default=1000)
    return p.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_step05_module(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    observed_hash = sha256_file(path)
    if observed_hash != EXPECTED_STEP05_SHA256:
        raise ValueError(
            "Step 05 script hash differs from the frozen validated version: "
            f"observed={observed_hash}, expected={EXPECTED_STEP05_SHA256}"
        )
    module_name = "maod_frozen_step05"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Step 05 module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, observed_hash


def read_selected_foods(path: Path, organ: str, score_col: str) -> list[str]:
    selected = pd.read_csv(path)
    if "food_group_variable" not in selected.columns:
        raise ValueError("Selected-food table lacks food_group_variable")
    if ("organ" in selected.columns) != ("outcome" in selected.columns):
        raise ValueError("Selected-food table has incomplete organ/outcome metadata")
    if "organ" in selected.columns:
        if set(selected["organ"].dropna().astype(str)) != {organ}:
            raise ValueError("Selected-food table organ does not match --organ")
        if set(selected["outcome"].dropna().astype(str)) != {score_col}:
            raise ValueError("Selected-food table outcome does not match --score-col")
    if "selected_for_modeling" in selected.columns:
        flag = selected["selected_for_modeling"]
        if flag.dtype == object:
            flag = flag.astype(str).str.lower().map({"true": True, "false": False})
        selected = selected.loc[flag.fillna(False).astype(bool)].copy()
    foods = selected["food_group_variable"].astype(str).tolist()
    if not foods or len(foods) != len(set(foods)):
        raise ValueError("Selected food list is empty or contains duplicates")
    return foods


def model_factory(model_name: str, seed: int, n_jobs: int):
    if model_name == "LightGBM":
        return lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=300,
            max_depth=10,
            num_leaves=10,
            subsample=0.7,
            learning_rate=0.01,
            colsample_bytree=0.7,
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=-1,
        )
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if model_name == "XGBoost":
        return xgb.XGBRegressor(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=0,
        )
    raise ValueError(f"Unknown model: {model_name}")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def normalized(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("SHAP absolute importance has non-positive/non-finite sum")
    return values / total


def shap_matrix(model, x_valid: pd.DataFrame) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x_valid)
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Unexpected SHAP list length for regression: {len(values)}")
        values = values[0]
    values = np.asarray(values, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.ndim != 2 or values.shape != x_valid.shape:
        raise ValueError(
            f"Unexpected SHAP shape {values.shape}; expected {x_valid.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("SHAP values contain non-finite entries")
    return values


def sample_validation(
    x_valid: pd.DataFrame,
    max_samples: int,
    seed: int,
) -> pd.DataFrame:
    if max_samples <= 0 or len(x_valid) <= max_samples:
        return x_valid
    return x_valid.sample(n=max_samples, random_state=seed)


def feature_to_food(feature: str) -> str:
    return feature.removeprefix("resid_")


def food_label(food: str) -> str:
    return food.removeprefix("fg_").removesuffix("_servings_day").replace("_", " ")


def main() -> None:
    args = parse_args()
    if args.n_imputations != 5:
        raise ValueError("Primary analysis requires --n-imputations 5")
    if args.n_splits != 10:
        raise ValueError("Primary analysis requires --n-splits 10")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    step05, step05_hash = load_step05_module(args.step05_script)
    foods = read_selected_foods(args.selected_foods_csv, args.organ, args.score_col)
    if args.top_k > len(foods):
        raise ValueError("--top-k cannot exceed the number of selected foods")

    input_paths = [
        args.input_dir / f"{args.organ}_modeling_table_imputed_{i:02d}.csv.gz"
        for i in range(1, args.n_imputations + 1)
    ]
    datasets, input_audit = step05.validate_and_align_inputs(
        input_paths,
        foods,
        args.score_col,
        step05.MODEL2_COVARIATES,
    )
    del input_audit["excluded_eids"]

    fold_path = args.step05_output_dir / "lightgbm_cv_fold_assignment.csv.gz"
    if not fold_path.exists():
        raise FileNotFoundError(fold_path)
    fold_table = pd.read_csv(fold_path)
    if fold_table["eid"].duplicated().any():
        raise ValueError("Duplicate eid in Step 05 fold assignment")
    expected_eids = datasets[0]["eid"].astype(str).tolist()
    observed_eids = fold_table["eid"].astype(str).tolist()
    if observed_eids != expected_eids:
        raise ValueError("Step 05 fold-assignment eid/order differs from SHAP cohort")
    fold_ids = pd.to_numeric(fold_table["cv_fold"], errors="raise").to_numpy(int)
    if sorted(np.unique(fold_ids).tolist()) != list(range(1, args.n_splits + 1)):
        raise ValueError("Step 05 fold assignment is not exactly folds 1 through 10")

    step05_summary_path = (
        args.step05_output_dir / "step05_residualize_lightgbm_mi_summary.json"
    )
    if not step05_summary_path.exists():
        raise FileNotFoundError(step05_summary_path)
    step05_summary = json.loads(step05_summary_path.read_text())
    if step05_summary.get("organ") != args.organ:
        raise ValueError("Step 05 summary organ does not match --organ")
    if step05_summary.get("outcome") != args.score_col:
        raise ValueError("Step 05 summary outcome does not match --score-col")
    if step05_summary.get("n_selected_food_groups") != len(foods):
        raise ValueError("Step 05 summary food count differs from selected-food table")

    n = len(datasets[0])
    features = ["resid_" + food for food in foods]
    shap_rows: list[dict] = []
    metric_rows: list[dict] = []
    oof_predictions = {
        "eid": datasets[0]["eid"].to_numpy(),
        args.score_col: pd.to_numeric(
            datasets[0][args.score_col], errors="raise"
        ).to_numpy(float),
        "cv_fold": fold_ids,
    }

    for model_index, model_name in enumerate(MODEL_NAMES, start=1):
        print(f"Model family: {model_name}", flush=True)
        pooled_model_predictions = []
        for imputation, df in enumerate(datasets, start=1):
            y = pd.to_numeric(df[args.score_col], errors="raise").to_numpy(float)
            oof = np.full(n, np.nan, dtype=float)
            print(
                f"  imputation {imputation:02d}/{args.n_imputations}", flush=True
            )
            for fold in range(1, args.n_splits + 1):
                train_idx = np.flatnonzero(fold_ids != fold)
                valid_idx = np.flatnonzero(fold_ids == fold)
                train_df = df.iloc[train_idx].reset_index(drop=True)
                valid_df = df.iloc[valid_idx].reset_index(drop=True)
                x_train, x_valid, _ = step05.residualize_fold(
                    train_df,
                    valid_df,
                    foods,
                    step05.MODEL2_COVARIATES,
                    step05.CATEGORICAL_COVARIATES,
                )
                if x_train.columns.tolist() != features:
                    raise RuntimeError("Residual feature order differs from selected-food order")

                fit_seed = (
                    args.seed
                    + 100000 * model_index
                    + 1000 * imputation
                    + fold
                )
                if model_name == "LightGBM":
                    # Match the exact seeds used in Step 05 so this refits the
                    # same LightGBM fold models before adding held-out SHAP.
                    fit_seed = args.seed + 1000 * imputation + fold
                model = model_factory(model_name, fit_seed, args.n_jobs)
                model.fit(x_train, y[train_idx])
                prediction = np.asarray(model.predict(x_valid), dtype=float)
                oof[valid_idx] = prediction

                metric_rows.append(
                    {
                        "model": model_name,
                        "imputation": imputation,
                        "fold": fold,
                        "n_train": int(len(train_idx)),
                        "n_valid": int(len(valid_idx)),
                        "rmse": rmse(y[valid_idx], prediction),
                        "mae": float(
                            mean_absolute_error(y[valid_idx], prediction)
                        ),
                        "r2": float(r2_score(y[valid_idx], prediction)),
                    }
                )

                x_shap = sample_validation(
                    x_valid,
                    args.max_shap_samples_per_fold,
                    args.seed + 1000000 * model_index + 1000 * imputation + fold,
                )
                values = shap_matrix(model, x_shap)
                mean_abs = np.abs(values).mean(axis=0)
                mean_abs_norm = normalized(mean_abs)
                sd_abs = np.abs(values).std(axis=0, ddof=1)
                mean_signed = values.mean(axis=0)
                for feature, abs_mean, abs_sd, signed_mean, abs_norm in zip(
                    features,
                    mean_abs,
                    sd_abs,
                    mean_signed,
                    mean_abs_norm,
                ):
                    food = feature_to_food(feature)
                    shap_rows.append(
                        {
                            "model": model_name,
                            "imputation": imputation,
                            "fold": fold,
                            "n_shap": int(len(x_shap)),
                            "feature": feature,
                            "food_group_variable": food,
                            "food_group": food_label(food),
                            "mean_abs_shap_raw": float(abs_mean),
                            "sd_abs_shap_across_participants": float(abs_sd),
                            "mean_signed_shap_raw": float(signed_mean),
                            "mean_abs_shap_normalized_within_fit": float(abs_norm),
                        }
                    )
                print(
                    f"    fold {fold:02d}/{args.n_splits}: "
                    f"n_valid={len(valid_idx)}, n_shap={len(x_shap)}",
                    flush=True,
                )

            if not np.isfinite(oof).all():
                raise RuntimeError(
                    f"Incomplete OOF prediction: {model_name}, imputation {imputation}"
                )
            oof_predictions[
                f"oof_{model_name}_imputation_{imputation:02d}"
            ] = oof
            pooled_model_predictions.append(oof)
            metric_rows.append(
                {
                    "model": model_name,
                    "imputation": imputation,
                    "fold": "overall_oof",
                    "n_train": np.nan,
                    "n_valid": int(n),
                    "rmse": rmse(y, oof),
                    "mae": float(mean_absolute_error(y, oof)),
                    "r2": float(r2_score(y, oof)),
                }
            )

        mean_oof = np.column_stack(pooled_model_predictions).mean(axis=1)
        oof_predictions[f"oof_{model_name}_mean_5_imputations"] = mean_oof
        y_reference = pd.to_numeric(
            datasets[0][args.score_col], errors="raise"
        ).to_numpy(float)
        metric_rows.append(
            {
                "model": model_name,
                "imputation": "mean_5_imputations",
                "fold": "pooled_oof",
                "n_train": np.nan,
                "n_valid": int(n),
                "rmse": rmse(y_reference, mean_oof),
                "mae": float(mean_absolute_error(y_reference, mean_oof)),
                "r2": float(r2_score(y_reference, mean_oof)),
            }
        )

    shap_per_fit = pd.DataFrame(shap_rows)
    metrics = pd.DataFrame(metric_rows)
    oof_df = pd.DataFrame(oof_predictions)

    shap_per_imputation = (
        shap_per_fit.groupby(
            [
                "model",
                "imputation",
                "feature",
                "food_group_variable",
                "food_group",
            ],
            as_index=False,
        )
        .agg(
            mean_abs_shap_normalized=(
                "mean_abs_shap_normalized_within_fit",
                "mean",
            ),
            sd_abs_shap_normalized_across_folds=(
                "mean_abs_shap_normalized_within_fit",
                "std",
            ),
            mean_abs_shap_raw=("mean_abs_shap_raw", "mean"),
            mean_signed_shap_raw=("mean_signed_shap_raw", "mean"),
        )
    )
    shap_per_imputation["rank_within_model_imputation"] = (
        shap_per_imputation.groupby(["model", "imputation"])[
            "mean_abs_shap_normalized"
        ]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    family_ranking = (
        shap_per_fit.groupby(
            ["model", "feature", "food_group_variable", "food_group"],
            as_index=False,
        )
        .agg(
            mean_abs_shap_normalized_50_fits=(
                "mean_abs_shap_normalized_within_fit",
                "mean",
            ),
            sd_abs_shap_normalized_50_fits=(
                "mean_abs_shap_normalized_within_fit",
                "std",
            ),
            mean_abs_shap_raw_50_fits=("mean_abs_shap_raw", "mean"),
            mean_signed_shap_raw_50_fits=("mean_signed_shap_raw", "mean"),
        )
    )
    family_ranking["rank_within_model"] = (
        family_ranking.groupby("model")["mean_abs_shap_normalized_50_fits"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    stability = (
        shap_per_imputation.groupby(
            ["model", "feature", "food_group_variable", "food_group"],
            as_index=False,
        )
        .agg(
            rank_across_imputations_mean=(
                "rank_within_model_imputation",
                "mean",
            ),
            rank_across_imputations_sd=("rank_within_model_imputation", "std"),
            rank_across_imputations_min=("rank_within_model_imputation", "min"),
            rank_across_imputations_max=("rank_within_model_imputation", "max"),
        )
    )
    family_ranking = family_ranking.merge(
        stability,
        on=["model", "feature", "food_group_variable", "food_group"],
        how="left",
        validate="one_to_one",
    ).sort_values(["model", "rank_within_model"])

    rank_wide = family_ranking.pivot(
        index=["food_group_variable", "food_group"],
        columns="model",
        values="rank_within_model",
    ).reset_index()
    rank_wide.columns.name = None
    for model_name in MODEL_NAMES:
        if model_name not in rank_wide.columns:
            raise RuntimeError(f"Missing final SHAP ranking for {model_name}")
        rank_wide.rename(
            columns={model_name: f"rank_{model_name}"}, inplace=True
        )
    rank_columns = [f"rank_{model_name}" for model_name in MODEL_NAMES]
    rank_wide["top_k_votes"] = sum(
        (rank_wide[col] <= args.top_k).astype(int) for col in rank_columns
    )
    rank_wide["mean_rank_three_models"] = rank_wide[rank_columns].mean(axis=1)
    rank_wide["max_rank_three_models"] = rank_wide[rank_columns].max(axis=1)
    rank_wide["selected_by_vote_at_least_2"] = rank_wide["top_k_votes"] >= 2
    vote_table = rank_wide.sort_values(
        ["top_k_votes", "mean_rank_three_models", "max_rank_three_models", "food_group"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    vote_table.insert(0, "consensus_rank", np.arange(1, len(vote_table) + 1))

    step05_ranking_path = (
        args.step05_output_dir / "lightgbm_feature_importance_mi_averaged.csv"
    )
    gain_ranking = pd.read_csv(step05_ranking_path)
    required_gain = {
        "food_group_variable",
        "food_group",
        "rank_by_lightgbm_gain",
        "gain_normalized_mean_50_models",
        "split_normalized_mean_50_models",
    }
    if not required_gain.issubset(gain_ranking.columns):
        raise ValueError("Step 05 ranking lacks required normalized gain/split columns")
    lgb_shap = family_ranking.loc[
        family_ranking["model"] == "LightGBM",
        [
            "food_group_variable",
            "mean_abs_shap_normalized_50_fits",
            "rank_within_model",
        ],
    ].rename(columns={"rank_within_model": "rank_by_lightgbm_shap"})
    paper_ensemble = gain_ranking[
        [
            "food_group_variable",
            "food_group",
            "rank_by_lightgbm_gain",
            "gain_normalized_mean_50_models",
            "split_normalized_mean_50_models",
        ]
    ].merge(
        lgb_shap,
        on="food_group_variable",
        how="inner",
        validate="one_to_one",
    )
    paper_ensemble["lightgbm_gain_split_shap_ensemble"] = (
        paper_ensemble["gain_normalized_mean_50_models"]
        + paper_ensemble["split_normalized_mean_50_models"]
        + paper_ensemble["mean_abs_shap_normalized_50_fits"]
    ) / 3.0
    paper_ensemble = paper_ensemble.sort_values(
        "lightgbm_gain_split_shap_ensemble", ascending=False
    ).reset_index(drop=True)
    paper_ensemble.insert(
        0, "rank_by_lightgbm_paper_style_ensemble", np.arange(1, len(paper_ensemble) + 1)
    )

    for frame in [
        shap_per_fit,
        shap_per_imputation,
        family_ranking,
        vote_table,
        paper_ensemble,
        metrics,
        oof_df,
    ]:
        frame.insert(0, "outcome", args.score_col)
        frame.insert(0, "organ", args.organ)

    output_paths = {
        "shap_per_fit": args.output_dir / "shap_importance_per_imputation_fold.csv.gz",
        "shap_per_imputation": args.output_dir / "shap_importance_per_imputation.csv",
        "family_ranking": args.output_dir / "shap_ranking_by_tree_model.csv",
        "top_k_by_model": args.output_dir / f"shap_top{args.top_k}_by_tree_model.csv",
        "vote_table": args.output_dir / "shap_three_model_vote.csv",
        "paper_style_ensemble": args.output_dir
        / "lightgbm_paper_style_gain_split_shap_ensemble.csv",
        "metrics": args.output_dir / "shap_tree_models_cv_metrics.csv",
        "oof_predictions": args.output_dir / "shap_tree_models_oof_predictions.csv.gz",
        "summary": args.output_dir / "step07_shap_three_tree_models_mi_summary.json",
    }
    shap_per_fit.to_csv(output_paths["shap_per_fit"], index=False)
    shap_per_imputation.to_csv(output_paths["shap_per_imputation"], index=False)
    family_ranking.to_csv(output_paths["family_ranking"], index=False)
    family_ranking.loc[
        family_ranking["rank_within_model"] <= args.top_k
    ].to_csv(output_paths["top_k_by_model"], index=False)
    vote_table.to_csv(output_paths["vote_table"], index=False)
    paper_ensemble.to_csv(output_paths["paper_style_ensemble"], index=False)
    metrics.to_csv(output_paths["metrics"], index=False)
    oof_df.to_csv(output_paths["oof_predictions"], index=False)

    summary = {
        "organ": args.organ,
        "outcome": args.score_col,
        "n_participants": int(n),
        "n_selected_food_groups": int(len(foods)),
        "n_imputations": args.n_imputations,
        "n_folds": args.n_splits,
        "models": MODEL_NAMES,
        "n_fitted_models": int(
            len(MODEL_NAMES) * args.n_imputations * args.n_splits
        ),
        "top_k_for_voting": args.top_k,
        "vote_rule": (
            f"one vote when a food ranks in a model family's top {args.top_k}; "
            "consensus annotation requires at least two of three votes"
        ),
        "max_shap_samples_per_validation_fold": args.max_shap_samples_per_fold,
        "shap_evaluation": (
            "TreeExplainer on deterministic samples from held-out validation folds only"
        ),
        "shap_importance_aggregation": (
            "mean absolute SHAP normalized to sum to one within each fitted model, "
            "then averaged across 10 folds and 5 imputations"
        ),
        "fold_assignment": str(fold_path),
        "fold_assignment_source": "frozen Step 05 output",
        "step05_script": str(args.step05_script),
        "step05_script_sha256": step05_hash,
        "step05_summary": str(step05_summary_path),
        "step05_residualization_reused": (
            "covariate encoding and residualization fitted within each training fold"
        ),
        "paper_alignment": {
            "primary": (
                "LightGBM held-out SHAP plus the paper-style equal-weight mean of "
                "normalized LightGBM gain, split, and SHAP"
            ),
            "necessary_adaptation": "regression outcome and five-imputation averaging",
            "user_extension": (
                "XGBoost and Random Forest held-out SHAP with three-model Top-K voting"
            ),
        },
        "direction_warning": (
            "absolute SHAP ranks importance, not protective/harmful direction; "
            "final direction must come from the discrete association results"
        ),
        "input_audit": input_audit,
        "outputs": {key: str(value) for key, value in output_paths.items()},
    }
    output_paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nThree-model SHAP vote:", flush=True)
    print(vote_table.to_string(index=False), flush=True)
    print("\nPaper-style LightGBM gain/split/SHAP ensemble:", flush=True)
    print(paper_ensemble.to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Step 07 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
