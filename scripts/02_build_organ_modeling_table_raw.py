#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an organ-specific raw modeling table from validated common sources.

This step does not impute data and never replaces missing food intake with zero.
It intersects a nonmissing finite organ age-gap outcome with the frozen common
food and covariate cohort, preserving raw covariate and food missingness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-file", type=Path, required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--food-file", type=Path, required=True)
    parser.add_argument("--raw-covariates-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-food-groups", type=int, default=34)
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def require_unique_eid(name: str, frame: pd.DataFrame) -> None:
    if "eid" not in frame.columns:
        raise ValueError(f"{name} lacks eid")
    if frame["eid"].isna().any():
        raise ValueError(f"{name} contains missing eid")
    if frame["eid"].duplicated().any():
        raise ValueError(f"{name} contains duplicate eid")


def main() -> None:
    args = parse_args()
    for path in [args.score_file, args.food_file, args.raw_covariates_file]:
        require_file(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    score_header = pd.read_csv(args.score_file, nrows=0).columns.tolist()
    if "eid" not in score_header or args.score_col not in score_header:
        raise ValueError(
            f"Score file must contain eid and {args.score_col}; "
            f"available score columns include {score_header}"
        )
    score = pd.read_csv(args.score_file, usecols=["eid", args.score_col])
    require_unique_eid("score file", score)
    score[args.score_col] = pd.to_numeric(score[args.score_col], errors="coerce")
    score_nonmissing = score.loc[score[args.score_col].notna()].copy()
    finite_mask = np.isfinite(score_nonmissing[args.score_col].to_numpy(float))
    nonfinite_score = score_nonmissing.loc[
        ~finite_mask, ["eid", args.score_col]
    ].copy()
    score_valid = score_nonmissing.loc[finite_mask].copy()

    food_header = pd.read_csv(args.food_file, nrows=0).columns.tolist()
    food_columns = sorted(
        col
        for col in food_header
        if col.startswith("fg_") and col.endswith("_servings_day")
    )
    if len(food_columns) != args.expected_food_groups:
        raise ValueError(
            f"Expected {args.expected_food_groups} food groups, found {len(food_columns)}"
        )
    food = pd.read_csv(args.food_file, usecols=["eid"] + food_columns)
    raw_covariates = pd.read_csv(args.raw_covariates_file)
    require_unique_eid("food file", food)
    require_unique_eid("raw covariates file", raw_covariates)

    raw_covariate_columns = [col for col in raw_covariates.columns if col != "eid"]
    overlap = sorted(set(food_columns) & set(raw_covariate_columns))
    if overlap:
        raise ValueError(f"Food and covariate columns overlap unexpectedly: {overlap}")

    common_ids = set(raw_covariates["eid"])
    food_ids = set(food["eid"])
    if not common_ids.issubset(food_ids):
        raise ValueError(
            f"{len(common_ids - food_ids)} common covariate eids lack a food record"
        )

    common = raw_covariates.merge(
        food,
        on="eid",
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if len(common) != len(raw_covariates):
        raise RuntimeError("Common covariate-food merge changed row count")

    valid_score_ids = set(score_valid["eid"])
    score_outside_common = score_valid.loc[
        ~score_valid["eid"].isin(common_ids), ["eid", args.score_col]
    ].copy()
    common_without_score = raw_covariates.loc[
        ~raw_covariates["eid"].isin(valid_score_ids), ["eid"]
    ].copy()

    modeling = common.merge(
        score_valid,
        on="eid",
        how="inner",
        sort=False,
        validate="one_to_one",
    )
    modeling = modeling[
        ["eid", args.score_col] + food_columns + raw_covariate_columns
    ].copy()
    modeling = modeling.sort_values("eid").reset_index(drop=True)
    require_unique_eid("organ modeling table", modeling)
    if modeling[args.score_col].isna().any():
        raise RuntimeError("Organ modeling table contains missing outcome")
    if not np.isfinite(modeling[args.score_col].to_numpy(float)).all():
        raise RuntimeError("Organ modeling table contains non-finite outcome")

    food_missingness = pd.DataFrame(
        {
            "food_group_variable": food_columns,
            "n_missing": [int(modeling[col].isna().sum()) for col in food_columns],
        }
    )
    food_missingness["missing_percent"] = (
        100.0 * food_missingness["n_missing"] / len(modeling)
    )
    covariate_missingness = pd.DataFrame(
        {
            "covariate": raw_covariate_columns,
            "n_missing": [
                int(modeling[col].isna().sum()) for col in raw_covariate_columns
            ],
        }
    )
    covariate_missingness["missing_percent"] = (
        100.0 * covariate_missingness["n_missing"] / len(modeling)
    )

    output_paths = {
        "raw_modeling_table": args.output_dir
        / f"{args.organ}_modeling_table_raw_before_mice.csv.gz",
        "food_missingness": args.output_dir
        / f"{args.organ}_food_missingness_before_mice.csv",
        "covariate_missingness": args.output_dir
        / f"{args.organ}_covariate_missingness_before_mice.csv",
        "score_outside_common": args.output_dir
        / f"{args.organ}_valid_score_eids_outside_common_cohort.csv.gz",
        "common_without_score": args.output_dir
        / f"{args.organ}_common_cohort_eids_without_valid_score.csv.gz",
        "nonfinite_score": args.output_dir
        / f"{args.organ}_nonfinite_score_rows.csv",
        "summary": args.output_dir / f"step02_{args.organ}_raw_summary.json",
    }
    modeling.to_csv(output_paths["raw_modeling_table"], index=False)
    food_missingness.to_csv(output_paths["food_missingness"], index=False)
    covariate_missingness.to_csv(
        output_paths["covariate_missingness"], index=False
    )
    score_outside_common.to_csv(output_paths["score_outside_common"], index=False)
    common_without_score.to_csv(output_paths["common_without_score"], index=False)
    nonfinite_score.to_csv(output_paths["nonfinite_score"], index=False)

    summary = {
        "organ": args.organ,
        "score_column": args.score_col,
        "score_file": str(args.score_file),
        "food_file": str(args.food_file),
        "raw_covariates_file": str(args.raw_covariates_file),
        "n_score_file_rows": int(len(score)),
        "n_nonmissing_score_rows": int(len(score_nonmissing)),
        "n_nonfinite_nonmissing_score_rows": int(len(nonfinite_score)),
        "n_valid_score_rows": int(len(score_valid)),
        "n_common_cohort_rows": int(len(common)),
        "n_organ_modeling_rows": int(len(modeling)),
        "n_valid_score_eids_outside_common": int(len(score_outside_common)),
        "n_common_eids_without_valid_score": int(len(common_without_score)),
        "n_food_groups": int(len(food_columns)),
        "food_columns": food_columns,
        "raw_covariate_columns": raw_covariate_columns,
        "n_participants_with_any_food_missing": int(
            modeling[food_columns].isna().any(axis=1).sum()
        ),
        "n_food_missing_cells": int(
            modeling[food_columns].isna().sum().sum()
        ),
        "n_raw_covariate_missing_cells": int(
            modeling[raw_covariate_columns].isna().sum().sum()
        ),
        "outcome_distribution": {
            "mean": float(modeling[args.score_col].mean()),
            "sd": float(modeling[args.score_col].std()),
            "minimum": float(modeling[args.score_col].min()),
            "median": float(modeling[args.score_col].median()),
            "maximum": float(modeling[args.score_col].max()),
        },
        "food_missing_rule": "preserved as missing; never replaced with zero",
        "imputation_status": "not performed in this step",
        "outputs": {key: str(value) for key, value in output_paths.items()},
    }
    output_paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Step 02 organ raw table completed successfully.", flush=True)


if __name__ == "__main__":
    main()
