#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge an organ-specific raw analysis subset with common MICE covariates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-table", type=Path, required=True)
    parser.add_argument("--mice-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--n-imputations", type=int, default=5)
    return parser.parse_args()


def require_unique_eid(name: str, frame: pd.DataFrame) -> None:
    if "eid" not in frame.columns:
        raise ValueError(f"{name} lacks eid")
    if frame["eid"].isna().any():
        raise ValueError(f"{name} contains missing eid")
    if frame["eid"].duplicated().any():
        raise ValueError(f"{name} contains duplicate eid")


def main() -> None:
    args = parse_args()
    if args.n_imputations != 5:
        raise ValueError("Primary paper-aligned analysis requires 5 imputations")
    if not args.raw_table.exists():
        raise FileNotFoundError(args.raw_table)
    if not args.mice_dir.exists():
        raise FileNotFoundError(args.mice_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.raw_table)
    require_unique_eid("raw organ table", raw)
    if args.score_col not in raw.columns:
        raise ValueError(f"Raw organ table lacks outcome {args.score_col}")
    food_columns = sorted(
        col
        for col in raw.columns
        if col.startswith("fg_") and col.endswith("_servings_day")
    )
    if len(food_columns) != 34:
        raise ValueError(f"Expected 34 food groups, found {len(food_columns)}")
    analysis = raw[["eid", args.score_col] + food_columns].copy()
    raw_eid_order = analysis["eid"].astype(str).tolist()
    expected_food_missing = int(analysis[food_columns].isna().sum().sum())
    expected_people_food_missing = int(
        analysis[food_columns].isna().any(axis=1).sum()
    )

    checks = []
    covariate_columns_reference = None
    output_tables = []
    for imputation in range(1, args.n_imputations + 1):
        mice_path = args.mice_dir / f"covariates_imputed_{imputation:02d}.csv.gz"
        if not mice_path.exists():
            raise FileNotFoundError(mice_path)
        mice = pd.read_csv(mice_path)
        require_unique_eid(f"MICE imputation {imputation:02d}", mice)
        covariate_columns = [col for col in mice.columns if col != "eid"]
        if covariate_columns_reference is None:
            covariate_columns_reference = covariate_columns
        elif covariate_columns != covariate_columns_reference:
            raise ValueError(
                f"Covariate columns differ in MICE imputation {imputation:02d}"
            )

        missing_eids = set(analysis["eid"]) - set(mice["eid"])
        if missing_eids:
            raise ValueError(
                f"MICE imputation {imputation:02d} lacks {len(missing_eids)} organ eids"
            )
        merged = analysis.merge(
            mice,
            on="eid",
            how="left",
            sort=False,
            validate="one_to_one",
        )
        if len(merged) != len(analysis):
            raise RuntimeError(
                f"Row count changed in imputation {imputation:02d} merge"
            )
        if merged["eid"].astype(str).tolist() != raw_eid_order:
            raise RuntimeError(
                f"eid order changed in imputation {imputation:02d} merge"
            )
        covariate_missing = int(
            merged[covariate_columns_reference].isna().sum().sum()
        )
        food_missing = int(merged[food_columns].isna().sum().sum())
        people_food_missing = int(
            merged[food_columns].isna().any(axis=1).sum()
        )
        if covariate_missing != 0:
            raise ValueError(
                f"Imputation {imputation:02d} has {covariate_missing} covariate missing cells"
            )
        if food_missing != expected_food_missing:
            raise ValueError(
                f"Food missingness changed in imputation {imputation:02d}"
            )
        if people_food_missing != expected_people_food_missing:
            raise ValueError(
                f"Participant-level food missingness changed in imputation {imputation:02d}"
            )

        output_path = args.output_dir / (
            f"{args.organ}_modeling_table_imputed_{imputation:02d}.csv.gz"
        )
        merged.to_csv(output_path, index=False)
        output_tables.append(str(output_path))
        checks.append(
            {
                "imputation": imputation,
                "n_rows": int(len(merged)),
                "n_unique_eids": int(merged["eid"].nunique()),
                "n_food_groups": int(len(food_columns)),
                "outcome_missing": int(merged[args.score_col].isna().sum()),
                "food_missing_cells": food_missing,
                "participants_with_any_food_missing": people_food_missing,
                "covariate_missing_cells": covariate_missing,
                "output_file": str(output_path),
            }
        )
        print(
            f"Completed imputation {imputation:02d}: "
            f"rows={len(merged)}, food_missing={food_missing}, "
            f"covariate_missing={covariate_missing}",
            flush=True,
        )

    checks_table = pd.DataFrame(checks)
    checks_path = args.output_dir / f"{args.organ}_mice_merge_checks.csv"
    checks_table.to_csv(checks_path, index=False)
    food_missingness = pd.DataFrame(
        {
            "food_group_variable": food_columns,
            "n_missing": [int(analysis[col].isna().sum()) for col in food_columns],
        }
    )
    food_missingness["missing_percent"] = (
        100.0 * food_missingness["n_missing"] / len(analysis)
    )
    food_missingness_path = (
        args.output_dir / f"{args.organ}_food_missingness_preserved.csv"
    )
    food_missingness.to_csv(food_missingness_path, index=False)

    summary_path = args.output_dir / f"step02c_{args.organ}_merge_summary.json"
    summary = {
        "organ": args.organ,
        "score_column": args.score_col,
        "raw_table": str(args.raw_table),
        "mice_directory": str(args.mice_dir),
        "n_imputations": args.n_imputations,
        "n_rows_per_imputation": int(len(analysis)),
        "n_food_groups": int(len(food_columns)),
        "food_columns": food_columns,
        "imputed_covariate_columns": covariate_columns_reference,
        "food_missing_rule": "preserved; food values are never imputed or set to zero",
        "mice_rule": "reuse the pre-specified first five common MICE datasets",
        "outputs": {
            "modeling_tables": output_tables,
            "merge_checks": str(checks_path),
            "food_missingness": str(food_missingness_path),
            "summary": str(summary_path),
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Step 02c organ-MICE merge completed successfully.", flush=True)


if __name__ == "__main__":
    main()
