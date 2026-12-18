#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import pandas as pd


OUTCOME = "liver_z_age_gap"

COVARIATES = [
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
    "assessment_centre",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-table", required=True)
    parser.add_argument("--mice-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--n-imputations",
        required=True,
        type=int,
        help="Number of pre-specified MICE datasets to use, starting from 01",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    raw_path = Path(args.raw_table)
    mice_dir = Path(args.mice_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(raw_path, low_memory=False)

    food_columns = [
        c for c in raw.columns
        if c.startswith("fg_")
    ]

    if len(food_columns) != 34:
        raise ValueError(
            f"Expected 34 food groups, found {len(food_columns)}"
        )

    required_raw = (
        ["eid", OUTCOME]
        + food_columns
        + COVARIATES
        + ["last_valid_webq_completion_date"]
    )
    missing_raw_columns = [
        c for c in required_raw if c not in raw.columns
    ]
    if missing_raw_columns:
        raise ValueError(
            f"Missing raw-table columns: {missing_raw_columns}"
        )

    if raw["eid"].isna().any():
        raise ValueError("Raw table contains missing eid")
    if raw["eid"].duplicated().any():
        raise ValueError("Raw table contains duplicate eid")
    if raw[OUTCOME].isna().any():
        raise ValueError("Raw table contains missing liver outcome")

    base_columns = (
        ["eid", OUTCOME]
        + food_columns
        + ["last_valid_webq_completion_date"]
    )
    base = raw[base_columns].copy()

    expected_food_missing = int(
        base[food_columns].isna().sum().sum()
    )

    checks = []

    if not 1 <= args.n_imputations <= 20:
        raise ValueError("--n-imputations must be between 1 and 20")

    for imputation in range(1, args.n_imputations + 1):
        imputed_path = mice_dir / (
            f"covariates_imputed_{imputation:02d}.csv.gz"
        )
        if not imputed_path.exists():
            raise FileNotFoundError(imputed_path)

        imputed = pd.read_csv(imputed_path, low_memory=False)

        required_imputed = ["eid"] + COVARIATES
        missing_imputed_columns = [
            c for c in required_imputed
            if c not in imputed.columns
        ]
        if missing_imputed_columns:
            raise ValueError(
                f"Imputation {imputation}: missing columns "
                f"{missing_imputed_columns}"
            )

        imputed = imputed[required_imputed].copy()

        if imputed["eid"].isna().any():
            raise ValueError(
                f"Imputation {imputation}: missing eid"
            )
        if imputed["eid"].duplicated().any():
            raise ValueError(
                f"Imputation {imputation}: duplicate eid"
            )

        merged = base.merge(
            imputed,
            on="eid",
            how="left",
            validate="one_to_one",
            sort=False,
        )

        final_columns = (
            ["eid", OUTCOME]
            + food_columns
            + COVARIATES
            + ["last_valid_webq_completion_date"]
        )
        merged = merged[final_columns]

        n_missing_covariates = int(
            merged[COVARIATES].isna().sum().sum()
        )
        n_missing_foods = int(
            merged[food_columns].isna().sum().sum()
        )

        if len(merged) != len(raw):
            raise ValueError(
                f"Imputation {imputation}: row count changed"
            )
        if merged["eid"].nunique() != len(raw):
            raise ValueError(
                f"Imputation {imputation}: eid is not unique"
            )
        if not merged["eid"].equals(raw["eid"]):
            raise ValueError(
                f"Imputation {imputation}: eid order changed"
            )
        if n_missing_covariates != 0:
            raise ValueError(
                f"Imputation {imputation}: "
                f"{n_missing_covariates} missing covariate cells"
            )
        if n_missing_foods != expected_food_missing:
            raise ValueError(
                f"Imputation {imputation}: food missingness changed"
            )

        output_path = output_dir / (
            f"liver_modeling_table_imputed_{imputation:02d}.csv.gz"
        )
        merged.to_csv(
            output_path,
            index=False,
            compression="gzip",
        )

        checks.append({
            "imputation": imputation,
            "n_rows": len(merged),
            "n_unique_eid": merged["eid"].nunique(),
            "n_food_groups": len(food_columns),
            "n_missing_outcome": int(
                merged[OUTCOME].isna().sum()
            ),
            "n_missing_food_cells": n_missing_foods,
            "n_participants_any_missing_food": int(
                merged[food_columns].isna().any(axis=1).sum()
            ),
            "n_missing_covariate_cells": n_missing_covariates,
            "output_file": str(output_path),
        })

        print(
            f"Completed imputation {imputation:02d}: "
            f"rows={len(merged)}, "
            f"food_missing={n_missing_foods}, "
            f"covariate_missing={n_missing_covariates}"
        )

    checks_table = pd.DataFrame(checks)
    checks_path = output_dir / "liver_mice_merge_checks.csv"
    checks_table.to_csv(checks_path, index=False)

    food_missingness = pd.DataFrame({
        "food_group_variable": food_columns,
        "n_missing": [
            int(base[c].isna().sum())
            for c in food_columns
        ],
    })
    food_missingness["missing_percent"] = (
        food_missingness["n_missing"] / len(base) * 100
    )
    food_missingness = food_missingness.sort_values(
        ["n_missing", "food_group_variable"],
        ascending=[False, True],
    )
    food_missingness_path = (
        output_dir / "liver_food_missingness_preserved.csv"
    )
    food_missingness.to_csv(
        food_missingness_path,
        index=False,
    )

    available_mice_files = sorted(
        mice_dir.glob("covariates_imputed_*.csv.gz")
    )

    summary = {
        "organ": "liver",
        "outcome": OUTCOME,
        "raw_table": str(raw_path),
        "mice_directory": str(mice_dir),
        "output_directory": str(output_dir),
        "n_rows": int(len(base)),
        "n_unique_eid": int(base["eid"].nunique()),
        "n_food_groups": int(len(food_columns)),
        "n_missing_outcome": int(base[OUTCOME].isna().sum()),
        "n_missing_food_cells_preserved": expected_food_missing,
        "n_participants_any_missing_food": int(
            base[food_columns].isna().any(axis=1).sum()
        ),
        "n_mice_datasets_available": int(
            len(available_mice_files)
        ),
        "n_imputations_used_primary_analysis": int(
            args.n_imputations
        ),
        "selected_imputations": list(
            range(1, args.n_imputations + 1)
        ),
        "selection_rule": (
            "first consecutively numbered imputed datasets; "
            "pre-specified without examining association results"
        ),
        "paper_alignment_note": (
            f"Primary analysis uses {args.n_imputations} completed "
            "datasets. The original paper reported five datasets "
            "and five iterations. The selected datasets come from "
            "an already completed MICE run that generated twenty."
        ),
        "food_imputation": "none",
        "food_missingness_rule": (
            "preserved as NA; no zero filling or dietary imputation"
        ),
        "covariate_missing_cells_after_merge": int(
            checks_table[
                "n_missing_covariate_cells"
            ].sum()
        ),
        "outputs": {
            "merge_checks": str(checks_path),
            "food_missingness": str(food_missingness_path),
        },
    }

    summary_path = output_dir / "step02c_merge_summary.json"
    summary["outputs"]["summary"] = str(summary_path)

    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print("Wrote:", checks_path)
    print("Wrote:", food_missingness_path)
    print("Wrote:", summary_path)
    print("Step 02c completed successfully.")


if __name__ == "__main__":
    main()
