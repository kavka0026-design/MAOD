#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the raw liver MAOD modeling table before covariate-only MICE.

This step joins the frozen 34-food exposure table to the liver age-gap
outcome and paper-aligned baseline covariates.  It deliberately performs no
statistical imputation.  Food exposures and the outcome are never imputed;
missing covariates are retained for Step 02b (MICE).

Primary analysis covariates
---------------------------
Model 1: total energy, age, sex, broad ethnicity, Townsend deprivation,
         educational attainment, smoking, continuous physical activity
         (MET-min/week), and BMI.  APOE-e4 is unavailable and is not created.
Model 2: Model 1 plus history of hypertension, diabetes, cerebrovascular
         disease, and other cardiovascular disease.

The disease definitions reproduce the ICD ranges stated in the paper, but
the temporal anchor is adapted for this MAOD analysis: an event counts as
prevalent only when its first-occurrence date is plausible for the
participant and on/before the last valid Oxford WebQ completion date.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_RUN_DIR = Path(
    f"{Path.home()}/MAOD/outputs/liver_paper_v2_20260906"
)
DEFAULT_FOOD_GROUPS = (
    DEFAULT_RUN_DIR
    / "01_food_206_34_decoded"
    / "food_groups_34_after_webq_qc.csv"
)
DEFAULT_QC_PARTICIPANTS = (
    DEFAULT_RUN_DIR
    / "00_webq_qc_corrected"
    / "webq_qc_participants.csv"
)
DEFAULT_SCORE_FILE = Path(
    f"{Path.home()}/MAOD/data/UKBB_oh2025_multi_organ_age_gap.csv"
)
DEFAULT_OUT_DIR = DEFAULT_RUN_DIR / "02_liver_modeling_table_raw"

WEBQ_ANCHOR_COLUMN = "last_valid_webq_completion_date"

# Baseline fields used directly or as transformation inputs.
BASELINE_FIELDS = {
    "age_at_recruitment": "21022-0.0",
    "year_of_birth": "34-0.0",
    "month_of_birth": "52-0.0",
    "ethnicity_raw": "21000-0.0",
    "townsend_deprivation_index": "189-0.0",
    "smoking_status": "20116-0.0",
    "bmi": "21001-0.0",
    "assessment_centre": "54-0.0",
    "physical_activity_total_met": "22040-0.0",
    "walking_met": "22037-0.0",
    "moderate_met": "22038-0.0",
    "vigorous_met": "22039-0.0",
}

EDUCATION_FIELDS = [f"6138-0.{array}" for array in range(6)]

# ISCED-style years used in UK Biobank analyses cited by the source article.
# Multiple qualifications are resolved to the largest estimated year value.
EDUCATION_YEARS = {
    1: 20.0,   # college or university degree
    2: 13.0,   # A/AS level or equivalent
    3: 10.0,   # O level/GCSE or equivalent
    4: 10.0,   # CSE or equivalent
    5: 19.0,   # NVQ/HND/HNC or equivalent
    6: 15.0,   # other professional qualification
    -7: 7.0,   # none of the above
}
EDUCATION_ALLOWED_CODES = set(EDUCATION_YEARS) | {-3}

# Complete three-character ICD ranges stated in the source paper.
DISEASE_FIELDS = {
    "hypertension_history": {
        "I10": "131286-0.0",
        "I11": "131288-0.0",
        "I12": "131290-0.0",
        "I13": "131292-0.0",
        "I15": "131294-0.0",
    },
    "diabetes_history": {
        "E11": "130708-0.0",
        "E12": "130710-0.0",
        "E13": "130712-0.0",
        "E14": "130714-0.0",
    },
    "cerebrovascular_disease_history": {
        "I60": "131360-0.0",
        "I61": "131362-0.0",
        "I62": "131364-0.0",
        "I63": "131366-0.0",
        "I64": "131368-0.0",
        "I65": "131370-0.0",
        "I66": "131372-0.0",
        "I67": "131374-0.0",
        "I68": "131376-0.0",
    },
    "other_cardiovascular_disease_history": {
        "I20": "131296-0.0",
        "I21": "131298-0.0",
        "I22": "131300-0.0",
        "I23": "131302-0.0",
        "I24": "131304-0.0",
        "I44": "131342-0.0",
        "I45": "131344-0.0",
        "I46": "131346-0.0",
        "I47": "131348-0.0",
        "I48": "131350-0.0",
        "I49": "131352-0.0",
        "I50": "131354-0.0",
        "I70": "131380-0.0",
        "I71": "131382-0.0",
        "I72": "131384-0.0",
        "I73": "131386-0.0",
        "I74": "131388-0.0",
        "I77": "131390-0.0",
        "I78": "131392-0.0",
        "I79": "131394-0.0",
        "I80": "131396-0.0",
        "I81": "131398-0.0",
        "I82": "131400-0.0",
    },
}

MODEL1_COVARIATES = [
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

MODEL2_ADDITIONAL_COVARIATES = [
    "hypertension_history",
    "diabetes_history",
    "cerebrovascular_disease_history",
    "other_cardiovascular_disease_history",
]


def split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def assert_unique_eid(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "eid" not in frame.columns:
        raise ValueError(f"{label} does not contain an eid column")
    eid = pd.to_numeric(frame["eid"], errors="coerce")
    if eid.isna().any():
        raise ValueError(f"{label} contains {int(eid.isna().sum())} invalid eids")
    frame = frame.copy()
    frame["eid"] = eid.astype(np.int64)
    duplicated = frame["eid"].duplicated(keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, "eid"].head(20).tolist()
        raise ValueError(
            f"{label} is not one row per eid; duplicate examples={examples}"
        )
    return frame


def read_header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def required_raw_columns() -> list[str]:
    columns = list(BASELINE_FIELDS.values()) + EDUCATION_FIELDS
    for group in DISEASE_FIELDS.values():
        columns.extend(group.values())
    return list(dict.fromkeys(columns))


def inspect_raw_sources(paths: list[Path]) -> tuple[dict[str, list[str]], dict[str, str]]:
    required = required_raw_columns()
    inventories: dict[str, list[str]] = {}
    for path in paths:
        header = set(read_header(path))
        inventories[str(path)] = [column for column in required if column in header]

    source_for_column: dict[str, str] = {}
    for column in required:
        sources = [path for path, columns in inventories.items() if column in columns]
        if len(sources) != 1:
            raise ValueError(
                f"Required raw column {column} must occur in exactly one UKB source; "
                f"found in {sources}"
            )
        source_for_column[column] = sources[0]
    return inventories, source_for_column


def read_raw_for_food_cohort(
    path: Path,
    selected_columns: list[str],
    food_eids: set[int],
) -> pd.DataFrame:
    usecols = ["eid"] + selected_columns
    print(
        f"Reading {path}: {len(selected_columns)} required raw columns",
        flush=True,
    )
    frame = pd.read_csv(path, usecols=usecols, low_memory=False)
    frame = assert_unique_eid(frame, str(path))
    frame = frame[frame["eid"].isin(food_eids)].copy()
    missing = food_eids - set(frame["eid"])
    if missing:
        raise ValueError(
            f"{path} is missing {len(missing)} frozen food-cohort eids; "
            f"examples={sorted(missing)[:20]}"
        )
    return frame


def merge_raw_sources(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        raise ValueError("No raw UKB source frames were supplied")
    merged = frames[0]
    for source_index, frame in enumerate(frames[1:], start=2):
        overlap = (set(merged.columns) & set(frame.columns)) - {"eid"}
        if overlap:
            raise ValueError(
                f"Raw source {source_index} unexpectedly duplicates columns: "
                f"{sorted(overlap)}"
            )
        merged = merged.merge(frame, on="eid", how="inner", validate="one_to_one")
    return assert_unique_eid(merged, "merged raw UKB covariates")


def numeric_with_allowed_values(
    series: pd.Series,
    allowed: Iterable[int],
    label: str,
    missing_codes: Iterable[int] = (-1, -3),
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    allowed_set = set(allowed)
    missing_set = set(missing_codes)
    invalid = sorted(
        set(numeric.dropna().tolist()) - allowed_set - missing_set
    )
    if invalid:
        raise ValueError(f"Unexpected {label} codes: {invalid}")
    # UKB negative response codes such as -1 (do not know) and -3
    # (prefer not to answer) are missing information, not substantive levels.
    return numeric.where(numeric.isin(allowed_set), np.nan)


def broad_ethnicity(series: pd.Series) -> pd.Series:
    """Collapse UKB coding 1001 to six broad top-level groups."""
    numeric = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=series.index, dtype=float)
    integer = numeric.fillna(-999999).astype(int)
    for broad in range(1, 7):
        out.loc[(integer == broad) | (integer // 1000 == broad)] = float(broad)
    return out


def education_years(raw: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    codes = raw[EDUCATION_FIELDS].apply(pd.to_numeric, errors="coerce")
    observed = set(codes.stack().dropna().astype(int).tolist())
    invalid = sorted(observed - EDUCATION_ALLOWED_CODES)
    if invalid:
        raise ValueError(f"Unexpected qualification codes in field 6138: {invalid}")

    mapped = codes.apply(lambda column: column.map(EDUCATION_YEARS))
    result = mapped.max(axis=1, skipna=True)
    has_positive = codes.isin([1, 2, 3, 4, 5, 6]).any(axis=1)
    has_none = codes.eq(-7).any(axis=1)
    only_prefer_not = codes.notna().any(axis=1) & mapped.isna().all(axis=1)
    audit = {
        "n_education_observed": int(result.notna().sum()),
        "n_education_missing": int(result.isna().sum()),
        "n_qualification_rows_with_positive_and_none": int(
            (has_positive & has_none).sum()
        ),
        "n_qualification_rows_only_prefer_not_to_answer": int(
            only_prefer_not.sum()
        ),
    }
    return result, audit


def clean_continuous(
    series: pd.Series,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[pd.Series, int]:
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = pd.Series(False, index=series.index)
    if minimum is not None:
        invalid |= numeric < minimum
    if maximum is not None:
        invalid |= numeric > maximum
    count = int(invalid.fillna(False).sum())
    return numeric.mask(invalid), count


def build_physical_activity(raw: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    total, n_invalid_total = clean_continuous(
        raw[BASELINE_FIELDS["physical_activity_total_met"]], minimum=0
    )
    components = pd.concat(
        [
            clean_continuous(raw[BASELINE_FIELDS[name]], minimum=0)[0]
            for name in ["walking_met", "moderate_met", "vigorous_met"]
        ],
        axis=1,
    )
    # A fallback total is valid only if all three components are observed.
    fallback = components.sum(axis=1, min_count=3)
    use_fallback = total.isna() & fallback.notna()
    result = total.where(total.notna(), fallback)
    audit = {
        "n_total_met_observed_directly": int(total.notna().sum()),
        "n_total_met_filled_from_all_three_components": int(use_fallback.sum()),
        "n_total_met_remaining_missing": int(result.isna().sum()),
        "n_invalid_negative_direct_total_met": n_invalid_total,
    }
    return result, audit


def build_birth_floor(raw: pd.DataFrame) -> pd.Series:
    year = pd.to_numeric(
        raw[BASELINE_FIELDS["year_of_birth"]], errors="coerce"
    )
    return pd.to_datetime(
        pd.DataFrame({"year": year, "month": 1, "day": 1}),
        errors="coerce",
    )


def disease_history(
    raw: pd.DataFrame,
    anchor: pd.Series,
    birth_floor: pd.Series,
    disease_name: str,
    code_to_column: dict[str, str],
) -> tuple[pd.Series, list[dict[str, object]]]:
    checks: list[pd.Series] = []
    audit_rows: list[dict[str, object]] = []
    for icd_code, column in code_to_column.items():
        date = pd.to_datetime(raw[column], errors="coerce")
        has_date = date.notna()
        after_anchor = has_date & anchor.notna() & (date > anchor)
        before_birth = has_date & birth_floor.notna() & (date < birth_floor)
        baseline = (
            has_date
            & anchor.notna()
            & (date <= anchor)
            & (birth_floor.isna() | (date >= birth_floor))
        )
        checks.append(baseline)
        audit_rows.append(
            {
                "disease_variable": disease_name,
                "icd_code": icd_code,
                "raw_column": column,
                "n_raw_dates": int(has_date.sum()),
                "n_on_or_before_anchor_and_after_birth": int(baseline.sum()),
                "n_after_anchor": int(after_anchor.sum()),
                "n_before_birth": int(before_birth.sum()),
            }
        )
    history = pd.concat(checks, axis=1).any(axis=1).astype(np.int8)
    return history, audit_rows


def load_food_groups(path: Path) -> tuple[pd.DataFrame, list[str]]:
    food = assert_unique_eid(pd.read_csv(path), "frozen 34-food table")
    food_columns = [
        column
        for column in food.columns
        if column.startswith("fg_") and column.endswith("_servings_day")
    ]
    if len(food_columns) != 34:
        raise ValueError(f"Expected 34 food groups, found {len(food_columns)}")
    unexpected = set(food.columns) - ({"eid"} | set(food_columns))
    if unexpected:
        raise ValueError(f"Unexpected columns in 34-food table: {sorted(unexpected)}")
    values = food[food_columns].apply(pd.to_numeric, errors="coerce")
    if (values < 0).any().any():
        raise ValueError("Negative values found in frozen 34-food table")
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values found in frozen 34-food table")
    food[food_columns] = values
    return food, food_columns


def load_qc_participants(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    header = read_header(path)
    required = {"eid", "sex_raw", WEBQ_ANCHOR_COLUMN}
    missing = required - set(header)
    if missing:
        raise ValueError(f"QC participant file is missing columns: {sorted(missing)}")

    energy_candidates = [
        "total_energy_kcal_day_after_duration_qc",
        "total_energy_kcal_day",
    ]
    found_energy = [column for column in energy_candidates if column in header]
    if len(found_energy) != 1:
        raise ValueError(
            "Expected exactly one supported total-energy column in QC file; "
            f"found {found_energy}"
        )
    optional = ["sex_label"] if "sex_label" in header else []
    usecols = ["eid", "sex_raw", WEBQ_ANCHOR_COLUMN, found_energy[0]] + optional
    qc = assert_unique_eid(
        pd.read_csv(path, usecols=usecols), "Step-00 QC participant table"
    )
    qc = qc.rename(columns={found_energy[0]: "total_energy_kcal_day"})
    qc[WEBQ_ANCHOR_COLUMN] = pd.to_datetime(
        qc[WEBQ_ANCHOR_COLUMN], errors="coerce"
    )
    qc["sex"] = numeric_with_allowed_values(qc["sex_raw"], [0, 1], "sex")
    qc["total_energy_kcal_day"], invalid_energy = clean_continuous(
        qc["total_energy_kcal_day"], minimum=1
    )
    return qc, {
        "source_energy_column": found_energy[0],
        "n_invalid_nonpositive_energy_set_missing": int(invalid_energy),
    }


def load_score(path: Path, score_column: str) -> pd.DataFrame:
    header = read_header(path)
    required = {"eid", score_column}
    missing = required - set(header)
    if missing:
        raise ValueError(f"Score file is missing columns: {sorted(missing)}")
    score = assert_unique_eid(
        pd.read_csv(path, usecols=["eid", score_column]),
        "multi-organ age-gap score table",
    )
    score[score_column] = pd.to_numeric(score[score_column], errors="coerce")
    score.loc[np.isinf(score[score_column]), score_column] = np.nan
    return score


def missingness_table(
    frame: pd.DataFrame,
    role_by_column: dict[str, str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column, role in role_by_column.items():
        series = frame[column]
        numeric = pd.to_numeric(series, errors="coerce")
        rows.append(
            {
                "column": column,
                "role": role,
                "n": int(len(series)),
                "n_missing": int(series.isna().sum()),
                "missing_fraction": float(series.isna().mean()),
                "n_unique_observed": int(series.nunique(dropna=True)),
                "minimum_numeric": (
                    float(numeric.min()) if numeric.notna().any() else None
                ),
                "maximum_numeric": (
                    float(numeric.max()) if numeric.notna().any() else None
                ),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build raw liver MAOD modeling table before covariate MICE"
    )
    parser.add_argument("--food-groups", type=Path, default=DEFAULT_FOOD_GROUPS)
    parser.add_argument(
        "--qc-participants", type=Path, default=DEFAULT_QC_PARTICIPANTS
    )
    parser.add_argument("--score-file", type=Path, default=DEFAULT_SCORE_FILE)
    parser.add_argument("--score-col", default="liver_z_age_gap")
    parser.add_argument("--ukb-files", required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    food, food_columns = load_food_groups(args.food_groups)
    food_eid_set = set(food["eid"].tolist())

    qc, qc_meta = load_qc_participants(args.qc_participants)
    qc_for_food = food[["eid"]].merge(
        qc,
        on="eid",
        how="left",
        validate="one_to_one",
    )
    if qc_for_food[WEBQ_ANCHOR_COLUMN].isna().any():
        examples = qc_for_food.loc[
            qc_for_food[WEBQ_ANCHOR_COLUMN].isna(), "eid"
        ].head(20).tolist()
        raise ValueError(
            "Frozen food cohort contains participants without a valid WebQ anchor; "
            f"examples={examples}"
        )

    ukb_paths = [Path(path) for path in split_csv(args.ukb_files)]
    if len(ukb_paths) != 2:
        raise ValueError(f"Expected two UKB source files, found {len(ukb_paths)}")
    inventories, source_for_column = inspect_raw_sources(ukb_paths)
    raw_parts = [
        read_raw_for_food_cohort(
            path,
            inventories[str(path)],
            food_eid_set,
        )
        for path in ukb_paths
    ]
    raw = merge_raw_sources(raw_parts)
    raw = food[["eid"]].merge(raw, on="eid", how="left", validate="one_to_one")

    covariates = pd.DataFrame({"eid": food["eid"]})
    covariates = covariates.merge(
        qc_for_food[
            [
                "eid",
                "sex",
                "total_energy_kcal_day",
                WEBQ_ANCHOR_COLUMN,
            ]
        ],
        on="eid",
        how="left",
        validate="one_to_one",
    )

    age, invalid_age = clean_continuous(
        raw[BASELINE_FIELDS["age_at_recruitment"]], minimum=18, maximum=100
    )
    bmi, invalid_bmi = clean_continuous(
        raw[BASELINE_FIELDS["bmi"]], minimum=10, maximum=100
    )
    townsend = pd.to_numeric(
        raw[BASELINE_FIELDS["townsend_deprivation_index"]], errors="coerce"
    )
    smoking_raw = pd.to_numeric(
        raw[BASELINE_FIELDS["smoking_status"]], errors="coerce"
    )
    smoking = numeric_with_allowed_values(
        smoking_raw, [0, 1, 2], "smoking status"
    )
    n_smoking_negative_response_code = int(smoking_raw.isin([-1, -3]).sum())
    education, education_audit = education_years(raw)
    activity, activity_audit = build_physical_activity(raw)

    covariates["age_at_recruitment"] = age
    covariates["ethnicity_broad"] = broad_ethnicity(
        raw[BASELINE_FIELDS["ethnicity_raw"]]
    )
    covariates["townsend_deprivation_index"] = townsend
    covariates["education_years"] = education
    covariates["smoking_status"] = smoking
    covariates["physical_activity_met_min_week"] = activity
    covariates["bmi"] = bmi
    covariates["assessment_centre"] = pd.to_numeric(
        raw[BASELINE_FIELDS["assessment_centre"]], errors="coerce"
    )

    anchor = pd.to_datetime(
        covariates[WEBQ_ANCHOR_COLUMN], errors="coerce"
    )
    birth_floor = build_birth_floor(raw)
    disease_audit_rows: list[dict[str, object]] = []
    for disease_name, fields in DISEASE_FIELDS.items():
        history, audit_rows = disease_history(
            raw=raw,
            anchor=anchor,
            birth_floor=birth_floor,
            disease_name=disease_name,
            code_to_column=fields,
        )
        covariates[disease_name] = history
        disease_audit_rows.extend(audit_rows)

    score = load_score(args.score_file, args.score_col)
    score_for_food = food[["eid"]].merge(
        score,
        on="eid",
        how="left",
        validate="one_to_one",
    )
    missing_outcome = score_for_food[args.score_col].isna()
    exclusion = score_for_food.loc[missing_outcome, ["eid"]].copy()
    exclusion["exclusion_reason"] = f"missing_or_nonfinite_{args.score_col}"

    modeling = food.merge(
        score_for_food.loc[~missing_outcome],
        on="eid",
        how="inner",
        validate="one_to_one",
    )
    modeling = modeling.merge(
        covariates,
        on="eid",
        how="left",
        validate="one_to_one",
    )

    final_columns = (
        ["eid", args.score_col]
        + food_columns
        + MODEL1_COVARIATES
        + MODEL2_ADDITIONAL_COVARIATES
        + ["assessment_centre", WEBQ_ANCHOR_COLUMN]
    )
    if len(final_columns) != len(set(final_columns)):
        raise ValueError("Duplicate columns in final modeling-table specification")
    modeling = modeling[final_columns].copy()
    modeling = assert_unique_eid(modeling, "raw liver modeling table")

    if modeling[args.score_col].isna().any():
        raise ValueError("Outcome missingness remained after outcome filtering")
    if modeling[MODEL2_ADDITIONAL_COVARIATES].isna().any().any():
        raise ValueError("Derived linked-record disease histories must be complete")

    food_complete = modeling[food_columns].notna().all(axis=1)
    constant_food = [
        column
        for column in food_columns
        if modeling[column].nunique(dropna=True) <= 1
    ]

    role_by_column: dict[str, str] = {
        "eid": "identifier",
        args.score_col: "outcome_never_impute",
        **{column: "food_exposure_never_impute" for column in food_columns},
        **{column: "model1_covariate_mice" for column in MODEL1_COVARIATES},
        **{
            column: "model2_additional_covariate_mice"
            for column in MODEL2_ADDITIONAL_COVARIATES
        },
        "assessment_centre": "cv_design_auxiliary_not_model_covariate",
        WEBQ_ANCHOR_COLUMN: "provenance_not_model_covariate",
    }
    missingness = missingness_table(modeling, role_by_column)

    variable_manifest_rows: list[dict[str, object]] = []
    for output_name, raw_column in BASELINE_FIELDS.items():
        variable_manifest_rows.append(
            {
                "output_variable": output_name,
                "raw_fields": raw_column,
                "role": "transformation_input_or_auxiliary",
            }
        )
    variable_manifest_rows.extend(
        [
            {
                "output_variable": "education_years",
                "raw_fields": ";".join(EDUCATION_FIELDS),
                "role": "model1_covariate",
            },
            {
                "output_variable": "physical_activity_met_min_week",
                "raw_fields": ";".join(
                    [
                        BASELINE_FIELDS["physical_activity_total_met"],
                        BASELINE_FIELDS["walking_met"],
                        BASELINE_FIELDS["moderate_met"],
                        BASELINE_FIELDS["vigorous_met"],
                    ]
                ),
                "role": "model1_covariate",
            },
        ]
    )
    for disease_name, fields in DISEASE_FIELDS.items():
        variable_manifest_rows.append(
            {
                "output_variable": disease_name,
                "raw_fields": ";".join(fields.values()),
                "role": "model2_additional_covariate",
            }
        )
    variable_manifest = pd.DataFrame(variable_manifest_rows)
    disease_audit = pd.DataFrame(disease_audit_rows)

    out_modeling = args.out_dir / "liver_modeling_table_raw_before_mice.csv"
    out_covariates = args.out_dir / "liver_covariates_raw_before_mice.csv"
    out_missingness = args.out_dir / "liver_modeling_missingness_before_mice.csv"
    out_manifest = args.out_dir / "step02_variable_manifest.csv"
    out_disease_audit = args.out_dir / "step02_disease_component_audit.csv"
    out_exclusion = args.out_dir / "step02_excluded_missing_liver_score_eids.csv"
    out_summary = args.out_dir / "step02_liver_modeling_table_summary.json"

    modeling.to_csv(out_modeling, index=False)
    covariates.to_csv(out_covariates, index=False)
    missingness.to_csv(out_missingness, index=False)
    variable_manifest.to_csv(out_manifest, index=False)
    disease_audit.to_csv(out_disease_audit, index=False)
    exclusion.to_csv(out_exclusion, index=False)

    summary = {
        "analysis_grain": "one row per participant with nonmissing liver age gap",
        "stage": "raw modeling table before covariate-only MICE",
        "food_groups": str(args.food_groups),
        "qc_participants": str(args.qc_participants),
        "score_file": str(args.score_file),
        "score_column": args.score_col,
        "ukb_files": [str(path) for path in ukb_paths],
        "out_dir": str(args.out_dir),
        "n_frozen_food_cohort": int(len(food)),
        "n_score_rows_total": int(len(score)),
        "n_food_participants_with_nonmissing_score": int(len(modeling)),
        "n_food_participants_excluded_missing_score": int(len(exclusion)),
        "n_food_groups": int(len(food_columns)),
        "n_complete_food_exposure_rows_for_future_ml": int(food_complete.sum()),
        "n_incomplete_food_exposure_rows_for_future_ml": int((~food_complete).sum()),
        "constant_food_groups_after_outcome_merge": constant_food,
        "model1_covariates": MODEL1_COVARIATES,
        "model2_additional_covariates": MODEL2_ADDITIONAL_COVARIATES,
        "model2_covariates": MODEL1_COVARIATES + MODEL2_ADDITIONAL_COVARIATES,
        "apoe_e4": (
            "unavailable in supplied data; omitted and never statistically imputed"
        ),
        "alcohol_frequency": (
            "not adjusted because alcohol beverages are food exposures and the "
            "source paper does not list alcohol frequency in Models 1 or 2"
        ),
        "energy_rule": (
            "total energy enters once in kcal/day; the exactly collinear kJ copy "
            "is not created"
        ),
        "physical_activity_rule": (
            "continuous summed MET-min/week from field 22040; if missing, use "
            "22037+22038+22039 only when all three components are observed"
        ),
        "education_rule": (
            "highest estimated years across baseline field-6138 qualifications: "
            "degree=20, A/AS=13, O/GCSE=10, CSE=10, NVQ/HND/HNC=19, "
            "other professional=15, none=7; -3 and absent responses remain missing"
        ),
        "education_transparency_note": (
            "the public source code begins with a prepared imputed covariate file "
            "and does not publish its education preprocessing implementation"
        ),
        "disease_history_rule": (
            "full paper-stated ICD-10 three-character ranges from first-occurrence "
            "dates; event must be on/before last valid WebQ date and not before "
            "participant birth year"
        ),
        "disease_ranges": {
            name: list(fields.keys()) for name, fields in DISEASE_FIELDS.items()
        },
        "dementia_exclusion": "none",
        "food_imputation": "none",
        "outcome_imputation": "none",
        "covariate_imputation": (
            "not performed here; planned in Step 02b using MICE m=20"
        ),
        "assessment_centre_role": (
            "retained only as an auxiliary/design variable for reproducible "
            "geographic cross-validation; not included in Models 1 or 2"
        ),
        "invalid_value_audit": {
            "n_invalid_age_set_missing": int(invalid_age),
            "n_invalid_bmi_set_missing": int(invalid_bmi),
            "n_smoking_negative_response_code_set_missing": (
                n_smoking_negative_response_code
            ),
            **education_audit,
            **activity_audit,
            **qc_meta,
        },
        "raw_column_source": source_for_column,
        "outputs": {
            "raw_modeling_table": str(out_modeling),
            "raw_covariates": str(out_covariates),
            "missingness_before_mice": str(out_missingness),
            "variable_manifest": str(out_manifest),
            "disease_component_audit": str(out_disease_audit),
            "excluded_missing_liver_score_eids": str(out_exclusion),
            "summary": str(out_summary),
        },
    }
    out_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {out_modeling}", flush=True)
    print(f"Wrote {out_covariates}", flush=True)
    print(f"Wrote {out_missingness}", flush=True)
    print(f"Wrote {out_manifest}", flush=True)
    print(f"Wrote {out_disease_audit}", flush=True)
    print(f"Wrote {out_exclusion}", flush=True)
    print(f"Wrote {out_summary}", flush=True)
    printable = {key: value for key, value in summary.items() if key != "raw_column_source"}
    print(json.dumps(printable, ensure_ascii=False, indent=2), flush=True)
    print("\nMissingness before MICE (highest first):", flush=True)
    print(
        missingness.sort_values("missing_fraction", ascending=False)
        .head(30)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
