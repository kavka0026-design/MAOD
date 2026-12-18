#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Decode 206 Oxford WebQ foods and aggregate them into 34 food groups.

The analysis grain before averaging is participant x valid Oxford WebQ instance.
Only instances marked valid_for_diet_average by corrected Step 00 contribute.

Decoder families
----------------
1. Ordinary 100xxx-104xxx intake fields are categorical serving counts.
2. Fields 260xx/261xx are derived weights in grams and are divided by the
   serving size in Supplementary Table 2.
3. Four bread quantity fields are split between whole and refined grains using
   their corresponding multi-select bread-type fields.
4. Other oil is reconstructed as one 10-g serving when code 357 is selected in
   field 20090.

Food exposures are never statistically imputed in this step. The script does
not modify either raw UKB source file.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_MAPPING_XLSX = (
    f"{Path.home()}/MAOD/data/"
    "Machine_learning_diet_dementia_supplementary_tables_206_foods.xlsx"
)
DEFAULT_KEEP_EIDS = (
    f"{Path.home()}/MAOD/outputs/liver_paper_v2_20260906/"
    "00_webq_qc_corrected/webq_qc_keep_eids.csv"
)
DEFAULT_INSTANCE_QC = (
    f"{Path.home()}/MAOD/outputs/liver_paper_v2_20260906/"
    "00_webq_qc_corrected/webq_instance_qc.csv"
)
DEFAULT_OUT_DIR = (
    f"{Path.home()}/MAOD/outputs/liver_paper_v2_20260906/"
    "01_food_206_34_decoded"
)

WEBQ_INSTANCES = tuple(range(5))

# Oxford WebQ special quantity codes. Ordinary integer values are counts.
SERVING_CODE_MAP = {
    0.0: 0.0,
    1.0: 1.0,
    2.0: 2.0,
    3.0: 3.0,
    4.0: 4.0,
    5.0: 5.0,
    6.0: 6.0,
    200.0: 2.0,
    300.0: 3.0,
    400.0: 4.0,
    444.0: 0.25,
    500.0: 5.0,
    555.0: 0.5,
    600.0: 6.0,
}

BREAD_TYPE_FIELDS = {
    "100950": "20091",  # sliced bread
    "101020": "20092",  # baguette
    "101090": "20093",  # large bap
    "101160": "20094",  # bread roll
}
BREAD_TYPE_LABELS = {
    1: "white",
    2: "mixed",
    3: "wholemeal",
    4: "seeded",
    5: "other",
}
WHOLE_BREAD_TYPES = {2, 3, 4, 5}
REFINED_BREAD_TYPES = {1}

OTHER_OIL_FIELD = "20090"
OTHER_OIL_CODE = 357
VALID_OIL_CODES = set(range(352, 397)) - {358}


def slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text).lower())
    return re.sub(r"_+", "_", cleaned).strip("_")


def split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def physical_field_id(logical_field_id: str) -> str:
    if logical_field_id.startswith(("b-", "w-", "s-")):
        return logical_field_id[2:]
    return logical_field_id


def instance_from_column(column: str) -> int | None:
    match = re.search(r"-(\d+)\.\d+$", str(column))
    return int(match.group(1)) if match else None


def field_columns(columns: pd.Index | list[str], field_id: str) -> list[str]:
    prefix = f"{field_id}-"
    return [str(column) for column in columns if str(column).startswith(prefix)]


def columns_by_instance(columns: list[str]) -> dict[int, list[str]]:
    result: dict[int, list[str]] = defaultdict(list)
    for column in columns:
        instance = instance_from_column(column)
        if instance is not None:
            result[instance].append(column)
    return {key: sorted(value) for key, value in result.items()}


def first_numeric(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if numeric.shape[1] == 1:
        return numeric.iloc[:, 0]
    return numeric.bfill(axis=1).iloc[:, 0]


def row_mean(values: list[np.ndarray], n_rows: int) -> np.ndarray:
    if not values:
        return np.full(n_rows, np.nan, dtype=float)
    matrix = np.column_stack(values).astype(float)
    observed = np.isfinite(matrix)
    counts = observed.sum(axis=1)
    sums = np.nansum(matrix, axis=1)
    result = np.full(n_rows, np.nan, dtype=float)
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def decode_serving_codes(raw: pd.Series, field_id: str) -> pd.Series:
    numeric = pd.to_numeric(raw, errors="coerce")
    observed = numeric.dropna()
    unexpected = sorted(set(observed.unique()) - set(SERVING_CODE_MAP))
    if unexpected:
        preview = unexpected[:20]
        raise ValueError(
            f"Unexpected Oxford WebQ quantity codes for field {field_id}: {preview}"
        )
    return numeric.map(SERVING_CODE_MAP)


def load_mapping(path: Path) -> pd.DataFrame:
    mapping = pd.read_excel(path, sheet_name="Table 2", header=1)
    mapping = mapping[mapping["FieldID"].notna()].copy()
    mapping["FieldID"] = (
        mapping["FieldID"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )
    for column in ["Category", "Food Group", "Food Item"]:
        mapping[column] = mapping[column].astype(str).str.strip()
    mapping["Portion Size (grams)"] = pd.to_numeric(
        mapping["Portion Size (grams)"], errors="coerce"
    )

    invalid_portion = (
        mapping["Portion Size (grams)"].isna()
        | mapping["Portion Size (grams)"].le(0)
    )
    if invalid_portion.any():
        bad = mapping.loc[
            invalid_portion,
            ["Food Item", "FieldID", "Portion Size (grams)"],
        ]
        raise ValueError(
            "Invalid portion sizes in mapping:\n" + bad.to_string(index=False)
        )

    mapping["physical_field_id"] = mapping["FieldID"].map(physical_field_id)
    mapping["food_item_variable"] = [
        f"food_{slug(field_id)}_{slug(food_item)}_servings_day"
        for field_id, food_item in zip(mapping["FieldID"], mapping["Food Item"])
    ]
    mapping["food_group_variable"] = mapping["Food Group"].map(
        lambda value: f"fg_{slug(value)}_servings_day"
    )

    def decoder_kind(row: pd.Series) -> str:
        logical = row["FieldID"]
        physical = row["physical_field_id"]
        if logical.startswith(("b-", "w-")):
            return "bread_type_split"
        if logical == "s-20090":
            return "other_oil_binary"
        if physical.startswith(("260", "261")):
            return "continuous_grams"
        return "categorical_servings"

    mapping["decoder_kind"] = mapping.apply(decoder_kind, axis=1)
    mapping["decoder_rule"] = mapping["decoder_kind"].map(
        {
            "categorical_servings": (
                "decode 444=0.25, 555=0.5, and x00=x servings; "
                "conditional item absence within a valid completed WebQ=0"
            ),
            "continuous_grams": "UKB derived grams divided by Table 2 portion grams",
            "bread_type_split": (
                "decode quantity then split equally across selected types; "
                "white=refined and mixed/wholemeal/seeded/other=whole"
            ),
            "other_oil_binary": "field 20090 contains code 357: yes=1 serving, no=0",
        }
    )

    if len(mapping) != 206:
        raise ValueError(f"Expected 206 food items, found {len(mapping)}")
    if mapping["FieldID"].nunique() != 206:
        raise ValueError("Logical FieldID values in Table 2 are not unique")
    if mapping["physical_field_id"].nunique() != 202:
        raise ValueError(
            "Expected 202 physical fields after resolving bread/oil prefixes, found "
            f"{mapping['physical_field_id'].nunique()}"
        )
    if mapping["Food Group"].nunique() != 34:
        raise ValueError(
            f"Expected 34 food groups, found {mapping['Food Group'].nunique()}"
        )

    expected_decoder_counts = {
        "categorical_servings": 179,
        "continuous_grams": 18,
        "bread_type_split": 8,
        "other_oil_binary": 1,
    }
    observed_decoder_counts = mapping["decoder_kind"].value_counts().to_dict()
    if observed_decoder_counts != expected_decoder_counts:
        raise ValueError(
            "Unexpected decoder-family counts: "
            f"observed={observed_decoder_counts}, expected={expected_decoder_counts}"
        )
    return mapping


def read_eid_set(path: Path) -> tuple[set[int], int, int]:
    frame = pd.read_csv(path, usecols=["eid"])
    numeric = pd.to_numeric(frame["eid"], errors="coerce")
    if numeric.isna().any():
        raise ValueError(f"Invalid eid values in {path}: {int(numeric.isna().sum())}")
    numeric = numeric.astype(np.int64)
    duplicates = int(numeric.duplicated().sum())
    if duplicates:
        raise ValueError(f"Duplicate eid rows in {path}: {duplicates}")
    return set(numeric.tolist()), len(frame), duplicates


def load_analysis_cohort(
    keep_path: Path,
    ukb_files: list[Path],
) -> tuple[pd.Series, pd.DataFrame, dict[str, object]]:
    keep = pd.read_csv(keep_path)
    if "eid" not in keep.columns:
        raise ValueError(f"Keep file lacks eid column: {keep_path}")
    keep_eid = pd.to_numeric(keep["eid"], errors="coerce")
    if keep_eid.isna().any():
        raise ValueError(f"Invalid eid values in keep file: {keep_path}")
    keep_eid = keep_eid.astype(np.int64)
    if keep_eid.duplicated().any():
        raise ValueError(f"Duplicate eid values in keep file: {keep_path}")

    source_eid_sets: dict[str, set[int]] = {}
    source_rows: dict[str, int] = {}
    for path in ukb_files:
        eid_set, row_count, _ = read_eid_set(path)
        source_eid_sets[str(path)] = eid_set
        source_rows[str(path)] = row_count

    complete_eids = set(keep_eid.tolist())
    for eid_set in source_eid_sets.values():
        complete_eids &= eid_set

    analysis_eid = keep_eid[keep_eid.isin(complete_eids)].reset_index(drop=True)
    excluded = pd.DataFrame(
        {"eid": keep_eid[~keep_eid.isin(complete_eids)].reset_index(drop=True)}
    )
    excluded["exclusion_reason"] = "absent_from_at_least_one_required_ukb_source"

    audit = {
        "n_keep_eids_input": int(len(keep_eid)),
        "n_complete_source_eids": int(len(analysis_eid)),
        "n_excluded_missing_required_source": int(len(excluded)),
        "source_row_counts": source_rows,
        "source_missing_keep_eids": {
            path: int((~keep_eid.isin(eid_set)).sum())
            for path, eid_set in source_eid_sets.items()
        },
    }
    return analysis_eid, excluded, audit


def load_valid_instances(
    path: Path,
    analysis_eids: set[int],
) -> tuple[dict[int, set[int]], pd.DataFrame]:
    frame = pd.read_csv(
        path,
        usecols=["eid", "webq_instance", "valid_for_diet_average"],
    )
    frame["eid"] = pd.to_numeric(frame["eid"], errors="coerce")
    frame["webq_instance"] = pd.to_numeric(
        frame["webq_instance"], errors="coerce"
    )
    valid_flag = (
        frame["valid_for_diet_average"]
        .astype(str)
        .str.lower()
        .isin(["1", "1.0", "true"])
    )
    frame = frame[
        valid_flag
        & frame["eid"].notna()
        & frame["webq_instance"].notna()
    ].copy()
    frame["eid"] = frame["eid"].astype(np.int64)
    frame["webq_instance"] = frame["webq_instance"].astype(int)
    frame = frame[
        frame["eid"].isin(analysis_eids)
        & frame["webq_instance"].isin(WEBQ_INSTANCES)
    ].copy()

    duplicate_pairs = frame.duplicated(["eid", "webq_instance"]).sum()
    if duplicate_pairs:
        raise ValueError(
            f"Duplicate valid eid-instance pairs in Step 00 file: {duplicate_pairs}"
        )

    valid_by_instance = {
        instance: set(
            frame.loc[frame["webq_instance"].eq(instance), "eid"].tolist()
        )
        for instance in WEBQ_INSTANCES
    }
    participants_with_valid = set().union(*valid_by_instance.values())
    missing_valid = analysis_eids - participants_with_valid
    if missing_valid:
        raise ValueError(
            f"Analysis participants without any valid WebQ instance: {len(missing_valid)}"
        )
    return valid_by_instance, frame


def inspect_sources(
    paths: list[Path],
    mapping: pd.DataFrame,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, str]]:
    required_physical = sorted(mapping["physical_field_id"].unique())
    extra_type_fields = sorted(BREAD_TYPE_FIELDS.values())
    inventories: dict[str, dict[str, list[str]]] = {}

    for path in paths:
        header = pd.read_csv(path, nrows=0).columns
        inventories[str(path)] = {
            field_id: field_columns(header, field_id)
            for field_id in required_physical + extra_type_fields
            if field_columns(header, field_id)
        }

    source_for_physical: dict[str, str] = {}
    for field_id in required_physical:
        sources = [
            path for path, inventory in inventories.items() if field_id in inventory
        ]
        if len(sources) != 1:
            raise ValueError(
                f"Physical field {field_id} must occur in exactly one source; "
                f"found in {sources}"
            )
        source_for_physical[field_id] = sources[0]

    for quantity_field, type_field in BREAD_TYPE_FIELDS.items():
        quantity_source = source_for_physical[quantity_field]
        type_sources = [
            path for path, inventory in inventories.items() if type_field in inventory
        ]
        if type_sources != [quantity_source]:
            raise ValueError(
                f"Bread quantity {quantity_field} and type {type_field} are not in "
                f"the same unique source: quantity={quantity_source}, types={type_sources}"
            )

    return inventories, source_for_physical


def init_audit(mapping: pd.DataFrame) -> dict[str, dict[str, int]]:
    columns = [
        "n_valid_instance_opportunities",
        "n_raw_quantity_present",
        "n_conditional_zero_instances",
        "n_positive_decoded_instances",
        "n_unresolved_instances",
        "n_bread_multitype_instances",
        "n_bread_cross_group_multitype_instances",
    ]
    return {
        row["food_item_variable"]: {column: 0 for column in columns}
        for _, row in mapping.iterrows()
    }


def process_standard_item(
    chunk: pd.DataFrame,
    field_id: str,
    field_cols: dict[int, list[str]],
    valid_masks: dict[int, np.ndarray],
    audit: dict[str, int],
) -> np.ndarray:
    values: list[np.ndarray] = []
    n_rows = len(chunk)

    for instance in WEBQ_INSTANCES:
        valid = valid_masks[instance]
        audit["n_valid_instance_opportunities"] += int(valid.sum())
        if not valid.any():
            values.append(np.full(n_rows, np.nan))
            continue

        cols = field_cols.get(instance, [])
        if len(cols) != 1:
            raise ValueError(
                f"Expected one column for field {field_id}, instance {instance}; "
                f"found {cols}"
            )
        raw = first_numeric(chunk[cols])
        present = raw.notna().to_numpy()
        decoded = decode_serving_codes(raw, field_id).to_numpy(dtype=float)

        instance_values = np.full(n_rows, np.nan, dtype=float)
        instance_values[valid & ~present] = 0.0
        instance_values[valid & present] = decoded[valid & present]
        values.append(instance_values)

        audit["n_raw_quantity_present"] += int((valid & present).sum())
        audit["n_conditional_zero_instances"] += int((valid & ~present).sum())
        audit["n_positive_decoded_instances"] += int(
            (valid & np.isfinite(instance_values) & (instance_values > 0)).sum()
        )
    return row_mean(values, n_rows)


def process_continuous_item(
    chunk: pd.DataFrame,
    field_id: str,
    portion_grams: float,
    field_cols: dict[int, list[str]],
    valid_masks: dict[int, np.ndarray],
    audit: dict[str, int],
) -> np.ndarray:
    values: list[np.ndarray] = []
    n_rows = len(chunk)

    for instance in WEBQ_INSTANCES:
        valid = valid_masks[instance]
        audit["n_valid_instance_opportunities"] += int(valid.sum())
        cols = field_cols.get(instance, [])
        if len(cols) != 1:
            raise ValueError(
                f"Expected one column for field {field_id}, instance {instance}; "
                f"found {cols}"
            )
        raw = first_numeric(chunk[cols])
        present = raw.notna().to_numpy()
        numeric = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
        negative = valid & np.isfinite(numeric) & (numeric < 0)
        if negative.any():
            raise ValueError(
                f"Negative gram values for field {field_id}: {numeric[negative][:20]}"
            )

        instance_values = np.full(n_rows, np.nan, dtype=float)
        instance_values[valid & present] = numeric[valid & present] / portion_grams
        values.append(instance_values)

        audit["n_raw_quantity_present"] += int((valid & present).sum())
        audit["n_unresolved_instances"] += int((valid & ~present).sum())
        audit["n_positive_decoded_instances"] += int(
            (valid & np.isfinite(instance_values) & (instance_values > 0)).sum()
        )
    return row_mean(values, n_rows)


def process_bread_item(
    chunk: pd.DataFrame,
    quantity_field: str,
    target_group: str,
    quantity_cols: dict[int, list[str]],
    type_cols: dict[int, list[str]],
    valid_masks: dict[int, np.ndarray],
    audit: dict[str, int],
) -> np.ndarray:
    values: list[np.ndarray] = []
    n_rows = len(chunk)

    if target_group not in {"Whole grains", "Refined grains"}:
        raise ValueError(
            f"Bread field {quantity_field} mapped to unexpected group {target_group}"
        )

    for instance in WEBQ_INSTANCES:
        valid = valid_masks[instance]
        audit["n_valid_instance_opportunities"] += int(valid.sum())
        qcols = quantity_cols.get(instance, [])
        tcols = type_cols.get(instance, [])
        if len(qcols) != 1 or not tcols:
            raise ValueError(
                f"Incomplete bread columns for quantity {quantity_field}, instance "
                f"{instance}: quantity={qcols}, types={tcols}"
            )

        raw_quantity = first_numeric(chunk[qcols])
        quantity_present = raw_quantity.notna().to_numpy()
        quantity = decode_serving_codes(
            raw_quantity, quantity_field
        ).to_numpy(dtype=float)
        types = chunk[tcols].apply(pd.to_numeric, errors="coerce")

        instance_values = np.full(n_rows, np.nan, dtype=float)
        no_quantity = valid & ~quantity_present
        instance_values[no_quantity] = 0.0

        audit["n_raw_quantity_present"] += int((valid & quantity_present).sum())
        audit["n_conditional_zero_instances"] += int(no_quantity.sum())

        flat_types = types.to_numpy(dtype=float).ravel()
        flat_types = flat_types[np.isfinite(flat_types)]
        observed_codes = set(flat_types.astype(int))
        invalid = sorted(observed_codes - set(BREAD_TYPE_LABELS))
        if invalid:
            raise ValueError(
                f"Invalid bread-type codes for quantity field {quantity_field}: "
                f"{invalid}"
            )

        whole_count = types.isin(WHOLE_BREAD_TYPES).sum(axis=1).to_numpy()
        refined_count = types.isin(REFINED_BREAD_TYPES).sum(axis=1).to_numpy()
        type_count = whole_count + refined_count
        quantity_rows = valid & quantity_present
        resolved = quantity_rows & (type_count > 0)
        unresolved = quantity_rows & (type_count == 0)
        audit["n_unresolved_instances"] += int(unresolved.sum())
        audit["n_bread_multitype_instances"] += int(
            (resolved & (type_count > 1)).sum()
        )
        audit["n_bread_cross_group_multitype_instances"] += int(
            (resolved & (whole_count > 0) & (refined_count > 0)).sum()
        )

        target_count = (
            whole_count if target_group == "Whole grains" else refined_count
        )
        instance_values[resolved] = (
            quantity[resolved] * target_count[resolved] / type_count[resolved]
        )

        values.append(instance_values)
        audit["n_positive_decoded_instances"] += int(
            (valid & np.isfinite(instance_values) & (instance_values > 0)).sum()
        )
    return row_mean(values, n_rows)


def process_other_oil(
    chunk: pd.DataFrame,
    field_cols: dict[int, list[str]],
    valid_masks: dict[int, np.ndarray],
    audit: dict[str, int],
) -> np.ndarray:
    values: list[np.ndarray] = []
    n_rows = len(chunk)

    for instance in WEBQ_INSTANCES:
        valid = valid_masks[instance]
        audit["n_valid_instance_opportunities"] += int(valid.sum())
        cols = field_cols.get(instance, [])
        if not cols:
            raise ValueError(
                f"No field {OTHER_OIL_FIELD} columns for instance {instance}"
            )
        types = chunk[cols].apply(pd.to_numeric, errors="coerce")
        present_any = types.notna().any(axis=1).to_numpy()
        flat_types = types.to_numpy(dtype=float).ravel()
        flat_types = flat_types[np.isfinite(flat_types)]
        invalid_values = sorted(set(flat_types.astype(int)) - VALID_OIL_CODES)
        if invalid_values:
            raise ValueError(f"Invalid field 20090 codes: {invalid_values}")

        selected = types.eq(OTHER_OIL_CODE).any(axis=1).to_numpy()
        duplicate = types.eq(OTHER_OIL_CODE).sum(axis=1).gt(1).to_numpy()
        if (valid & duplicate).any():
            raise ValueError("Duplicate code 357 within a field-20090 WebQ instance")

        instance_values = np.full(n_rows, np.nan, dtype=float)
        instance_values[valid] = selected[valid].astype(float)
        values.append(instance_values)

        audit["n_raw_quantity_present"] += int((valid & present_any).sum())
        audit["n_conditional_zero_instances"] += int((valid & ~selected).sum())
        audit["n_positive_decoded_instances"] += int((valid & selected).sum())
    return row_mean(values, n_rows)


def process_source(
    path: Path,
    inventory: dict[str, list[str]],
    source_mapping: pd.DataFrame,
    analysis_eids: set[int],
    valid_by_instance: dict[int, set[int]],
    audit: dict[str, dict[str, int]],
    chunksize: int,
) -> pd.DataFrame:
    usecols = ["eid"]
    for columns in inventory.values():
        usecols.extend(columns)
    usecols = list(dict.fromkeys(usecols))

    field_instance_columns = {
        field_id: columns_by_instance(columns)
        for field_id, columns in inventory.items()
    }

    pieces: list[pd.DataFrame] = []
    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=usecols,
            chunksize=chunksize,
            low_memory=False,
        ),
        start=1,
    ):
        chunk["eid"] = pd.to_numeric(chunk["eid"], errors="coerce")
        chunk = chunk[
            chunk["eid"].notna() & chunk["eid"].isin(analysis_eids)
        ].copy()
        if chunk.empty:
            continue
        chunk["eid"] = chunk["eid"].astype(np.int64)
        valid_masks = {
            instance: chunk["eid"].isin(valid_by_instance[instance]).to_numpy()
            for instance in WEBQ_INSTANCES
        }
        print(
            f"{path.name}: chunk {chunk_number}, analysis_rows={len(chunk)}",
            flush=True,
        )

        decoded_columns: dict[str, np.ndarray | pd.Series] = {"eid": chunk["eid"]}
        for _, row in source_mapping.iterrows():
            logical = row["FieldID"]
            physical = row["physical_field_id"]
            variable = row["food_item_variable"]
            kind = row["decoder_kind"]
            item_audit = audit[variable]

            if kind == "categorical_servings":
                decoded = process_standard_item(
                    chunk,
                    physical,
                    field_instance_columns[physical],
                    valid_masks,
                    item_audit,
                )
            elif kind == "continuous_grams":
                decoded = process_continuous_item(
                    chunk,
                    physical,
                    float(row["Portion Size (grams)"]),
                    field_instance_columns[physical],
                    valid_masks,
                    item_audit,
                )
            elif kind == "bread_type_split":
                type_field = BREAD_TYPE_FIELDS[physical]
                decoded = process_bread_item(
                    chunk,
                    physical,
                    row["Food Group"],
                    field_instance_columns[physical],
                    field_instance_columns[type_field],
                    valid_masks,
                    item_audit,
                )
            elif kind == "other_oil_binary":
                decoded = process_other_oil(
                    chunk,
                    field_instance_columns[OTHER_OIL_FIELD],
                    valid_masks,
                    item_audit,
                )
            else:
                raise ValueError(f"Unknown decoder kind: {kind}")
            decoded_columns[variable] = decoded

        pieces.append(pd.DataFrame(decoded_columns))

    if not pieces:
        raise ValueError(f"No analysis rows were read from source {path}")
    result = pd.concat(pieces, ignore_index=True)
    if result["eid"].duplicated().any():
        raise ValueError(f"Duplicate participant rows after processing {path}")
    return result


def aggregate_to_groups(
    food_items: pd.DataFrame,
    mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    group_values: dict[str, pd.Series] = {"eid": food_items["eid"]}
    completeness_values: dict[str, pd.Series] = {"eid": food_items["eid"]}
    group_rows: list[dict[str, object]] = []

    for food_group, rows in mapping.groupby("Food Group", sort=True):
        item_columns = rows["food_item_variable"].tolist()
        values = food_items[item_columns].apply(pd.to_numeric, errors="coerce")
        group_variable = f"fg_{slug(food_group)}_servings_day"
        n_observed = values.notna().sum(axis=1)
        complete = n_observed.eq(len(item_columns))
        total = values.sum(axis=1, skipna=True)
        total = total.where(complete, np.nan)

        group_values[group_variable] = total
        completeness_values[f"n_observed_items__{group_variable}"] = n_observed
        completeness_values[f"is_complete__{group_variable}"] = complete.astype(int)
        completeness_values[f"is_partial__{group_variable}"] = (
            n_observed.gt(0) & ~complete
        ).astype(int)
        completeness_values[f"is_all_missing__{group_variable}"] = (
            n_observed.eq(0).astype(int)
        )

        group_rows.append(
            {
                "category": ";".join(sorted(rows["Category"].unique())),
                "food_group": food_group,
                "food_group_variable": group_variable,
                "n_food_items": int(len(rows)),
                "source_logical_field_ids": ";".join(rows["FieldID"]),
                "source_physical_field_ids": ";".join(rows["physical_field_id"]),
                "source_food_items": ";".join(rows["Food Item"]),
                "source_food_item_variables": ";".join(item_columns),
                "aggregation_rule": (
                    "sum item-level servings; group retained only when all "
                    "constituent item averages are observed"
                ),
            }
        )

    return (
        pd.DataFrame(group_values),
        pd.DataFrame(completeness_values),
        pd.DataFrame(group_rows),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode 206 Oxford WebQ food items and aggregate 34 groups"
    )
    parser.add_argument(
        "--mapping-xlsx", type=Path, default=Path(DEFAULT_MAPPING_XLSX)
    )
    parser.add_argument("--ukb-files", required=True)
    parser.add_argument("--keep-eids", type=Path, default=Path(DEFAULT_KEEP_EIDS))
    parser.add_argument(
        "--instance-qc", type=Path, default=Path(DEFAULT_INSTANCE_QC)
    )
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--chunksize", type=int, default=5000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ukb_files = [Path(value) for value in split_csv(args.ukb_files)]
    if len(ukb_files) != 2:
        raise ValueError(f"Expected exactly two UKB source files, found {ukb_files}")

    print("Loading and validating Supplementary Table 2 mapping", flush=True)
    mapping = load_mapping(args.mapping_xlsx)

    print("Resolving complete-source analysis cohort", flush=True)
    analysis_eid, excluded, cohort_audit = load_analysis_cohort(
        args.keep_eids, ukb_files
    )
    analysis_eid_set = set(analysis_eid.tolist())
    valid_by_instance, valid_instances = load_valid_instances(
        args.instance_qc, analysis_eid_set
    )

    print("Inspecting physical-field coverage across source files", flush=True)
    inventories, source_for_physical = inspect_sources(ukb_files, mapping)
    audit = init_audit(mapping)

    source_frames: list[pd.DataFrame] = []
    for path in ukb_files:
        physical_in_source = {
            field_id
            for field_id, source_path in source_for_physical.items()
            if source_path == str(path)
        }
        source_mapping = mapping[
            mapping["physical_field_id"].isin(physical_in_source)
        ].copy()
        print(
            f"Processing {path.name}: {len(source_mapping)} logical food items",
            flush=True,
        )
        source_frames.append(
            process_source(
                path=path,
                inventory=inventories[str(path)],
                source_mapping=source_mapping,
                analysis_eids=analysis_eid_set,
                valid_by_instance=valid_by_instance,
                audit=audit,
                chunksize=args.chunksize,
            )
        )

    food_items = pd.DataFrame({"eid": analysis_eid})
    for frame in source_frames:
        food_items = food_items.merge(
            frame,
            on="eid",
            how="left",
            validate="one_to_one",
        )

    item_variables = mapping["food_item_variable"].tolist()
    missing_columns = [
        variable for variable in item_variables if variable not in food_items.columns
    ]
    if missing_columns:
        raise ValueError(f"Decoded food-item columns are missing: {missing_columns}")
    food_items = food_items[["eid"] + item_variables]
    if len(food_items) != len(analysis_eid):
        raise ValueError("Participant count changed while merging decoded food sources")

    food_groups, completeness, group_mapping = aggregate_to_groups(
        food_items, mapping
    )

    audit_rows: list[dict[str, object]] = []
    mapping_by_variable = mapping.set_index("food_item_variable")
    for variable, counts in audit.items():
        row = mapping_by_variable.loc[variable]
        series = pd.to_numeric(food_items[variable], errors="coerce")
        audit_rows.append(
            {
                "food_item_variable": variable,
                "logical_field_id": row["FieldID"],
                "physical_field_id": row["physical_field_id"],
                "food_item": row["Food Item"],
                "food_group": row["Food Group"],
                "decoder_kind": row["decoder_kind"],
                **counts,
                "n_participant_values_observed": int(series.notna().sum()),
                "n_participant_values_missing": int(series.isna().sum()),
                "participant_zero_fraction": float(series.eq(0).mean()),
                "participant_mean_servings_day": (
                    float(series.mean()) if series.notna().any() else None
                ),
                "participant_max_servings_day": (
                    float(series.max()) if series.notna().any() else None
                ),
            }
        )
    decoding_audit = pd.DataFrame(audit_rows)

    group_variables = mapping["food_group_variable"].drop_duplicates().tolist()
    group_missing = {
        variable: int(food_groups[variable].isna().sum())
        for variable in group_variables
    }

    out_items = args.out_dir / "food_items_206_after_webq_qc.csv"
    out_groups = args.out_dir / "food_groups_34_after_webq_qc.csv"
    out_mapping = args.out_dir / "food_groups_34_after_webq_qc_mapping_used.csv"
    out_manifest = args.out_dir / "food_item_decoder_manifest.csv"
    out_completeness = args.out_dir / "food_groups_34_observation_completeness.csv"
    out_decoding_audit = args.out_dir / "food_item_decoding_audit.csv"
    out_excluded = args.out_dir / "step01_excluded_missing_source_eids.csv"
    out_summary = args.out_dir / "step01_extract_206_to_34_summary.json"

    food_items.to_csv(out_items, index=False)
    food_groups.to_csv(out_groups, index=False)
    group_mapping.to_csv(out_mapping, index=False)
    mapping.to_csv(out_manifest, index=False)
    completeness.to_csv(out_completeness, index=False)
    decoding_audit.to_csv(out_decoding_audit, index=False)
    excluded.to_csv(out_excluded, index=False)

    summary = {
        "analysis_unit_before_aggregation": "participant x valid Oxford WebQ instance",
        "mapping_xlsx": str(args.mapping_xlsx),
        "ukb_files": [str(path) for path in ukb_files],
        "keep_eids": str(args.keep_eids),
        "instance_qc": str(args.instance_qc),
        **cohort_audit,
        "n_rows_food_items_206": int(len(food_items)),
        "n_rows_food_groups_34": int(len(food_groups)),
        "n_valid_instance_records_analysis_cohort": int(len(valid_instances)),
        "n_logical_food_items": int(len(mapping)),
        "n_physical_food_fields": int(mapping["physical_field_id"].nunique()),
        "n_food_groups": int(mapping["Food Group"].nunique()),
        "decoder_family_counts": {
            key: int(value)
            for key, value in mapping["decoder_kind"].value_counts().items()
        },
        "serving_code_map": {
            str(key): value for key, value in SERVING_CODE_MAP.items()
        },
        "ordinary_item_missing_rule": (
            "an absent item-specific quantity response within an otherwise valid "
            "completed WebQ is interpreted as non-consumption (0 servings)"
        ),
        "continuous_item_rule": (
            "UKB derived gram weight divided by Supplementary Table 2 portion grams"
        ),
        "bread_rule": {
            "type_codes": BREAD_TYPE_LABELS,
            "refined_types": sorted(REFINED_BREAD_TYPES),
            "whole_types": sorted(WHOLE_BREAD_TYPES),
            "multiple_types": (
                "quantity split equally across selected types, preserving total servings"
            ),
            "quantity_present_type_missing": (
                "instance retained as NA for that bread item and excluded from its "
                "participant-level recall average"
            ),
            "transparency_note": (
                "the source article and public analysis code do not disclose the "
                "multi-select bread allocation algorithm"
            ),
        },
        "other_oil_rule": (
            "one 10-g serving when field 20090 contains code 357 in a valid recall; "
            "otherwise zero"
        ),
        "food_imputation": "none",
        "food_group_aggregation_rule": (
            "sum constituent item servings; food group is NA if any constituent "
            "participant-level item average is unresolved"
        ),
        "food_group_missing_participant_counts": group_missing,
        "outputs": {
            "food_items_206": str(out_items),
            "food_groups_34": str(out_groups),
            "food_group_mapping": str(out_mapping),
            "food_item_decoder_manifest": str(out_manifest),
            "food_group_completeness": str(out_completeness),
            "food_item_decoding_audit": str(out_decoding_audit),
            "excluded_missing_source_eids": str(out_excluded),
            "summary": str(out_summary),
        },
    }
    out_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {out_items}", flush=True)
    print(f"Wrote {out_groups}", flush=True)
    print(f"Wrote {out_mapping}", flush=True)
    print(f"Wrote {out_manifest}", flush=True)
    print(f"Wrote {out_completeness}", flush=True)
    print(f"Wrote {out_decoding_audit}", flush=True)
    print(f"Wrote {out_excluded}", flush=True)
    print(f"Wrote {out_summary}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
