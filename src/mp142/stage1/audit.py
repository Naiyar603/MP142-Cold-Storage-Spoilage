
from pathlib import Path
import json
import difflib
import pandas as pd


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

TARGET = "spoilage_pct"
GROUP_COLUMN = "chamber"

NUMERIC_COLUMNS = [
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
]

CATEGORICAL_COLUMNS = [
    "crop",
    "chamber",
]

SENTINEL_VALUES = [
    -1,
    -999,
    -9999,
    999,
    9999,
    99999,
    999999,
]

MIN_SENSOR_RUN = 10
MIN_SENSOR_DAYS = 5


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    train_path = RAW_DIR / "train.csv"
    later_path = RAW_DIR / "later.csv"
    holdout_path = RAW_DIR / "holdout_features.csv"

    required_files = [
        train_path,
        later_path,
        holdout_path,
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)
    holdout = pd.read_csv(holdout_path)

    return train, later, holdout


# =========================================================
# 1. LEAKAGE INVESTIGATION
# =========================================================

def investigate_leakage(train, holdout):

    train_features = (
        set(train.columns) - {TARGET}
    )

    holdout_features = set(
        holdout.columns
    )

    train_only = sorted(
        train_features - holdout_features
    )

    holdout_only = sorted(
        holdout_features - train_features
    )

    suspicious_names = [
        column
        for column in train_features
        if any(
            word in column.lower()
            for word in [
                "target",
                "label",
                "actual_spoilage",
                "future_spoilage",
            ]
        )
    ]

    return {
        "train_features": sorted(
            train_features
        ),

        "holdout_features": sorted(
            holdout_features
        ),

        "train_only_columns": train_only,

        "holdout_only_columns": (
            holdout_only
        ),

        "suspicious_feature_names": (
            suspicious_names
        ),

        "feature_schema_match": (
            train_features == holdout_features
        ),

        "possible_leakage": (
            bool(train_only)
            or bool(suspicious_names)
        ),

        "note": (
            "Column-level screening only. "
            "Semantic leakage must be checked separately."
        ),
    }


# =========================================================
# 2. UNIT MIX-UP INVESTIGATION
# =========================================================

def investigate_unit_mixups(df):

    report = {}

    if GROUP_COLUMN not in df.columns:

        return {
            "error": (
                f"{GROUP_COLUMN} column missing"
            )
        }

    for column in NUMERIC_COLUMNS:

        if column not in df.columns:
            continue

        group_stats = (
            df.groupby(GROUP_COLUMN)[column]
            .agg(
                count="count",
                mean="mean",
                median="median",
                minimum="min",
                maximum="max",
            )
        )

        group_medians = (
            group_stats["median"]
            .dropna()
        )

        candidates = []

        for group_value, median_value in (
            group_medians.items()
        ):

            other_medians = (
                group_medians.drop(
                    group_value
                )
            )

            if other_medians.empty:
                continue

            reference_median = (
                other_medians.median()
            )

            if reference_median == 0:
                continue

            ratio = (
                abs(median_value)
                / abs(reference_median)
            )

            # Large scale difference screening.
            if ratio >= 5 or ratio <= 0.2:

                candidates.append({
                    "group_value": str(
                        group_value
                    ),
                    "group_median": float(
                        median_value
                    ),
                    "reference_median": float(
                        reference_median
                    ),
                    "ratio": float(ratio),
                })

        report[column] = {
            "group_statistics": (
                group_stats.round(4)
                .to_dict(orient="index")
            ),

            "unit_mixup_candidates": (
                candidates
            ),

            "possible_unit_mixup": (
                bool(candidates)
            ),
        }

    return {
        "group_column": GROUP_COLUMN,
        "numeric_screening": report,
        "note": (
            "Candidates require confirmation of the "
            "actual unit and exact conversion factor."
        ),
    }


# =========================================================
# 3. SENTINEL VALUE INVESTIGATION
# =========================================================

def investigate_sentinels(df):

    report = {}

    for column in df.columns:

        matches = {}

        for value in SENTINEL_VALUES:

            count = int(
                (df[column] == value).sum()
            )

            if count > 0:

                matches[str(value)] = count

        if matches:

            report[column] = matches

    return {
        "sentinel_values_found": report,
        "total_sentinel_occurrences": sum(
            sum(counts.values())
            for counts in report.values()
        ),
    }


# =========================================================
# 4. DUPLICATE ROW INVESTIGATION
# =========================================================

def investigate_duplicates(df):

    exact_duplicate_mask = (
        df.duplicated(keep="first")
    )

    duplicate_id_values = []

    duplicate_id_extra_count = 0

    if "record_id" in df.columns:

        duplicate_id_mask = (
            df["record_id"].duplicated(
                keep="first"
            )
        )

        duplicate_id_extra_count = int(
            duplicate_id_mask.sum()
        )

        duplicate_id_values = (
            df.loc[
                df["record_id"].duplicated(
                    keep=False
                ),
                "record_id"
            ]
            .dropna()
            .unique()
            .tolist()
        )

    return {
        "exact_duplicate_extra_rows": int(
            exact_duplicate_mask.sum()
        ),

        "exact_duplicate_group_rows": int(
            df.duplicated(
                keep=False
            ).sum()
        ),

        "duplicate_record_id_extra_rows": (
            duplicate_id_extra_count
        ),

        "duplicate_record_ids": (
            duplicate_id_values
        ),
    }


# =========================================================
# 5. STUCK SENSOR INVESTIGATION
# =========================================================


def investigate_stuck_sensors(df):

    report = {}

    if "date" not in df.columns:
        return {"error": "Date column missing"}

    if GROUP_COLUMN not in df.columns:
        return {"error": "Chamber column missing"}

    working = df.copy()

    working["_audit_date"] = pd.to_datetime(
        working["date"],
        errors="coerce"
    )

    working = working.sort_values(
        [GROUP_COLUMN, "_audit_date"]
    )

    for column in NUMERIC_COLUMNS:

        if column not in working.columns:
            continue

        column_runs = []

        for chamber, group_df in working.groupby(
            GROUP_COLUMN,
            sort=False
        ):

            # Reset indexes to keep run IDs aligned
            group_df = group_df.reset_index(
                drop=True
            )

            values = group_df[column]

            run_ids = (
                values.ne(values.shift())
                .cumsum()
            )

            for _, run_df in group_df.groupby(
                run_ids,
                sort=False
            ):

                run_dates = (
                    run_df["_audit_date"]
                    .dropna()
                )

                row_count = len(run_df)

                unique_days = int(
                    run_dates.dt.date.nunique()
                )

                if (
                    row_count >= MIN_SENSOR_RUN
                    and unique_days >= MIN_SENSOR_DAYS
                ):

                    column_runs.append({
                        "chamber": str(chamber),
                        "value": run_df[column].iloc[0],
                        "row_count": int(row_count),
                        "unique_days": unique_days,
                        "start_date": str(
                            run_dates.min().date()
                        ),
                        "end_date": str(
                            run_dates.max().date()
                        ),
                    })

        if column_runs:
            report[column] = column_runs

    return {
        "minimum_rows": MIN_SENSOR_RUN,
        "minimum_distinct_days": MIN_SENSOR_DAYS,
        "suspicious_sensor_runs": report,
        "note": (
            "Repeated readings are candidates, "
            "not automatically confirmed sensor faults."
        ),
    }



# =========================================================
# 6. TARGET TYPO INVESTIGATION
# =========================================================

def investigate_target_typos(df):

    if TARGET not in df.columns:

        return {
            "target_missing": True
        }

    values = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    suspicious_mask = (
        (values > 30)
        | (values < 0)
    )

    suspicious = df.loc[
        suspicious_mask
    ].copy()

    suspicious[
        "candidate_divided_by_10"
    ] = (
        pd.to_numeric(
            suspicious[TARGET],
            errors="coerce"
        ) / 10
    )

    columns_to_show = [
        column
        for column in [
            "record_id",
            "date",
            TARGET,
            "candidate_divided_by_10",
        ]
        if column in suspicious.columns
    ]

    return {
        "candidate_count": int(
            suspicious_mask.sum()
        ),

        "candidate_records": (
            suspicious[
                columns_to_show
            ]
            .to_dict(orient="records")
        ),

        "note": (
            "Candidates are not corrected automatically. "
            "Confirm the 10x pattern before cleaning."
        ),
    }


# =========================================================
# 7. SPELLING VARIANT INVESTIGATION
# =========================================================

def normalize_category(value):

    return (
        str(value)
        .strip()
        .lower()
        .replace(".", "")
    )


def investigate_spelling_variants(
    train,
    later
):

    report = {}

    for column in CATEGORICAL_COLUMNS:

        if (
            column not in train.columns
            or column not in later.columns
        ):
            continue

        raw_values = (
            train[column]
            .dropna()
            .astype(str)
        )

        clean_values = (
            later[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        canonical_values = sorted(
            set(
                normalize_category(value)
                for value in clean_values
            )
        )

        raw_counts = (
            raw_values.value_counts()
            .to_dict()
        )

        mappings = {}

        for raw_value in raw_counts:

            normalized_raw = (
                normalize_category(
                    raw_value
                )
            )

            match = difflib.get_close_matches(
                normalized_raw,
                canonical_values,
                n=1,
                cutoff=0.55,
            )

            suggested_category = (
                match[0]
                if match
                else None
            )

            if (
                normalized_raw
                != suggested_category
            ):

                mappings[raw_value] = {
                    "count": int(
                        raw_counts[raw_value]
                    ),
                    "normalized": (
                        normalized_raw
                    ),
                    "suggested_category": (
                        suggested_category
                    ),
                }

        report[column] = {
            "raw_unique_count": int(
                raw_values.nunique()
            ),

            "clean_reference_categories": (
                canonical_values
            ),

            "true_levels": int(
                len(canonical_values)
            ),

            "variant_candidates": (
                mappings
            ),
        }

    return report


# =========================================================
# COMPLETE QUALITY AUDIT
# =========================================================

def run_quality_audit():

    train, later, holdout = load_data()

    results = {

        "dataset_shapes": {
            "train": list(train.shape),
            "later": list(later.shape),
            "holdout": list(holdout.shape),
        },

        "leakage": investigate_leakage(
            train,
            holdout
        ),

        "unit_mixups": (
            investigate_unit_mixups(
                train
            )
        ),

        "sentinel_values": (
            investigate_sentinels(
                train
            )
        ),

        "duplicates": (
            investigate_duplicates(
                train
            )
        ),

        "stuck_sensors": (
            investigate_stuck_sensors(
                train
            )
        ),

        "target_typos": (
            investigate_target_typos(
                train
            )
        ),

        "spelling_variants": (
            investigate_spelling_variants(
                train,
                later
            )
        ),
    }

    return results


# =========================================================
# SAVE JSON REPORT
# =========================================================

def save_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR
        / "stage1_quality_audit.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            default=str
        )

    return report_path


# =========================================================
# PRINT AUDIT SUMMARY
# =========================================================

def print_summary(results):

    print("=" * 60)
    print("MP142 STAGE 1 QUALITY AUDIT")
    print("=" * 60)

    print("\nDataset dimensions:")

    for name, shape in (
        results["dataset_shapes"]
    ).items():

        print(
            f"{name}: {shape[0]} rows x "
            f"{shape[1]} columns"
        )

    print("\n1. Leakage screening")

    print(
        "Possible leakage:",
        results["leakage"][
            "possible_leakage"
        ]
    )

    print(
        "Feature schema match:",
        results["leakage"][
            "feature_schema_match"
        ]
    )

    print("\n2. Unit mix-up screening")

    for column, data in (
        results["unit_mixups"][
            "numeric_screening"
        ]
    ).items():

        print(
            column,
            "Candidates:",
            len(
                data[
                    "unit_mixup_candidates"
                ]
            ),
        )

    print("\n3. Sentinel values")

    print(
        results["sentinel_values"][
            "sentinel_values_found"
        ]
    )

    print(
        "Total occurrences:",
        results["sentinel_values"][
            "total_sentinel_occurrences"
        ]
    )

    print("\n4. Duplicate rows")

    print(
        results["duplicates"][
            "exact_duplicate_extra_rows"
        ]
    )

    print("\n5. Stuck sensor candidates")

    sensor_results = (
        results["stuck_sensors"][
            "suspicious_sensor_runs"
        ]
    )

    for column, runs in (
        sensor_results.items()
    ):

        print(
            column,
            "runs:",
            len(runs)
        )

        for run in runs:

            print(
                " ",
                run["chamber"],
                "value:",
                run["value"],
                "dates:",
                run["start_date"],
                "to",
                run["end_date"],
            )

    print("\n6. Target typo candidates")

    print(
        results["target_typos"][
            "candidate_count"
        ]
    )

    print("\n7. Category variants")

    for column, data in (
        results["spelling_variants"]
    ).items():

        print(
            column,
            "raw levels:",
            data["raw_unique_count"],
            "true levels:",
            data["true_levels"],
        )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    audit_results = run_quality_audit()

    report_path = save_report(
        audit_results
    )

    print_summary(
        audit_results
    )

    print("\nReport saved at:")
    print(report_path)



"python -m src.mp142.stage1.audit_latest"
