
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

TRAIN = DATA / "train.csv"
LATER = DATA / "later.csv"
HOLDOUT = DATA / "holdout_features.csv"

TARGET = "spoilage_pct"

NUMERIC_FEATURES = [
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
]

SENTINEL_VALUES = [-999, -9999, 9999, 99999]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_datasets():
    train = pd.read_csv(TRAIN)
    later = pd.read_csv(LATER)
    holdout = pd.read_csv(HOLDOUT)

    return train, later, holdout


# --------------------------------------------------
# 1. LEAKAGE / FEATURE SCHEMA
# --------------------------------------------------

def verify_leakage(train, holdout):
    train_features = set(train.columns) - {TARGET}
    holdout_features = set(holdout.columns)

    return {
        "train_features": sorted(train_features),
        "holdout_features": sorted(holdout_features),
        "train_only_columns": sorted(train_features - holdout_features),
        "holdout_only_columns": sorted(holdout_features - train_features),
        "feature_schema_match": train_features == holdout_features,
        "semantic_leakage_review_required": True,
    }


# --------------------------------------------------
# 2. UNIT MIXUP SCREENING
# --------------------------------------------------

def verify_unit_mixup(train):
    """Screen finite, nonzero chamber medians for 10x and 100x differences."""
    candidates = []
    if "chamber" not in train.columns:
        return candidates

    for col in NUMERIC_FEATURES:
        if col not in train.columns:
            continue

        values = pd.to_numeric(train[col], errors="coerce")
        values = values.where(np.isfinite(values))
        medians = values.groupby(train["chamber"]).median()
        medians = medians[np.isfinite(medians) & medians.ne(0)]

        for i, chamber_a in enumerate(medians.index):
            for chamber_b in medians.index[i + 1:]:
                a = medians[chamber_a]
                b = medians[chamber_b]

                ratio = float(max(a, b)) / float(min(a, b))
                if 9 <= ratio <= 11 or 99 <= ratio <= 101:
                    candidates.append({
                        "column": col,
                        "chamber_a": str(chamber_a),
                        "median_a": float(a),
                        "chamber_b": str(chamber_b),
                        "median_b": float(b),
                        "ratio": round(float(ratio), 3),
                    })

    return candidates


# --------------------------------------------------
# 3. SENTINEL VALUES
# --------------------------------------------------

def verify_sentinels(train):
    """Count numeric sentinels, including strings that represent those numbers."""
    results = {}

    for col, column in train.items():
        values = pd.to_numeric(column, errors="coerce")
        counts = values[values.isin(SENTINEL_VALUES)].value_counts()

        found = {
            str(value): int(counts[value])
            for value in SENTINEL_VALUES
            if value in counts.index
        }

        if found:
            results[col] = found

    return results


# --------------------------------------------------
# 4. DUPLICATE ROWS
# --------------------------------------------------

def verify_duplicates(train):
    return {
        "duplicate_rows_including_original": int(
            train.duplicated(keep=False).sum()
        ),
        "extra_duplicate_rows": int(train.duplicated().sum()),
    }


# --------------------------------------------------
# 5. STUCK SENSORS
# --------------------------------------------------

def verify_stuck_sensors(train):
    results = []

    df = train.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for chamber, group in df.groupby("chamber"):
        group = group.sort_values("date")

        for col in NUMERIC_FEATURES:
            if col not in group.columns:
                continue

            run_ids = group[col].ne(group[col].shift()).cumsum()

            for _, run in group.groupby(run_ids):
                if len(run) < 10:
                    continue

                if run[col].nunique() != 1:
                    continue

                start = run["date"].min()
                end = run["date"].max()

                if pd.isna(start) or pd.isna(end):
                    continue

                duration = (end - start).days

                if duration >= 5:
                    results.append({
                        "column": col,
                        "chamber": str(chamber),
                        "value": float(run[col].iloc[0]),
                        "rows": int(len(run)),
                        "start_date": str(start.date()),
                        "end_date": str(end.date()),
                        "duration_days": int(duration),
                    })

    return results


# --------------------------------------------------
# 6. TARGET TYPO CANDIDATES
# --------------------------------------------------

def verify_target_typos(train):
    target = train[TARGET]

    candidates = train.loc[
        target > 30,
        ["record_id", TARGET]
    ].copy()

    candidates["value_divided_by_10"] = candidates[TARGET] / 10

    candidates["possible_x10_pattern"] = (
        candidates["value_divided_by_10"].between(0, 30)
    )

    return {
        "above_30_count": int((target > 30).sum()),
        "negative_count": int((target < 0).sum()),
        "candidate_records": candidates.to_dict("records"),
    }


# --------------------------------------------------
# 7. SPELLING / CATEGORY VARIANTS
# --------------------------------------------------

def normalize_crop(value):
    value = str(value).strip().lower()

    mapping = {
        "pot.": "potato",
        "oni.": "onion",
        "app.": "apple",
    }

    return mapping.get(value, value)


def verify_category_variants(train, later):
    results = {}

    for name, df in [
        ("train", train),
        ("later", later),
    ]:
        raw = sorted(df["crop"].dropna().unique().tolist())
        normalized = sorted(set(normalize_crop(x) for x in raw))

        results[name] = {
            "column": "crop",
            "raw_levels": raw,
            "raw_count": len(raw),
            "normalized_levels": normalized,
            "normalized_count": len(normalized),
        }

    return results


# --------------------------------------------------
# COMPLETE STAGE 1 VERIFICATION
# --------------------------------------------------

def run_stage1_completion():
    print("=" * 65)
    print("MP142 - STAGE 1 FINAL INVESTIGATION")
    print("=" * 65)

    train, later, holdout = load_datasets()

    results = {
        "dataset_sizes": {
            "train": len(train),
            "later": len(later),
            "holdout": len(holdout),
        },
        "leakage": verify_leakage(train, holdout),
        "unit_mixup_candidates": verify_unit_mixup(train),
        "sentinel_values": verify_sentinels(train),
        "duplicates": verify_duplicates(train),
        "stuck_sensor_candidates": verify_stuck_sensors(train),
        "target_typos": verify_target_typos(train),
        "category_variants": verify_category_variants(train, later),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    output_file = REPORTS / "stage1_final_investigation.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, default=str)

    print("\nDATASET SIZES")
    print(json.dumps(results["dataset_sizes"], indent=4))

    print("\nLEAKAGE")
    print(json.dumps(results["leakage"], indent=4))

    print("\nUNIT MIXUP")
    print(json.dumps(results["unit_mixup_candidates"], indent=4))

    print("\nSENTINELS")
    print(json.dumps(results["sentinel_values"], indent=4))

    print("\nDUPLICATES")
    print(json.dumps(results["duplicates"], indent=4))

    print("\nSTUCK SENSORS")
    print(json.dumps(results["stuck_sensor_candidates"], indent=4))

    print("\nTARGET TYPO CANDIDATES")
    print(json.dumps(results["target_typos"], indent=4))

    print("\nCATEGORY VARIANTS")
    print(json.dumps(results["category_variants"], indent=4))

    print("\nReport saved:")
    print(output_file)

    print("\nSTAGE 1 INVESTIGATION COMPLETED")
    print("Note: Candidates require final evidence review.")


if __name__ == "__main__":
    run_stage1_completion()




"python -m src.mp142.stage1.completion"