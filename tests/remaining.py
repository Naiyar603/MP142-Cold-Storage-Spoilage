
import pandas as pd

from src.mp142.stage1.completion import (
    normalize_crop,
    verify_duplicates,
    verify_target_typos,
    verify_leakage,
    verify_category_variants,
)


def test_crop_normalization():
    assert normalize_crop("Potato") == "potato"
    assert normalize_crop(" POTATO ") == "potato"
    assert normalize_crop("pot.") == "potato"

    assert normalize_crop("ONION") == "onion"
    assert normalize_crop("oni.") == "onion"

    assert normalize_crop("Apple") == "apple"
    assert normalize_crop("app.") == "apple"


def test_duplicate_detection():
    df = pd.DataFrame({
        "record_id": [1, 2, 2],
        "value": [10, 20, 20],
    })

    result = verify_duplicates(df)

    assert result["extra_duplicate_rows"] == 1
    assert result["duplicate_rows_including_original"] == 2


def test_target_typo_detection():
    df = pd.DataFrame({
        "record_id": ["A", "B", "C"],
        "spoilage_pct": [5.0, 80.0, 100.3],
    })

    result = verify_target_typos(df)

    assert result["above_30_count"] == 2
    assert result["negative_count"] == 0
    assert len(result["candidate_records"]) == 2


def test_leakage_schema():
    train = pd.DataFrame({
        "record_id": [1],
        "temp_set_c": [5],
        "spoilage_pct": [10],
    })

    holdout = pd.DataFrame({
        "record_id": [2],
        "temp_set_c": [6],
    })

    result = verify_leakage(train, holdout)

    assert result["feature_schema_match"] is True
    assert result["train_only_columns"] == []


def test_category_variants():
    train = pd.DataFrame({
        "crop": ["Potato", "pot.", "ONION", "apple"]
    })

    later = pd.DataFrame({
        "crop": ["potato", "onion", "apple"]
    })

    result = verify_category_variants(train, later)

    assert result["train"]["normalized_count"] == 3
    assert result["later"]["normalized_count"] == 3
