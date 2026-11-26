"""Unit tests for PharmaCast data loading and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import ATC_CATEGORIES, discover_csv_files, load_sales_data
from src.preprocessing import (
    check_duplicates,
    generate_data_quality_report,
    handle_missing_values,
    prepare_daily_data,
    to_long_format,
    validate_sales_values,
    validate_schema,
)


def _make_synthetic_daily_df(rows: int = 5) -> pd.DataFrame:
    """Create a small synthetic DataFrame matching the wide ATC schema."""
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    data: dict[str, object] = {
        "datum": [d.strftime("%#m/%#d/%Y") if hasattr(d, "strftime") else "" for d in dates],
    }
    # Use cross-platform formatting without %-m/%#m platform differences
    data["datum"] = [f"{d.month}/{d.day}/{d.year}" for d in dates]
    for idx, cat in enumerate(ATC_CATEGORIES):
        data[cat] = [float(idx + r + 1) for r in range(rows)]
    data["Year"] = [d.year for d in dates]
    data["Month"] = [d.month for d in dates]
    data["Hour"] = [276] * rows
    data["Weekday Name"] = [d.day_name() for d in dates]
    return pd.DataFrame(data)


def test_date_conversion_and_chronological_ordering() -> None:
    df = _make_synthetic_daily_df(4)
    # Reverse order intentionally
    shuffled = df.iloc[[3, 1, 0, 2]].reset_index(drop=True)

    prepared = prepare_daily_data(shuffled)

    assert pd.api.types.is_datetime64_any_dtype(prepared["date"])
    assert prepared["date"].is_monotonic_increasing
    assert prepared["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-01-01",
        "2020-01-02",
        "2020-01-03",
        "2020-01-04",
    ]


def test_missing_values_not_converted_to_zero() -> None:
    df = _make_synthetic_daily_df(4)
    df["date"] = pd.to_datetime(df["datum"], format="%m/%d/%Y")
    df.loc[1, "M01AB"] = np.nan
    df.loc[2, "R03"] = np.nan

    cleaned, summary = handle_missing_values(df)

    assert np.isnan(cleaned.loc[1, "M01AB"])
    assert np.isnan(cleaned.loc[2, "R03"])
    assert (cleaned.loc[[1], "M01AB"] == 0).sum() == 0

    m01ab_row = summary.loc[summary["column"] == "M01AB"].iloc[0]
    assert m01ab_row["missing_count"] == 1
    assert m01ab_row["action_taken"] == "preserved_as_nan"


def test_prepare_daily_data_preserves_missing_sales_as_nan() -> None:
    df = _make_synthetic_daily_df(4)
    df.loc[2, "N02BE"] = np.nan

    prepared = prepare_daily_data(df)
    assert np.isnan(prepared.loc[2, "N02BE"])


def test_duplicate_detection_exact_and_conflicting() -> None:
    df = _make_synthetic_daily_df(3)
    df["date"] = pd.to_datetime(df["datum"], format="%m/%d/%Y")

    # Exact duplicate row
    with_exact_dup = pd.concat([df, df.iloc[[1]]], ignore_index=True)
    deduped, report = check_duplicates(with_exact_dup)
    assert len(deduped) == 3
    assert report["exact_duplicate_rows_found"] == 1
    assert report["conflicting_duplicate_dates_count"] == 0

    # Conflicting duplicate date (same date, modified sales value)
    conflicting = df.copy()
    conflicting_row = conflicting.iloc[[0]].copy()
    conflicting_row["M01AB"] = 999.0
    with_conflict = pd.concat([conflicting, conflicting_row], ignore_index=True)

    _, conflict_report = check_duplicates(with_conflict)
    assert conflict_report["conflicting_duplicate_dates_count"] == 1
    with pytest.raises(ValueError, match="Conflicting duplicate dates"):
        prepare_daily_data(with_conflict)


def test_invalid_sales_values_detection() -> None:
    df = _make_synthetic_daily_df(4)
    df.loc[0, "M01AE"] = -2.5

    validation = validate_sales_values(df, raise_on_negative=False)
    row = validation.loc[validation["category"] == "M01AE"].iloc[0]
    assert row["negative_count"] == 1

    with pytest.raises(ValueError, match="Negative sales values detected"):
        prepare_daily_data(df, raise_on_negative=True)


def test_category_preservation_wide_and_long() -> None:
    df = _make_synthetic_daily_df(3)
    prepared = prepare_daily_data(df)

    for cat in ATC_CATEGORIES:
        assert cat in prepared.columns

    for orig_col in ["datum", "Year", "Month", "Hour", "Weekday Name"]:
        assert orig_col in prepared.columns

    long_df = to_long_format(prepared)
    assert set(long_df["category"].unique()) == set(ATC_CATEGORIES)
    assert len(long_df) == 3 * len(ATC_CATEGORIES)


def test_validate_schema_rejects_missing_columns() -> None:
    df = _make_synthetic_daily_df(3).drop(columns=["R06"])
    with pytest.raises(ValueError, match="Missing expected ATC category columns"):
        validate_schema(df)


def test_quality_report_structure() -> None:
    df = _make_synthetic_daily_df(5)
    df.loc[1, "N05C"] = np.nan
    prepared = prepare_daily_data(df)
    report = generate_data_quality_report(prepared)

    assert len(report) == len(ATC_CATEGORIES)
    n05c_row = report.loc[report["category"] == "N05C"].iloc[0]
    assert n05c_row["missing_count"] == 1
    assert n05c_row["non_null_count"] == 4
    assert n05c_row["missing_calendar_days"] == 0


def test_data_loader_missing_directory_raises(tmp_path) -> None:
    missing_dir = tmp_path / "nonexistent"
    with pytest.raises(FileNotFoundError):
        discover_csv_files(missing_dir)

    with pytest.raises(FileNotFoundError):
        load_sales_data(granularity="daily", raw_dir=missing_dir)
