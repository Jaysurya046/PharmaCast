"""Data validation, cleaning, and quality reporting for PharmaCast."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data_loader import (
    ATC_CATEGORIES,
    DEFAULT_RAW_DIR,
    PROJECT_ROOT,
    load_sales_data,
)

DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "daily_sales_cleaned.csv"
DEFAULT_QUALITY_REPORT_PATH = PROJECT_ROOT / "outputs" / "data_quality_report.csv"


def _resolve_date_column(df: pd.DataFrame, preferred: str = "date") -> str:
    """Resolve the active date column name from a DataFrame."""
    if preferred in df.columns:
        return preferred
    if "date" in df.columns:
        return "date"
    if "datum" in df.columns:
        return "datum"
    raise ValueError(
        f"No date column found. Expected '{preferred}', 'date', or 'datum' in {list(df.columns)}."
    )


def validate_schema(
    df: pd.DataFrame,
    expected_categories: Sequence[str] = ATC_CATEGORIES,
    date_col: str = "datum",
) -> dict[str, Any]:
    """Validate that the DataFrame matches the expected pharmaceutical sales schema.

    Args:
        df: Input sales DataFrame.
        expected_categories: Expected ATC medicine category columns.
        date_col: Expected raw or parsed date column name.

    Returns:
        Dictionary describing validated schema details.

    Raises:
        ValueError: If the DataFrame is empty, lacks a valid date column,
            lacks required category columns, or has non-numeric category columns.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty.")

    active_date_col = date_col if date_col in df.columns else (
        "date" if "date" in df.columns else ("datum" if "datum" in df.columns else None)
    )
    if active_date_col is None:
        raise ValueError(
            f"Missing date column ('{date_col}', 'date', or 'datum'). "
            f"Available columns: {list(df.columns)}"
        )

    missing_categories = [cat for cat in expected_categories if cat not in df.columns]
    if missing_categories:
        raise ValueError(
            f"Missing expected ATC category columns: {missing_categories}. "
            f"Available columns: {list(df.columns)}"
        )

    non_numeric = [
        cat for cat in expected_categories if not pd.api.types.is_numeric_dtype(df[cat])
    ]
    if non_numeric:
        raise ValueError(
            f"Category columns must be numeric, found non-numeric dtypes for: {non_numeric}"
        )

    return {
        "valid": True,
        "date_column": active_date_col,
        "category_columns": list(expected_categories),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
    }


def handle_missing_values(
    df: pd.DataFrame,
    category_cols: Sequence[str] = ATC_CATEGORIES,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit and handle missing values without converting missing sales to zero.

    Rows with unparseable/missing dates are removed because they cannot be placed
    on a time series index. Missing sales observations in category columns are
    explicitly preserved as ``NaN`` so missing values are never fabricated as zero.

    Args:
        df: Sales DataFrame with parsed ``date`` column.
        category_cols: ATC category sales columns.
        date_col: Name of the datetime column.

    Returns:
        Tuple of ``(cleaned_df, missing_summary_df)``.
    """
    working = df.copy()
    active_date_col = _resolve_date_column(working, preferred=date_col)

    summary_rows: list[dict[str, Any]] = []
    total_rows = len(working)
    for col in working.columns:
        missing_count = int(working[col].isna().sum())
        summary_rows.append(
            {
                "column": col,
                "is_category": col in category_cols,
                "missing_count": missing_count,
                "missing_pct": round((missing_count / total_rows) * 100, 4) if total_rows else 0.0,
                "action_taken": (
                    "dropped_rows_with_missing_date"
                    if col == active_date_col and missing_count > 0
                    else "preserved_as_nan"
                ),
            }
        )

    if working[active_date_col].isna().any():
        working = working.loc[working[active_date_col].notna()].copy()

    return working, pd.DataFrame(summary_rows)


def check_duplicates(
    df: pd.DataFrame,
    date_col: str = "date",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect exact row duplicates and duplicate dates.

    Exact full-row duplicates are removed (keeping the first occurrence).
    Duplicate dates with differing non-date values are preserved and flagged
    in the returned summary rather than silently overwritten.

    Args:
        df: Sales DataFrame.
        date_col: Name of the date column.

    Returns:
        Tuple of ``(deduplicated_df, duplicate_report)``.
    """
    working = df.copy()
    active_date_col = _resolve_date_column(working, preferred=date_col)

    exact_duplicate_count = int(working.duplicated().sum())
    if exact_duplicate_count > 0:
        working = working.drop_duplicates(keep="first").copy()

    duplicate_date_mask = working.duplicated(subset=[active_date_col], keep=False)
    duplicate_date_count = int(working.duplicated(subset=[active_date_col], keep="first").sum())
    duplicate_dates = (
        sorted(working.loc[duplicate_date_mask, active_date_col].astype(str).unique().tolist())
        if duplicate_date_count > 0
        else []
    )

    report = {
        "exact_duplicate_rows_found": exact_duplicate_count,
        "exact_duplicate_rows_removed": exact_duplicate_count,
        "conflicting_duplicate_dates_count": duplicate_date_count,
        "conflicting_duplicate_dates": duplicate_dates,
    }
    return working, report


def validate_sales_values(
    df: pd.DataFrame,
    category_cols: Sequence[str] = ATC_CATEGORIES,
    raise_on_negative: bool = False,
) -> pd.DataFrame:
    """Validate sales quantities across categories without deleting outliers.

    Checks for negative values, infinite values, zero counts, and IQR-based
    outliers (for diagnostic reporting only).

    Args:
        df: Sales DataFrame.
        category_cols: ATC category sales columns to validate.
        raise_on_negative: If True, raises ValueError when negative sales exist.

    Returns:
        DataFrame with per-category validation statistics.

    Raises:
        ValueError: If ``raise_on_negative`` is True and negative values are found,
            or if infinite values are present.
    """
    rows: list[dict[str, Any]] = []
    negatives_found: dict[str, int] = {}

    for cat in category_cols:
        series = df[cat]
        non_null = series.dropna()
        neg_count = int((non_null < 0).sum())
        inf_count = int(np.isinf(non_null).sum()) if not non_null.empty else 0
        zero_count = int((non_null == 0).sum())

        if neg_count > 0:
            negatives_found[cat] = neg_count
        if inf_count > 0:
            raise ValueError(f"Infinite sales values detected in category '{cat}'.")

        if not non_null.empty:
            q25 = float(non_null.quantile(0.25))
            q75 = float(non_null.quantile(0.75))
            iqr = q75 - q25
            lower_fence = q25 - 1.5 * iqr
            upper_fence = q75 + 1.5 * iqr
            outlier_count = int(((non_null < lower_fence) | (non_null > upper_fence)).sum())
            min_val = float(non_null.min())
            max_val = float(non_null.max())
        else:
            outlier_count = 0
            min_val = np.nan
            max_val = np.nan

        rows.append(
            {
                "category": cat,
                "non_null_count": int(len(non_null)),
                "missing_count": int(series.isna().sum()),
                "negative_count": neg_count,
                "infinite_count": inf_count,
                "zero_count": zero_count,
                "iqr_outlier_count": outlier_count,
                "min_value": min_val,
                "max_value": max_val,
            }
        )

    if raise_on_negative and negatives_found:
        raise ValueError(f"Negative sales values detected: {negatives_found}")

    return pd.DataFrame(rows)


def prepare_daily_data(
    df: pd.DataFrame,
    category_cols: Sequence[str] = ATC_CATEGORIES,
    date_col: str = "datum",
    raise_on_negative: bool = True,
) -> pd.DataFrame:
    """Clean, validate, and chronologically order the daily pharmaceutical sales dataset.

    Preserves all original columns and units of measurement, parses dates into a
    canonical ``date`` datetime column, removes exact duplicates, preserves missing
    sales values as ``NaN``, validates sales quantities, and sorts chronologically.

    Args:
        df: Raw daily sales DataFrame.
        category_cols: ATC category sales columns.
        date_col: Source date column in the raw dataset.
        raise_on_negative: Whether to raise an error on negative sales quantities.

    Returns:
        Cleaned daily sales DataFrame sorted chronologically by ``date``.
    """
    working = df.copy()
    validate_schema(working, expected_categories=category_cols, date_col=date_col)

    source_col = date_col if date_col in working.columns else _resolve_date_column(working)
    if "date" not in working.columns:
        working["date"] = pd.to_datetime(working[source_col], format="%m/%d/%Y", errors="coerce")
        if working["date"].isna().all() and working[source_col].notna().any():
            working["date"] = pd.to_datetime(working[source_col], format="mixed", errors="coerce")
    elif not pd.api.types.is_datetime64_any_dtype(working["date"]):
        working["date"] = pd.to_datetime(working["date"], format="mixed", errors="coerce")

    working, _ = handle_missing_values(working, category_cols=category_cols, date_col="date")
    working, dup_report = check_duplicates(working, date_col="date")

    if dup_report["conflicting_duplicate_dates_count"] > 0:
        raise ValueError(
            "Conflicting duplicate dates detected with differing sales values: "
            f"{dup_report['conflicting_duplicate_dates'][:5]}"
        )

    validate_sales_values(
        working,
        category_cols=category_cols,
        raise_on_negative=raise_on_negative,
    )

    working = working.sort_values("date", ascending=True).reset_index(drop=True)

    ordered_cols = ["date"] + [c for c in working.columns if c != "date"]
    return working[ordered_cols]


def generate_data_quality_report(
    df: pd.DataFrame,
    category_cols: Sequence[str] = ATC_CATEGORIES,
    date_col: str = "date",
) -> pd.DataFrame:
    """Generate a comprehensive per-category data quality report.

    Args:
        df: Cleaned or raw daily sales DataFrame with a datetime column.
        category_cols: ATC category sales columns.
        date_col: Datetime column name.

    Returns:
        DataFrame with completeness, validity, continuity, and distribution metrics
        for each ATC category.
    """
    active_date_col = _resolve_date_column(df, preferred=date_col)
    dates = pd.to_datetime(df[active_date_col], errors="coerce").dropna()

    min_date = dates.min() if not dates.empty else pd.NaT
    max_date = dates.max() if not dates.empty else pd.NaT
    if pd.notna(min_date) and pd.notna(max_date):
        expected_range = pd.date_range(min_date, max_date, freq="D")
        expected_days = int(len(expected_range))
        missing_calendar_days = int(len(expected_range.difference(dates)))
    else:
        expected_days = 0
        missing_calendar_days = 0

    duplicate_dates = int(dates.duplicated().sum())
    validation_df = validate_sales_values(df, category_cols=category_cols, raise_on_negative=False)

    report_rows: list[dict[str, Any]] = []
    total_rows = int(len(df))
    for _, val_row in validation_df.iterrows():
        cat = val_row["category"]
        series = df[cat].dropna()
        non_null_count = int(val_row["non_null_count"])
        missing_count = int(val_row["missing_count"])
        zero_count = int(val_row["zero_count"])

        report_rows.append(
            {
                "category": cat,
                "row_count": total_rows,
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "missing_pct": round((missing_count / total_rows) * 100, 4) if total_rows else 0.0,
                "zero_count": zero_count,
                "zero_pct": round((zero_count / non_null_count) * 100, 4) if non_null_count else 0.0,
                "negative_count": int(val_row["negative_count"]),
                "duplicate_date_count": duplicate_dates,
                "min_date": min_date.strftime("%Y-%m-%d") if pd.notna(min_date) else None,
                "max_date": max_date.strftime("%Y-%m-%d") if pd.notna(max_date) else None,
                "expected_calendar_days": expected_days,
                "missing_calendar_days": missing_calendar_days,
                "min_value": round(float(series.min()), 4) if not series.empty else np.nan,
                "q25": round(float(series.quantile(0.25)), 4) if not series.empty else np.nan,
                "median": round(float(series.median()), 4) if not series.empty else np.nan,
                "mean": round(float(series.mean()), 4) if not series.empty else np.nan,
                "q75": round(float(series.quantile(0.75)), 4) if not series.empty else np.nan,
                "max_value": round(float(series.max()), 4) if not series.empty else np.nan,
                "std_dev": round(float(series.std()), 4) if len(series) > 1 else np.nan,
                "iqr_outlier_count": int(val_row["iqr_outlier_count"]),
            }
        )

    return pd.DataFrame(report_rows)


def to_long_format(
    df: pd.DataFrame,
    category_cols: Sequence[str] = ATC_CATEGORIES,
    date_col: str = "date",
) -> pd.DataFrame:
    """Convert wide daily ATC sales DataFrame into tidy long format.

    Args:
        df: Wide-format daily sales DataFrame.
        category_cols: ATC category columns to unpivot.
        date_col: Date column name to preserve as identifier.

    Returns:
        DataFrame with columns ``[date_col, 'category', 'sales']`` sorted by
        category and date.
    """
    active_date_col = _resolve_date_column(df, preferred=date_col)
    long_df = df.melt(
        id_vars=[active_date_col],
        value_vars=list(category_cols),
        var_name="category",
        value_name="sales",
    )
    return long_df.sort_values(["category", active_date_col]).reset_index(drop=True)


def run_preprocessing_pipeline(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    cleaned_output_path: Path | str = DEFAULT_PROCESSED_PATH,
    report_output_path: Path | str = DEFAULT_QUALITY_REPORT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute end-to-end daily preprocessing and export cleaned data and quality report."""
    raw_daily = load_sales_data(granularity="daily", raw_dir=raw_dir, parse_dates=False)
    cleaned_df = prepare_daily_data(raw_daily)
    quality_report = generate_data_quality_report(cleaned_df)

    cleaned_path = Path(cleaned_output_path)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    report_path = Path(report_output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    quality_report.to_csv(report_path, index=False)

    return cleaned_df, quality_report


if __name__ == "__main__":
    cleaned, report = run_preprocessing_pipeline()
    print(f"Saved cleaned daily dataset: {DEFAULT_PROCESSED_PATH} ({cleaned.shape})")
    print(f"Saved data quality report: {DEFAULT_QUALITY_REPORT_PATH} ({report.shape})")
