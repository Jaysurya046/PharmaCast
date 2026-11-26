"""Data discovery, inspection, and loading utilities for PharmaCast."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

ATC_CATEGORIES: tuple[str, ...] = (
    "M01AB",
    "M01AE",
    "N02BA",
    "N02BE",
    "N05B",
    "N05C",
    "R03",
    "R06",
)

ATC_DESCRIPTIONS: dict[str, str] = {
    "M01AB": "Anti-inflammatory and antirheumatic products, non-steroids (Acetic acid derivatives)",
    "M01AE": "Anti-inflammatory and antirheumatic products, non-steroids (Propionic acid derivatives)",
    "N02BA": "Other analgesics and antipyretics (Salicylic acid and derivatives)",
    "N02BE": "Other analgesics and antipyretics (Pyrazolones and Anilides)",
    "N05B": "Psycholeptics drugs (Anxiolytic drugs)",
    "N05C": "Psycholeptics drugs (Hypnotics and sedatives drugs)",
    "R03": "Drugs for obstructive airway diseases",
    "R06": "Antihistamines for systemic use",
}

GRANULARITY_FILENAMES: dict[str, str] = {
    "daily": "salesdaily.csv",
    "hourly": "saleshourly.csv",
    "weekly": "salesweekly.csv",
    "monthly": "salesmonthly.csv",
}

DATE_FORMATS: dict[str, str] = {
    "daily": "%m/%d/%Y",
    "weekly": "%m/%d/%Y",
    "hourly": "%m/%d/%Y %H:%M",
    "monthly": "%Y-%m-%d",
}


def discover_csv_files(raw_dir: Path | str = DEFAULT_RAW_DIR) -> list[Path]:
    """Discover all CSV files inside the raw data directory.

    Args:
        raw_dir: Directory containing raw CSV files.

    Returns:
        Sorted list of Path objects for all CSV files found.

    Raises:
        FileNotFoundError: If ``raw_dir`` does not exist or contains no CSV files.
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {raw_path}. "
            "Place the downloaded Kaggle CSV files in data/raw/."
        )

    csv_files = sorted(raw_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_path}. "
            "Ensure the Pharma Sales CSV files are extracted into data/raw/."
        )
    return csv_files


def _infer_granularity(file_path: Path) -> str | None:
    """Infer dataset granularity from filename if it matches known files."""
    name_lower = file_path.name.lower()
    for granularity, expected_name in GRANULARITY_FILENAMES.items():
        if name_lower == expected_name:
            return granularity
    return None


def _parse_datum_series(series: pd.Series, granularity: str | None = None) -> pd.Series:
    """Parse date/datetime strings according to known dataset formats."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    fmt = DATE_FORMATS.get(granularity) if granularity else None
    if fmt:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed

    return pd.to_datetime(series, format="mixed", errors="coerce")


def inspect_dataset(file_path: Path | str, sample_rows: int = 5) -> dict[str, Any]:
    """Inspect a CSV dataset without modifying the underlying file.

    Args:
        file_path: Path to the CSV file.
        sample_rows: Number of sample rows to include in the inspection summary.

    Returns:
        Dictionary containing file metadata, schema, missing counts, duplicates,
        date range, and sample rows.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the file cannot be read as a valid non-empty CSV.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset file is empty: {path}")

    granularity = _infer_granularity(path)
    date_col = "datum" if "datum" in df.columns else ("date" if "date" in df.columns else None)

    min_date: str | None = None
    max_date: str | None = None
    invalid_date_count = 0
    if date_col is not None:
        parsed_dates = _parse_datum_series(df[date_col], granularity=granularity)
        invalid_date_count = int(parsed_dates.isna().sum())
        valid_dates = parsed_dates.dropna()
        if not valid_dates.empty:
            min_date = str(valid_dates.min())
            max_date = str(valid_dates.max())

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    negative_counts = {
        col: int((df[col] < 0).sum()) for col in numeric_cols if (df[col] < 0).any()
    }
    category_cols_present = [col for col in ATC_CATEGORIES if col in df.columns]

    return {
        "file_name": path.name,
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "granularity": granularity or "unknown",
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "category_columns": category_cols_present,
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "date_column": date_col,
        "min_date": min_date,
        "max_date": max_date,
        "invalid_date_count": invalid_date_count,
        "negative_value_counts": negative_counts,
        "sample_head": df.head(sample_rows),
    }


def load_sales_data(
    granularity: str = "daily",
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    file_path: Path | str | None = None,
    parse_dates: bool = True,
) -> pd.DataFrame:
    """Load pharmaceutical sales data for a given granularity or explicit path.

    Args:
        granularity: One of ``'daily'``, ``'hourly'``, ``'weekly'``, ``'monthly'``.
            Ignored if ``file_path`` is explicitly provided.
        raw_dir: Directory containing the raw CSV files.
        file_path: Optional explicit path to a CSV file.
        parse_dates: Whether to add/convert a parsed ``date`` datetime column.

    Returns:
        Pandas DataFrame with the loaded sales data.

    Raises:
        ValueError: If ``granularity`` is unsupported or CSV parsing fails.
        FileNotFoundError: If the target CSV file does not exist.
    """
    if file_path is not None:
        target_path = Path(file_path)
        resolved_granularity = _infer_granularity(target_path)
    else:
        granularity_key = granularity.lower().strip()
        if granularity_key not in GRANULARITY_FILENAMES:
            supported = ", ".join(sorted(GRANULARITY_FILENAMES))
            raise ValueError(
                f"Unsupported granularity '{granularity}'. Choose from: {supported}."
            )
        target_path = Path(raw_dir) / GRANULARITY_FILENAMES[granularity_key]
        resolved_granularity = granularity_key

    if not target_path.exists() or not target_path.is_file():
        raise FileNotFoundError(
            f"Sales dataset not found at {target_path}. "
            "Verify that the Kaggle CSV files are placed in data/raw/."
        )

    try:
        df = pd.read_csv(target_path)
    except Exception as exc:
        raise ValueError(f"Unable to read CSV file {target_path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {target_path}")

    if parse_dates:
        source_date_col = "datum" if "datum" in df.columns else ("date" if "date" in df.columns else None)
        if source_date_col is None:
            raise ValueError(
                f"Expected a date column ('datum' or 'date') in {target_path}, "
                f"found columns: {list(df.columns)}"
            )
        df["date"] = _parse_datum_series(df[source_date_col], granularity=resolved_granularity)

    return df


def get_dataset_summary(raw_dir: Path | str = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Build a summary table across all CSV files discovered in ``raw_dir``.

    Args:
        raw_dir: Directory containing raw CSV files.

    Returns:
        DataFrame summarizing file names, granularities, shapes, date ranges,
        missing counts, duplicate counts, and detected ATC categories.
    """
    csv_files = discover_csv_files(raw_dir)
    records: list[dict[str, Any]] = []
    for csv_path in csv_files:
        info = inspect_dataset(csv_path)
        records.append(
            {
                "file_name": info["file_name"],
                "granularity": info["granularity"],
                "size_kb": round(info["file_size_bytes"] / 1024, 2),
                "rows": info["row_count"],
                "columns": info["column_count"],
                "atc_categories_found": len(info["category_columns"]),
                "min_date": info["min_date"],
                "max_date": info["max_date"],
                "total_missing": sum(info["missing_values"].values()),
                "duplicate_rows": info["duplicate_rows"],
                "invalid_dates": info["invalid_date_count"],
            }
        )
    return pd.DataFrame(records)
