"""Time-series feature engineering, chronological splitting, and leakage validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data_loader import ATC_CATEGORIES, PROJECT_ROOT
from src.preprocessing import DEFAULT_PROCESSED_PATH

DEFAULT_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_dataset.csv"

LAG_STEPS: tuple[int, ...] = (1, 7, 14, 28)
ROLLING_WINDOWS: tuple[int, ...] = (7, 28)

FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
)


def get_feature_columns() -> list[str]:
    """Return the ordered list of engineered model feature column names."""
    return list(FEATURE_COLUMNS)


def build_next_step_features(
    history_values: Sequence[float] | np.ndarray,
    forecast_date: pd.Timestamp | str,
) -> dict[str, float | int]:
    """Construct the exact Phase 3 feature vector for a single future date.

    Uses strictly preceding observations from ``history_values`` (ending at ``t - 1``)
    so that lag and rolling features match ``create_category_features`` without target leakage.

    Args:
        history_values: Chronologically ordered sales values up to ``t - 1``.
            Must contain at least 28 finite observations.
        forecast_date: Target date ``t`` for which features are constructed.

    Returns:
        Dictionary keyed by ``FEATURE_COLUMNS`` in exact training order.
    """
    hist = np.asarray(history_values, dtype=float)
    if hist.ndim != 1 or len(hist) < 28:
        raise ValueError(
            f"At least 28 historical observations are required to construct lag/rolling features, "
            f"got {len(hist) if hist.ndim == 1 else hist.shape}."
        )
    if np.isnan(hist[-28:]).any() or np.isinf(hist[-28:]).any():
        raise ValueError("Latest 28 historical observations must be finite (no NaN or Inf).")

    ts = pd.Timestamp(forecast_date)
    if pd.isna(ts):
        raise ValueError(f"Invalid forecast_date: {forecast_date!r}")

    return {
        "lag_1": float(hist[-1]),
        "lag_7": float(hist[-7]),
        "lag_14": float(hist[-14]),
        "lag_28": float(hist[-28]),
        "rolling_mean_7": float(np.mean(hist[-7:])),
        "rolling_mean_28": float(np.mean(hist[-28:])),
        "day_of_week": int(ts.dayofweek),
        "day_of_month": int(ts.day),
        "month": int(ts.month),
        "is_weekend": int(ts.dayofweek >= 5),
    }


def create_category_features(
    df: pd.DataFrame,
    category: str,
    date_col: str = "date",
    target_col: str | None = None,
    dropna: bool = True,
) -> pd.DataFrame:
    """Create lag, rolling-window, and calendar features for one ATC category.

    All lag and rolling calculations use strictly past observations (`shift(1)` or
    higher) after sorting chronologically by ``date_col`` to prevent target leakage.

    Args:
        df: Input DataFrame (either wide format with ``category`` as a column, or
            single-category long format with ``target_col``).
        category: ATC category identifier.
        date_col: Name of the date column.
        target_col: Explicit sales column name if ``df`` is already single-category
            long format. Defaults to ``category`` when present in ``df``.
        dropna: Whether to remove initial rows with insufficient lag/rolling history.

    Returns:
        DataFrame with columns:
        ``[date, category, sales, lag_1, lag_7, lag_14, lag_28,
        rolling_mean_7, rolling_mean_28, day_of_week, day_of_month, month, is_weekend]``.
    """
    if df.empty:
        raise ValueError(f"Input DataFrame is empty for category '{category}'.")

    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in DataFrame.")

    resolved_target = target_col or (category if category in df.columns else "sales")
    if resolved_target not in df.columns:
        raise ValueError(
            f"Target sales column '{resolved_target}' for category '{category}' not found."
        )

    working = df[[date_col, resolved_target]].copy()
    working[date_col] = pd.to_datetime(working[date_col], errors="raise")
    working = working.sort_values(date_col, ascending=True).reset_index(drop=True)

    if working[date_col].duplicated().any():
        raise ValueError(
            f"Duplicate dates found for category '{category}'. "
            "Deduplicate data before feature engineering."
        )

    sales = working[resolved_target].astype(float)
    shifted_once = sales.shift(1)

    result = pd.DataFrame(
        {
            "date": working[date_col],
            "category": category,
            "sales": sales,
            "lag_1": sales.shift(1),
            "lag_7": sales.shift(7),
            "lag_14": sales.shift(14),
            "lag_28": sales.shift(28),
            "rolling_mean_7": shifted_once.rolling(window=7, min_periods=7).mean(),
            "rolling_mean_28": shifted_once.rolling(window=28, min_periods=28).mean(),
            "day_of_week": working[date_col].dt.dayofweek.astype(int),
            "day_of_month": working[date_col].dt.day.astype(int),
            "month": working[date_col].dt.month.astype(int),
            "is_weekend": (working[date_col].dt.dayofweek >= 5).astype(int),
        }
    )

    if dropna:
        required_cols = ["sales"] + get_feature_columns()
        result = result.dropna(subset=required_cols).reset_index(drop=True)

    return result


def create_all_category_features(
    df: pd.DataFrame,
    categories: Sequence[str] = ATC_CATEGORIES,
    date_col: str = "date",
    dropna: bool = True,
) -> pd.DataFrame:
    """Create isolated time-series features for all ATC categories in long format.

    Supports both wide-format DataFrames (one column per ATC category) and
    long-format DataFrames (columns ``[date_col, 'category', 'sales']``).

    Args:
        df: Cleaned daily pharmaceutical sales DataFrame.
        categories: ATC categories to engineer features for.
        date_col: Name of the date column.
        dropna: Whether to drop rows lacking full 28-day lag/rolling history.

    Returns:
        Long-format DataFrame sorted by ``['category', 'date']``.
    """
    is_long_format = "category" in df.columns and "sales" in df.columns
    category_frames: list[pd.DataFrame] = []

    for cat in categories:
        if is_long_format:
            cat_slice = df.loc[df["category"] == cat].copy()
            if cat_slice.empty:
                raise ValueError(f"No rows found for category '{cat}' in long-format input.")
            cat_features = create_category_features(
                cat_slice,
                category=cat,
                date_col=date_col,
                target_col="sales",
                dropna=dropna,
            )
        else:
            cat_features = create_category_features(
                df,
                category=cat,
                date_col=date_col,
                target_col=cat,
                dropna=dropna,
            )
        category_frames.append(cat_features)

    combined = pd.concat(category_frames, ignore_index=True)
    return combined.sort_values(["category", "date"], ascending=True).reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    date_col: str = "date",
    category_col: str = "category",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-series DataFrame chronologically into train, validation, and test sets.

    When ``category_col`` is present, the chronological split is applied
    independently for every category so each category retains exact 70/15/15
    temporal ordering without random shuffling.

    Args:
        df: Feature DataFrame.
        train_ratio: Fraction of earliest observations for training.
        val_ratio: Fraction of middle observations for validation.
        test_ratio: Fraction of latest observations for testing.
        date_col: Name of the datetime column.
        category_col: Name of the category column (optional).

    Returns:
        Tuple ``(train_df, val_df, test_df)``.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col], errors="raise")

    def _split_group(group: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        ordered = group.sort_values(date_col, ascending=True).reset_index(drop=True)
        n = len(ordered)
        if n < 3:
            raise ValueError(f"Need at least 3 rows to split into train/val/test, got {n}.")

        train_end = max(1, int(np.floor(n * train_ratio)))
        val_end = max(train_end + 1, int(np.floor(n * (train_ratio + val_ratio))))
        if val_end >= n:
            val_end = n - 1
            train_end = min(train_end, val_end - 1)

        tr = ordered.iloc[:train_end].copy()
        va = ordered.iloc[train_end:val_end].copy()
        te = ordered.iloc[val_end:].copy()

        if tr[date_col].max() >= va[date_col].min() or va[date_col].max() >= te[date_col].min():
            raise ValueError("Chronological split overlap detected between train/val/test.")
        return tr, va, te

    if category_col in working.columns:
        trains, vals, tests = [], [], []
        for _, grp in working.groupby(category_col, sort=True):
            tr, va, te = _split_group(grp)
            trains.append(tr)
            vals.append(va)
            tests.append(te)
        train_df = pd.concat(trains, ignore_index=True)
        val_df = pd.concat(vals, ignore_index=True)
        test_df = pd.concat(tests, ignore_index=True)
        return (
            train_df.sort_values([category_col, date_col]).reset_index(drop=True),
            val_df.sort_values([category_col, date_col]).reset_index(drop=True),
            test_df.sort_values([category_col, date_col]).reset_index(drop=True),
        )

    return _split_group(working)


def validate_feature_data(
    feature_df: pd.DataFrame,
    source_daily_df: pd.DataFrame | None = None,
    categories: Sequence[str] = ATC_CATEGORIES,
    check_no_nulls: bool = True,
) -> dict[str, Any]:
    """Validate feature schema, chronological ordering, category isolation, and leakage safety.

    Args:
        feature_df: Engineered long-format feature DataFrame.
        source_daily_df: Optional cleaned wide-format daily DataFrame used to verify
            exact lag and rolling calculations against original observations.
        categories: Expected categories.
        check_no_nulls: Whether to enforce zero NaNs in modeling columns.

    Returns:
        Dictionary summarizing passed validation checks.

    Raises:
        ValueError: If any schema, ordering, leakage, or null-value violation is found.
    """
    required_cols = ["date", "category", "sales"] + get_feature_columns()
    missing_cols = [c for c in required_cols if c not in feature_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    working = feature_df.copy()
    working["date"] = pd.to_datetime(working["date"], errors="raise")

    if check_no_nulls:
        null_counts = working[required_cols].isna().sum()
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        if cols_with_nulls:
            raise ValueError(f"Unexpected NaN values in feature dataset: {cols_with_nulls}")

    numeric_cols = ["sales"] + get_feature_columns()
    for col in numeric_cols:
        vals = working[col].dropna().to_numpy(dtype=float)
        if np.isinf(vals).any():
            raise ValueError(f"Infinite values detected in column '{col}'.")

    present_cats = sorted(working["category"].unique().tolist())
    for cat in present_cats:
        cat_df = working.loc[working["category"] == cat].copy()
        if not cat_df["date"].is_monotonic_increasing:
            raise ValueError(f"Dates are not chronologically sorted for category '{cat}'.")
        if cat_df["date"].duplicated().any():
            raise ValueError(f"Duplicate dates detected for category '{cat}'.")

        # Verify calendar features match date
        if not (cat_df["day_of_week"] == cat_df["date"].dt.dayofweek).all():
            raise ValueError(f"day_of_week mismatch in category '{cat}'.")
        if not (cat_df["is_weekend"] == (cat_df["date"].dt.dayofweek >= 5).astype(int)).all():
            raise ValueError(f"is_weekend mismatch in category '{cat}'.")

        # Verify rolling/lag values against source data if supplied
        if source_daily_df is not None and cat in source_daily_df.columns:
            src = source_daily_df[["date", cat]].copy()
            src["date"] = pd.to_datetime(src["date"])
            src = src.sort_values("date").reset_index(drop=True)
            s = src[cat].astype(float)
            expected = pd.DataFrame(
                {
                    "date": src["date"],
                    "exp_lag_1": s.shift(1),
                    "exp_lag_7": s.shift(7),
                    "exp_rolling_mean_7": s.shift(1).rolling(7, min_periods=7).mean(),
                    "exp_rolling_mean_28": s.shift(1).rolling(28, min_periods=28).mean(),
                }
            )
            merged = cat_df.merge(expected, on="date", how="inner")
            if len(merged) != len(cat_df):
                raise ValueError(f"Date alignment mismatch between feature_df and source for '{cat}'.")

            for feat_col, exp_col in [
                ("lag_1", "exp_lag_1"),
                ("lag_7", "exp_lag_7"),
                ("rolling_mean_7", "exp_rolling_mean_7"),
                ("rolling_mean_28", "exp_rolling_mean_28"),
            ]:
                valid_mask = merged[feat_col].notna() & merged[exp_col].notna()
                if not np.allclose(
                    merged.loc[valid_mask, feat_col],
                    merged.loc[valid_mask, exp_col],
                    atol=1e-9,
                ):
                    raise ValueError(
                        f"Leakage or calculation mismatch detected in '{feat_col}' for '{cat}'."
                    )

    return {
        "valid": True,
        "row_count": int(len(working)),
        "categories": present_cats,
        "feature_columns": get_feature_columns(),
    }


def run_feature_pipeline(
    cleaned_input_path: Path | str = DEFAULT_PROCESSED_PATH,
    features_output_path: Path | str = DEFAULT_FEATURES_PATH,
) -> pd.DataFrame:
    """Load cleaned daily sales data, engineer features, validate, and export CSV."""
    input_path = Path(cleaned_input_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned daily sales file not found: {input_path}. Run Phase 2 preprocessing first."
        )

    cleaned_df = pd.read_csv(input_path)
    cleaned_df["date"] = pd.to_datetime(cleaned_df["date"], errors="raise")

    features_df = create_all_category_features(cleaned_df, categories=ATC_CATEGORIES, dropna=True)
    validate_feature_data(features_df, source_daily_df=cleaned_df, categories=ATC_CATEGORIES)

    out_path = Path(features_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(out_path, index=False)
    return features_df


if __name__ == "__main__":
    df_features = run_feature_pipeline()
    print(f"Saved engineered features dataset: {DEFAULT_FEATURES_PATH} ({df_features.shape})")
