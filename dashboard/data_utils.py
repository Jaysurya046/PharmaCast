"""Pure data loading, validation, filtering, aggregation, and KPI helpers for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DAILY_PATH = PROJECT_ROOT / "data" / "processed" / "daily_sales_cleaned.csv"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_FORECAST_COMPLETE_PATH = DEFAULT_OUTPUTS_DIR / "forecast_30_days_complete_origin.csv"
DEFAULT_FORECAST_ORIGINAL_PATH = DEFAULT_OUTPUTS_DIR / "forecast_30_days.csv"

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

COMPLETE_DAY_HOUR_SUM = 276


@dataclass(frozen=True)
class DashboardPaths:
    """Configurable filesystem paths for dashboard artifacts."""

    daily_sales: Path = DEFAULT_DAILY_PATH
    data_quality_report: Path = DEFAULT_OUTPUTS_DIR / "data_quality_report.csv"
    model_comparison: Path = DEFAULT_OUTPUTS_DIR / "model_comparison.csv"
    model_metrics: Path = DEFAULT_OUTPUTS_DIR / "model_metrics.csv"
    test_predictions: Path = DEFAULT_OUTPUTS_DIR / "test_predictions.csv"
    feature_importance: Path = DEFAULT_OUTPUTS_DIR / "feature_importance.csv"
    forecast_complete: Path = DEFAULT_FORECAST_COMPLETE_PATH
    forecast_original: Path = DEFAULT_FORECAST_ORIGINAL_PATH
    backtest_summary: Path = DEFAULT_OUTPUTS_DIR / "backtest_summary.csv"
    backtest_metrics_by_horizon: Path = DEFAULT_OUTPUTS_DIR / "backtest_metrics_by_horizon.csv"
    backtest_predictions: Path = DEFAULT_OUTPUTS_DIR / "backtest_predictions.csv"


def load_csv_safe(file_path: Path | str, parse_dates: Sequence[str] = ()) -> pd.DataFrame:
    """Load a CSV file with informative errors if missing, empty, or malformed."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(
            f"Required data file not found: {path}. Run the corresponding pipeline stage first."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Data file is empty: {path}")

    for col in parse_dates:
        if col not in df.columns:
            raise ValueError(f"Expected date column '{col}' in {path}, found {list(df.columns)}.")
        df[col] = pd.to_datetime(df[col], errors="raise")

    return df


def load_daily_sales(path: Path | str = DEFAULT_DAILY_PATH) -> pd.DataFrame:
    """Load cleaned daily pharmaceutical sales sorted chronologically."""
    df = load_csv_safe(path, parse_dates=("date",))
    missing_cats = [c for c in ATC_CATEGORIES if c not in df.columns]
    if missing_cats:
        raise ValueError(f"Cleaned daily dataset missing ATC columns: {missing_cats}")
    return df.sort_values("date").reset_index(drop=True)


def get_last_complete_day(daily_df: pd.DataFrame) -> pd.Timestamp | None:
    """Return the latest date whose completeness indicator ``Hour == 276``, or None if absent."""
    if "Hour" not in daily_df.columns or "date" not in daily_df.columns:
        return None
    complete = daily_df.loc[daily_df["Hour"] == COMPLETE_DAY_HOUR_SUM, "date"]
    if complete.empty:
        return None
    return pd.Timestamp(complete.max())


def filter_daily_by_date(
    daily_df: pd.DataFrame,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Filter daily sales DataFrame inclusively by date range."""
    if daily_df.empty:
        return daily_df.copy()

    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")

    if start_date is not None:
        df = df.loc[df["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        df = df.loc[df["date"] <= pd.Timestamp(end_date)]

    return df.sort_values("date").reset_index(drop=True)


def aggregate_demand(
    daily_df: pd.DataFrame,
    categories: Sequence[str] = ATC_CATEGORIES,
    freq: str = "Daily",
) -> pd.DataFrame:
    """Aggregate daily sales into Daily, Weekly, or Monthly totals without double-summing.

    Args:
        daily_df: Cleaned daily DataFrame with ``date`` and category columns.
        categories: Selected ATC categories to include.
        freq: One of ``'Daily'``, ``'Weekly'``, or ``'Monthly'``.

    Returns:
        DataFrame with ``date``, each selected category, and ``total_selected``.
    """
    valid_cats = [c for c in categories if c in daily_df.columns]
    if not valid_cats:
        raise ValueError("Select at least one valid ATC category for aggregation.")

    working = daily_df[["date"] + valid_cats].copy()
    working["date"] = pd.to_datetime(working["date"], errors="raise")
    working = working.sort_values("date")

    freq_key = freq.strip().lower()
    if freq_key == "daily":
        agg = working.reset_index(drop=True)
    elif freq_key == "weekly":
        agg = working.set_index("date")[valid_cats].resample("W-SUN").sum().reset_index()
    elif freq_key == "monthly":
        agg = working.set_index("date")[valid_cats].resample("MS").sum().reset_index()
    else:
        raise ValueError(f"Unsupported aggregation frequency '{freq}'. Choose Daily, Weekly, or Monthly.")

    agg["total_selected"] = agg[valid_cats].sum(axis=1)
    return agg


def compute_rolling_averages(
    daily_df: pd.DataFrame,
    category: str,
    windows: Sequence[int] = (7, 28),
) -> pd.DataFrame:
    """Compute historical rolling averages on daily observations for a category."""
    if category not in daily_df.columns:
        raise ValueError(f"Category '{category}' not found in daily DataFrame.")

    out = daily_df[["date", category]].copy().sort_values("date").reset_index(drop=True)
    out = out.rename(columns={category: "sales"})
    for w in windows:
        out[f"rolling_{w}"] = out["sales"].rolling(window=w, min_periods=1).mean()
    return out


def compute_overview_kpis(
    daily_df: pd.DataFrame,
    backtest_summary_df: pd.DataFrame | None = None,
    categories: Sequence[str] = ATC_CATEGORIES,
) -> dict[str, Any]:
    """Compute dynamic KPIs and data-derived insights for the Overview page."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    if not valid_cats or daily_df.empty:
        raise ValueError("Daily sales DataFrame or category columns are missing.")

    totals_by_cat = daily_df[valid_cats].sum()
    means_by_cat = daily_df[valid_cats].mean()
    stds_by_cat = daily_df[valid_cats].std()
    cv_by_cat = (stds_by_cat / means_by_cat).replace([np.inf, -np.inf], np.nan)

    total_sales = float(totals_by_cat.sum())
    min_date = pd.Timestamp(daily_df["date"].min())
    max_date = pd.Timestamp(daily_df["date"].max())

    # Weekday vs Weekend combined daily mean
    total_daily = daily_df[valid_cats].sum(axis=1)
    is_weekend = daily_df["date"].dt.dayofweek >= 5
    weekday_mean = float(total_daily.loc[~is_weekend].mean())
    weekend_mean = float(total_daily.loc[is_weekend].mean())

    # Strongest seasonal monthly swing (max calendar-month mean / overall mean ratio per category)
    monthly_cat_means = daily_df.assign(month=daily_df["date"].dt.month).groupby("month")[valid_cats].mean()
    seasonal_ratios = monthly_cat_means.max() / means_by_cat
    strongest_seasonal_cat = str(seasonal_ratios.idxmax())
    strongest_seasonal_month = int(monthly_cat_means[strongest_seasonal_cat].idxmax())
    strongest_seasonal_peak = float(monthly_cat_means.loc[strongest_seasonal_month, strongest_seasonal_cat])

    best_model = "N/A"
    best_macro_mae: float | None = None
    if backtest_summary_df is not None and not backtest_summary_df.empty:
        macro_all = backtest_summary_df.loc[
            (backtest_summary_df["category"] == "MACRO_AVERAGE")
            & (backtest_summary_df["horizon_band"] == "All (1-30)")
        ]
        if not macro_all.empty:
            best_row = macro_all.loc[macro_all["MAE"].idxmin()]
            best_model = str(best_row["model"])
            best_macro_mae = float(best_row["MAE"])

    return {
        "total_sales": total_sales,
        "num_categories": len(valid_cats),
        "min_date": min_date,
        "max_date": max_date,
        "total_observations": int(len(daily_df)),
        "best_model_macro_mae": best_model,
        "best_macro_mae_value": best_macro_mae,
        "highest_category": str(totals_by_cat.idxmax()),
        "highest_category_total": float(totals_by_cat.max()),
        "lowest_category": str(totals_by_cat.idxmin()),
        "lowest_category_total": float(totals_by_cat.min()),
        "most_volatile_category": str(cv_by_cat.idxmax()),
        "most_volatile_cv": float(cv_by_cat.max()),
        "weekday_mean_total": weekday_mean,
        "weekend_mean_total": weekend_mean,
        "strongest_seasonal_category": strongest_seasonal_cat,
        "strongest_seasonal_month": strongest_seasonal_month,
        "strongest_seasonal_peak_mean": strongest_seasonal_peak,
        "strongest_seasonal_ratio": float(seasonal_ratios.max()),
    }


def filter_forecast_data(
    forecast_df: pd.DataFrame,
    category: str,
    model: str,
    horizon: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter forecast DataFrame by category, model, and horizon (7, 14, or 30 days)."""
    if forecast_df.empty:
        raise ValueError("Forecast DataFrame is empty.")
    if horizon < 1:
        raise ValueError(f"Forecast horizon must be >= 1, got {horizon}.")

    subset = forecast_df.loc[
        (forecast_df["category"] == category)
        & (forecast_df["model"] == model)
        & (forecast_df["forecast_horizon"] <= horizon)
    ].copy()

    if subset.empty:
        raise ValueError(
            f"No forecast rows found for category='{category}', model='{model}', horizon<={horizon}."
        )

    subset["date"] = pd.to_datetime(subset["date"], errors="raise")
    subset["forecast_origin"] = pd.to_datetime(subset["forecast_origin"], errors="raise")
    subset = subset.sort_values("forecast_horizon").reset_index(drop=True)

    max_idx = subset["predicted_sales"].idxmax()
    min_idx = subset["predicted_sales"].idxmin()
    summary = {
        "total_predicted_demand": float(subset["predicted_sales"].sum()),
        "average_daily_demand": float(subset["predicted_sales"].mean()),
        "max_demand_value": float(subset.loc[max_idx, "predicted_sales"]),
        "max_demand_date": subset.loc[max_idx, "date"].strftime("%Y-%m-%d"),
        "min_demand_value": float(subset.loc[min_idx, "predicted_sales"]),
        "min_demand_date": subset.loc[min_idx, "date"].strftime("%Y-%m-%d"),
        "forecast_origin": subset["forecast_origin"].iloc[0].strftime("%Y-%m-%d"),
        "forecast_start": subset["date"].min().strftime("%Y-%m-%d"),
        "forecast_end": subset["date"].max().strftime("%Y-%m-%d"),
    }
    return subset, summary
