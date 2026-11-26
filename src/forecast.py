"""Recursive 30-day pharmaceutical demand forecasting engine for PharmaCast."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_loader import ATC_CATEGORIES, PROJECT_ROOT
from src.feature_engineering import build_next_step_features, get_feature_columns
from src.preprocessing import DEFAULT_PROCESSED_PATH
from src.train import DEFAULT_MODELS_DIR, load_trained_model

DEFAULT_FORECAST_CSV = PROJECT_ROOT / "outputs" / "forecast_30_days.csv"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def _validate_history_inputs(
    history_dates: Sequence[pd.Timestamp | str] | pd.Series,
    history_values: Sequence[float] | np.ndarray | pd.Series,
    min_length: int,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Validate and chronologically sort historical dates and sales values."""
    dates = pd.DatetimeIndex(pd.to_datetime(history_dates, errors="raise"))
    values = np.asarray(history_values, dtype=float)

    if len(dates) != len(values):
        raise ValueError(
            f"Length mismatch between history_dates ({len(dates)}) and history_values ({len(values)})."
        )
    if len(dates) < min_length:
        raise ValueError(
            f"At least {min_length} historical observations are required, got {len(dates)}."
        )
    if dates.isna().any():
        raise ValueError("history_dates contains invalid/NaT dates.")
    if dates.duplicated().any():
        raise ValueError("history_dates contains duplicate dates.")

    if not dates.is_monotonic_increasing:
        order = np.argsort(dates.to_numpy())
        dates = dates[order]
        values = values[order]

    if np.isnan(values[-min_length:]).any() or np.isinf(values[-min_length:]).any():
        raise ValueError(f"Latest {min_length} historical sales values must be finite.")

    return dates, values


def forecast_recursive_random_forest(
    history_dates: Sequence[pd.Timestamp | str] | pd.Series,
    history_values: Sequence[float] | np.ndarray | pd.Series,
    model: Any,
    horizon: int = 30,
    category: str | None = None,
    feature_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Generate a leakage-free recursive multi-step forecast using a trained Random Forest.

    At each step ``h = 1..horizon``, lag and rolling features are computed solely from
    observed history up to the origin plus previously generated model predictions.
    Negative predictions are clipped to 0.0 and full decimal precision is retained.
    """
    if horizon < 1:
        raise ValueError(f"Forecast horizon must be >= 1, got {horizon}.")

    dates, values = _validate_history_inputs(history_dates, history_values, min_length=28)
    origin_date = dates[-1]
    history_buffer: list[float] = values.astype(float).tolist()
    ordered_features = list(feature_cols or get_feature_columns())

    # Use single-threaded inference on single-row frames to avoid per-step joblib overhead
    orig_n_jobs = getattr(model, "n_jobs", None)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    rows: list[dict[str, Any]] = []
    try:
        for step in range(1, horizon + 1):
            target_date = origin_date + pd.Timedelta(days=step)
            feat_dict = build_next_step_features(history_buffer, target_date)
            X_step = pd.DataFrame(
                [[feat_dict[col] for col in ordered_features]],
                columns=ordered_features,
            )
            raw_pred = float(model.predict(X_step)[0])
            pred_val = max(0.0, raw_pred)
            history_buffer.append(pred_val)

            row: dict[str, Any] = {
                "date": target_date,
                "model": "Random Forest",
                "predicted_sales": pred_val,
                "forecast_horizon": step,
                "forecast_origin": origin_date,
            }
            if category is not None:
                row["category"] = category
            rows.append(row)
    finally:
        if hasattr(model, "n_jobs") and orig_n_jobs is not None:
            model.n_jobs = orig_n_jobs

    df_out = pd.DataFrame(rows)
    cols = ["date", "category", "model", "predicted_sales", "forecast_horizon", "forecast_origin"]
    return df_out[[c for c in cols if c in df_out.columns]]


def forecast_recursive_seasonal_naive(
    history_dates: Sequence[pd.Timestamp | str] | pd.Series,
    history_values: Sequence[float] | np.ndarray | pd.Series,
    horizon: int = 30,
    season_length: int = 7,
    category: str | None = None,
) -> pd.DataFrame:
    """Generate a recursive Seasonal Naive forecast using ``value(t - 7)``.

    For horizons 1..7, predictions reference historical observations; for horizons > 7,
    predictions recursively reference earlier forecasted values.
    """
    if horizon < 1:
        raise ValueError(f"Forecast horizon must be >= 1, got {horizon}.")
    if season_length < 1:
        raise ValueError(f"season_length must be >= 1, got {season_length}.")

    dates, values = _validate_history_inputs(history_dates, history_values, min_length=season_length)
    origin_date = dates[-1]
    history_buffer: list[float] = values.astype(float).tolist()

    rows: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        target_date = origin_date + pd.Timedelta(days=step)
        pred_val = max(0.0, float(history_buffer[-season_length]))
        history_buffer.append(pred_val)

        row: dict[str, Any] = {
            "date": target_date,
            "model": "Seasonal Naive",
            "predicted_sales": pred_val,
            "forecast_horizon": step,
            "forecast_origin": origin_date,
        }
        if category is not None:
            row["category"] = category
        rows.append(row)

    df_out = pd.DataFrame(rows)
    cols = ["date", "category", "model", "predicted_sales", "forecast_horizon", "forecast_origin"]
    return df_out[[c for c in cols if c in df_out.columns]]


def generate_forecast_plots(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    plots_dir: Path | str = DEFAULT_PLOTS_DIR,
    categories: Sequence[str] = ATC_CATEGORIES,
    history_tail_days: int = 180,
) -> None:
    """Save standalone Plotly HTML visualizations for the 30-day recursive forecasts."""
    out_plots = Path(plots_dir)
    out_plots.mkdir(parents=True, exist_ok=True)

    hist = historical_df.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values("date")
    origin_date = pd.to_datetime(forecast_df["forecast_origin"].iloc[0])

    # 1. Historical vs 30-day Random Forest Forecast across all 8 categories
    hist_recent = hist.tail(history_tail_days) if history_tail_days > 0 else hist
    fig_all = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=[f"Category {cat}" for cat in categories],
        shared_xaxes=False,
        vertical_spacing=0.07,
    )
    for idx, cat in enumerate(categories):
        row = idx // 2 + 1
        col = idx % 2 + 1
        cat_rf = forecast_df.loc[
            (forecast_df["category"] == cat) & (forecast_df["model"] == "Random Forest")
        ].sort_values("date")
        show_legend = idx == 0

        fig_all.add_trace(
            go.Scatter(
                x=hist_recent["date"],
                y=hist_recent[cat],
                mode="lines",
                name="Historical Actual",
                line=dict(color="#1f2937", width=1.5),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        # Connect last actual point to first forecast point visually without altering data
        bridge_x = pd.concat([hist_recent["date"].tail(1), cat_rf["date"]])
        bridge_y = pd.concat([hist_recent[cat].tail(1), cat_rf["predicted_sales"]])
        fig_all.add_trace(
            go.Scatter(
                x=bridge_x,
                y=bridge_y,
                mode="lines+markers",
                name="Random Forest 30-Day Forecast",
                line=dict(color="#2563eb", width=2.0, dash="dash"),
                marker=dict(size=4),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig_all.add_vline(
            x=origin_date.to_pydatetime(),
            line_dash="dot",
            line_color="#dc2626",
            line_width=1.2,
            row=row,
            col=col,
        )

    fig_all.update_layout(
        title=(
            f"PharmaCast: Last {history_tail_days} Days Actual Sales vs "
            f"30-Day Recursive Random Forest Forecast (Origin: {origin_date.strftime('%Y-%m-%d')})"
        ),
        template="plotly_white",
        height=1150,
    )
    fig_all.write_html(out_plots / "recursive_forecast_all_categories.html")

    # 2. Random Forest vs Seasonal Naive 30-day forecast comparison
    hist_context = hist.tail(30)
    fig_comp = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=[f"Category {cat}" for cat in categories],
        shared_xaxes=False,
        vertical_spacing=0.07,
    )
    for idx, cat in enumerate(categories):
        row = idx // 2 + 1
        col = idx % 2 + 1
        cat_rf = forecast_df.loc[
            (forecast_df["category"] == cat) & (forecast_df["model"] == "Random Forest")
        ].sort_values("date")
        cat_sn = forecast_df.loc[
            (forecast_df["category"] == cat) & (forecast_df["model"] == "Seasonal Naive")
        ].sort_values("date")
        show_legend = idx == 0

        fig_comp.add_trace(
            go.Scatter(
                x=hist_context["date"],
                y=hist_context[cat],
                mode="lines",
                name="Recent Historical (30d)",
                line=dict(color="#6b7280", width=1.4),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig_comp.add_trace(
            go.Scatter(
                x=cat_rf["date"],
                y=cat_rf["predicted_sales"],
                mode="lines+markers",
                name="Random Forest (Recursive)",
                line=dict(color="#2563eb", width=2.0),
                marker=dict(size=4),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig_comp.add_trace(
            go.Scatter(
                x=cat_sn["date"],
                y=cat_sn["predicted_sales"],
                mode="lines+markers",
                name="Seasonal Naive (Recursive)",
                line=dict(color="#d97706", width=1.8, dash="dot"),
                marker=dict(size=4),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig_comp.add_vline(
            x=origin_date.to_pydatetime(),
            line_dash="dot",
            line_color="#dc2626",
            line_width=1.2,
            row=row,
            col=col,
        )

    fig_comp.update_layout(
        title=(
            f"30-Day Recursive Forecast Comparison: Random Forest vs Seasonal Naive "
            f"(Origin: {origin_date.strftime('%Y-%m-%d')})"
        ),
        template="plotly_white",
        height=1150,
    )
    fig_comp.write_html(out_plots / "recursive_forecast_model_comparison.html")


def generate_30_day_forecasts(
    cleaned_data_path: Path | str = DEFAULT_PROCESSED_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    output_csv_path: Path | str = DEFAULT_FORECAST_CSV,
    plots_dir: Path | str | None = DEFAULT_PLOTS_DIR,
    horizon: int = 30,
    categories: Sequence[str] = ATC_CATEGORIES,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate and export 30-day recursive forecasts for all ATC categories and both models.

    Args:
        cleaned_data_path: Path to cleaned daily sales CSV.
        models_dir: Directory containing saved Random Forest models.
        output_csv_path: Output CSV path for the generated forecasts.
        plots_dir: Optional directory for Plotly HTML forecast charts.
        horizon: Number of future days to forecast.
        categories: ATC categories to forecast.
        end_date: Optional inclusive cutoff date for historical input (e.g. to
            exclude a partial final day and forecast from the last complete day).
    """
    data_path = Path(cleaned_data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned daily sales file not found: {data_path}. Run Phase 2 preprocessing first."
        )

    daily_df = pd.read_csv(data_path)
    if "date" not in daily_df.columns:
        raise ValueError(f"Expected 'date' column in {data_path}.")
    daily_df["date"] = pd.to_datetime(daily_df["date"], errors="raise")
    daily_df = daily_df.sort_values("date").reset_index(drop=True)

    if end_date is not None:
        cutoff = pd.Timestamp(end_date)
        daily_df = daily_df.loc[daily_df["date"] <= cutoff].reset_index(drop=True)
        if daily_df.empty:
            raise ValueError(f"No historical rows remain on or before end_date={cutoff.date()}.")

    forecast_frames: list[pd.DataFrame] = []
    for cat in categories:
        if cat not in daily_df.columns:
            raise ValueError(f"Category column '{cat}' missing from {data_path}.")

        model = load_trained_model(cat, models_dir=models_dir)
        rf_fc = forecast_recursive_random_forest(
            daily_df["date"],
            daily_df[cat],
            model=model,
            horizon=horizon,
            category=cat,
        )
        sn_fc = forecast_recursive_seasonal_naive(
            daily_df["date"],
            daily_df[cat],
            horizon=horizon,
            category=cat,
        )
        forecast_frames.extend([rf_fc, sn_fc])

    combined = pd.concat(forecast_frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d")
    combined["forecast_origin"] = pd.to_datetime(combined["forecast_origin"]).dt.strftime("%Y-%m-%d")
    combined = combined[
        ["date", "category", "model", "predicted_sales", "forecast_horizon", "forecast_origin"]
    ].sort_values(["category", "model", "forecast_horizon"]).reset_index(drop=True)

    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    if plots_dir is not None:
        generate_forecast_plots(daily_df, combined, plots_dir=plots_dir, categories=categories)

    return combined


if __name__ == "__main__":
    fc_df = generate_30_day_forecasts()
    print(f"Saved 30-day recursive forecasts: {DEFAULT_FORECAST_CSV} ({fc_df.shape})")
    print(
        f"Forecast range: {fc_df['date'].min()} to {fc_df['date'].max()} | "
        f"Origin: {fc_df['forecast_origin'].iloc[0]}"
    )
