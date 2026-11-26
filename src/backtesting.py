"""Rolling-origin 30-day recursive backtesting for PharmaCast."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_loader import ATC_CATEGORIES, PROJECT_ROOT
from src.evaluate import compute_regression_metrics
from src.forecast import (
    DEFAULT_PLOTS_DIR,
    forecast_recursive_random_forest,
    forecast_recursive_seasonal_naive,
)
from src.preprocessing import DEFAULT_PROCESSED_PATH
from src.train import DEFAULT_MODELS_DIR, load_trained_model

DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_TEST_START = "2018-12-01"

HORIZON_BANDS: tuple[tuple[str, int, int], ...] = (
    ("All (1-30)", 1, 30),
    ("1-7", 1, 7),
    ("8-14", 8, 14),
    ("15-21", 15, 21),
    ("22-30", 22, 30),
)


def select_rolling_origins(
    dates: Sequence[pd.Timestamp | str] | pd.Series,
    test_start_date: pd.Timestamp | str = DEFAULT_TEST_START,
    horizon: int = 30,
    step_days: int = 7,
) -> list[pd.Timestamp]:
    """Select chronological rolling forecast origins spaced by ``step_days``.

    Only retains origins inside ``[test_start_date, max_date - horizon]`` for which
    all ``horizon`` subsequent daily actual observations exist in ``dates``.
    """
    date_index = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise")).sort_values().unique()
    if date_index.empty:
        raise ValueError("Cannot select rolling origins from empty dates.")

    date_set = set(date_index)
    start_ts = pd.Timestamp(test_start_date)
    max_ts = date_index.max()

    candidates = date_index[date_index >= start_ts]
    if candidates.empty:
        raise ValueError(f"No dates found on or after test_start_date={start_ts.date()}.")

    origins: list[pd.Timestamp] = []
    current = candidates[0]
    while current + pd.Timedelta(days=horizon) <= max_ts:
        target_window = [current + pd.Timedelta(days=h) for h in range(1, horizon + 1)]
        if current in date_set and all(d in date_set for d in target_window):
            origins.append(current)
        current = current + pd.Timedelta(days=step_days)

    if not origins:
        raise ValueError(
            f"No valid rolling origins with complete {horizon}-day future windows found "
            f"from {start_ts.date()} to {max_ts.date()}."
        )
    return origins


def summarize_backtest_metrics(
    backtest_predictions: pd.DataFrame,
    horizon_bands: Sequence[tuple[str, int, int]] = HORIZON_BANDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute horizon-wise metrics and banded category + macro-average summaries.

    Returns:
        Tuple ``(metrics_by_horizon_df, summary_df)``.
    """
    required_cols = {"origin_date", "date", "category", "model", "horizon", "actual", "predicted"}
    missing = required_cols - set(backtest_predictions.columns)
    if missing:
        raise ValueError(f"backtest_predictions missing columns: {sorted(missing)}")

    # 1. Per-category, per-model, per-horizon (1..30)
    horizon_rows: list[dict[str, Any]] = []
    for (cat, model_name, h), grp in backtest_predictions.groupby(
        ["category", "model", "horizon"], sort=True
    ):
        m = compute_regression_metrics(grp["actual"], grp["predicted"])
        horizon_rows.append(
            {
                "category": cat,
                "model": model_name,
                "horizon": int(h),
                "MAE": m["mae"],
                "RMSE": m["rmse"],
                "sMAPE": m["smape"],
            }
        )
    metrics_by_horizon = pd.DataFrame(horizon_rows).sort_values(
        ["category", "model", "horizon"]
    ).reset_index(drop=True)

    # 2. Category-level and Macro-Average summary by horizon band
    band_rows: list[dict[str, Any]] = []
    for band_name, h_min, h_max in horizon_bands:
        band_df = backtest_predictions.loc[
            (backtest_predictions["horizon"] >= h_min) & (backtest_predictions["horizon"] <= h_max)
        ]
        if band_df.empty:
            continue

        cat_band_rows: list[dict[str, Any]] = []
        for (cat, model_name), grp in band_df.groupby(["category", "model"], sort=True):
            m = compute_regression_metrics(grp["actual"], grp["predicted"])
            row = {
                "category": cat,
                "model": model_name,
                "horizon_band": band_name,
                "MAE": m["mae"],
                "RMSE": m["rmse"],
                "sMAPE": m["smape"],
                "n_predictions": m["n_samples"],
            }
            cat_band_rows.append(row)
            band_rows.append(row)

        cat_band_df = pd.DataFrame(cat_band_rows)
        for model_name, m_grp in cat_band_df.groupby("model", sort=True):
            band_rows.append(
                {
                    "category": "MACRO_AVERAGE",
                    "model": model_name,
                    "horizon_band": band_name,
                    "MAE": round(float(m_grp["MAE"].mean()), 4),
                    "RMSE": round(float(m_grp["RMSE"].mean()), 4),
                    "sMAPE": round(float(m_grp["sMAPE"].mean()), 4),
                    "n_predictions": int(m_grp["n_predictions"].sum()),
                }
            )

    summary_df = pd.DataFrame(band_rows)
    return metrics_by_horizon, summary_df


def generate_backtest_plots(
    metrics_by_horizon: pd.DataFrame,
    summary_df: pd.DataFrame,
    plots_dir: Path | str = DEFAULT_PLOTS_DIR,
) -> None:
    """Generate standalone Plotly HTML charts for rolling-origin backtest evaluation."""
    out_plots = Path(plots_dir)
    out_plots.mkdir(parents=True, exist_ok=True)

    # 1. Horizon performance (Macro-average MAE & RMSE vs horizon 1..30)
    macro_h = (
        metrics_by_horizon.groupby(["model", "horizon"], as_index=False)[["MAE", "RMSE", "sMAPE"]]
        .mean()
        .sort_values(["model", "horizon"])
    )
    fig_h = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Macro-Average MAE by Horizon (Days 1–30)", "Macro-Average RMSE by Horizon (Days 1–30)"],
    )
    colors = {"Random Forest": "#2563eb", "Seasonal Naive": "#d97706"}
    for model_name in ["Random Forest", "Seasonal Naive"]:
        sub = macro_h.loc[macro_h["model"] == model_name]
        fig_h.add_trace(
            go.Scatter(
                x=sub["horizon"],
                y=sub["MAE"],
                mode="lines+markers",
                name=model_name,
                line=dict(color=colors[model_name], width=2.2),
                marker=dict(size=5),
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        fig_h.add_trace(
            go.Scatter(
                x=sub["horizon"],
                y=sub["RMSE"],
                mode="lines+markers",
                name=model_name,
                line=dict(color=colors[model_name], width=2.2),
                marker=dict(size=5),
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig_h.update_xaxes(title_text="Forecast Horizon (Days)", dtick=5, row=1, col=1)
    fig_h.update_xaxes(title_text="Forecast Horizon (Days)", dtick=5, row=1, col=2)
    fig_h.update_yaxes(title_text="MAE", row=1, col=1)
    fig_h.update_yaxes(title_text="RMSE", row=1, col=2)
    fig_h.update_layout(
        title="Rolling-Origin 30-Day Backtest: Error Progression Across Forecast Horizons",
        template="plotly_white",
        height=460,
    )
    fig_h.write_html(out_plots / "backtest_horizon_performance.html")

    # 2. Category comparison on full 30-day backtest
    cat_30 = summary_df.loc[
        (summary_df["horizon_band"] == "All (1-30)") & (summary_df["category"] != "MACRO_AVERAGE")
    ].copy()
    fig_cat = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=["30-Day Backtest MAE", "30-Day Backtest RMSE", "30-Day Backtest sMAPE (%)"],
    )
    for col_idx, metric in enumerate(["MAE", "RMSE", "sMAPE"], start=1):
        for model_name in ["Random Forest", "Seasonal Naive"]:
            sub = cat_30.loc[cat_30["model"] == model_name]
            fig_cat.add_trace(
                go.Bar(
                    x=sub["category"],
                    y=sub[metric],
                    name=model_name,
                    marker_color=colors[model_name],
                    showlegend=(col_idx == 1),
                ),
                row=1,
                col=col_idx,
            )
    fig_cat.update_layout(
        barmode="group",
        title="Rolling-Origin 30-Day Backtest: Category-Wise Model Comparison",
        template="plotly_white",
        height=480,
    )
    fig_cat.write_html(out_plots / "backtest_category_comparison.html")


def run_rolling_backtest(
    cleaned_data_path: Path | str = DEFAULT_PROCESSED_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    plots_dir: Path | str | None = DEFAULT_PLOTS_DIR,
    test_start_date: str = DEFAULT_TEST_START,
    horizon: int = 30,
    step_days: int = 7,
    categories: Sequence[str] = ATC_CATEGORIES,
) -> dict[str, Any]:
    """Execute rolling-origin recursive backtesting over the test period without retraining."""
    data_path = Path(cleaned_data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned daily sales file not found: {data_path}. Run Phase 2 preprocessing first."
        )

    daily_df = pd.read_csv(data_path)
    daily_df["date"] = pd.to_datetime(daily_df["date"], errors="raise")
    daily_df = daily_df.sort_values("date").reset_index(drop=True)

    origins = select_rolling_origins(
        daily_df["date"],
        test_start_date=test_start_date,
        horizon=horizon,
        step_days=step_days,
    )

    models = {cat: load_trained_model(cat, models_dir=models_dir) for cat in categories}
    actual_lookup = daily_df.set_index("date")

    prediction_frames: list[pd.DataFrame] = []
    for origin in origins:
        # Strictly truncate history to dates <= origin so future actuals are never visible
        hist_slice = daily_df.loc[daily_df["date"] <= origin]
        target_dates = [origin + pd.Timedelta(days=h) for h in range(1, horizon + 1)]

        for cat in categories:
            actual_vals = actual_lookup.loc[target_dates, cat].to_numpy(dtype=float)

            rf_fc = forecast_recursive_random_forest(
                hist_slice["date"],
                hist_slice[cat],
                model=models[cat],
                horizon=horizon,
                category=cat,
            )
            sn_fc = forecast_recursive_seasonal_naive(
                hist_slice["date"],
                hist_slice[cat],
                horizon=horizon,
                category=cat,
            )

            for fc in (rf_fc, sn_fc):
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "origin_date": origin.strftime("%Y-%m-%d"),
                            "date": pd.to_datetime(fc["date"]).dt.strftime("%Y-%m-%d"),
                            "category": cat,
                            "model": fc["model"],
                            "horizon": fc["forecast_horizon"].astype(int),
                            "actual": actual_vals,
                            "predicted": fc["predicted_sales"].to_numpy(dtype=float),
                        }
                    )
                )

    backtest_preds = pd.concat(prediction_frames, ignore_index=True).sort_values(
        ["origin_date", "category", "model", "horizon"]
    ).reset_index(drop=True)

    metrics_by_horizon, summary_df = summarize_backtest_metrics(backtest_preds)

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backtest_preds.to_csv(out_dir / "backtest_predictions.csv", index=False)
    metrics_by_horizon.to_csv(out_dir / "backtest_metrics_by_horizon.csv", index=False)
    summary_df.to_csv(out_dir / "backtest_summary.csv", index=False)

    if plots_dir is not None:
        generate_backtest_plots(metrics_by_horizon, summary_df, plots_dir=plots_dir)

    return {
        "origins": [o.strftime("%Y-%m-%d") for o in origins],
        "backtest_predictions": backtest_preds,
        "backtest_metrics_by_horizon": metrics_by_horizon,
        "backtest_summary": summary_df,
    }


if __name__ == "__main__":
    bt_out = run_rolling_backtest()
    origins = bt_out["origins"]
    print(f"Completed rolling-origin backtest across {len(origins)} origins: {origins[0]} to {origins[-1]}")
    macro_summary = bt_out["backtest_summary"].loc[
        bt_out["backtest_summary"]["category"] == "MACRO_AVERAGE"
    ]
    print("\n=== Backtest Macro-Average Summary ===")
    print(macro_summary.to_string(index=False))
