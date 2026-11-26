"""Unit and smoke tests for PharmaCast Streamlit dashboard utilities and pages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard.data_utils import (
    ATC_CATEGORIES,
    aggregate_demand,
    compute_overview_kpis,
    compute_rolling_averages,
    filter_daily_by_date,
    filter_forecast_data,
    get_last_complete_day,
    load_csv_safe,
    load_daily_sales,
)


def _make_synthetic_daily(days: int = 45) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    df = pd.DataFrame({"date": dates, "Hour": [276] * (days - 1) + [190]})
    for idx, cat in enumerate(ATC_CATEGORIES):
        df[cat] = np.arange(1, days + 1, dtype=float) + idx
    return df


def test_load_csv_safe_and_missing_file_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Required data file not found"):
        load_csv_safe(tmp_path / "missing.csv")

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Data file is empty"):
        load_csv_safe(empty_file)

    missing_cat_file = tmp_path / "bad_daily.csv"
    pd.DataFrame({"date": ["2022-01-01"], "M01AB": [1.0]}).to_csv(missing_cat_file, index=False)
    with pytest.raises(ValueError, match="missing ATC columns"):
        load_daily_sales(missing_cat_file)


def test_get_last_complete_day() -> None:
    df = _make_synthetic_daily(10)
    last_complete = get_last_complete_day(df)
    assert last_complete == pd.Timestamp("2022-01-09")


def test_date_filtering_and_aggregation_no_double_counting() -> None:
    df = _make_synthetic_daily(40)
    filtered = filter_daily_by_date(df, "2022-01-05", "2022-01-20")
    assert len(filtered) == 16
    assert filtered["date"].min() == pd.Timestamp("2022-01-05")
    assert filtered["date"].max() == pd.Timestamp("2022-01-20")

    daily_agg = aggregate_demand(filtered, categories=["M01AB", "N02BE"], freq="Daily")
    weekly_agg = aggregate_demand(filtered, categories=["M01AB", "N02BE"], freq="Weekly")
    monthly_agg = aggregate_demand(filtered, categories=["M01AB", "N02BE"], freq="Monthly")

    expected_total = float(filtered[["M01AB", "N02BE"]].to_numpy().sum())
    assert daily_agg["total_selected"].sum() == pytest.approx(expected_total)
    assert weekly_agg["total_selected"].sum() == pytest.approx(expected_total)
    assert monthly_agg["total_selected"].sum() == pytest.approx(expected_total)


def test_rolling_averages_and_overview_kpis() -> None:
    df = _make_synthetic_daily(35)
    roll = compute_rolling_averages(df, "M01AB", windows=(7, 28))
    assert roll.loc[6, "rolling_7"] == pytest.approx(np.mean(np.arange(1.0, 8.0)))
    assert roll.loc[27, "rolling_28"] == pytest.approx(np.mean(np.arange(1.0, 29.0)))

    bt_summary = pd.DataFrame(
        [
            {"category": "MACRO_AVERAGE", "model": "Random Forest", "horizon_band": "All (1-30)", "MAE": 2.1},
            {"category": "MACRO_AVERAGE", "model": "Seasonal Naive", "horizon_band": "All (1-30)", "MAE": 3.4},
        ]
    )
    kpis = compute_overview_kpis(df, backtest_summary_df=bt_summary)
    assert kpis["num_categories"] == 8
    assert kpis["total_observations"] == 35
    assert kpis["best_model_macro_mae"] == "Random Forest"
    assert kpis["best_macro_mae_value"] == pytest.approx(2.1)
    assert kpis["highest_category"] == "R06"
    assert kpis["lowest_category"] == "M01AB"


def test_forecast_selection_and_horizon_filtering() -> None:
    dates = pd.date_range("2022-02-01", periods=30, freq="D")
    rows = []
    for cat in ("M01AB", "N02BE"):
        for model in ("Random Forest", "Seasonal Naive"):
            for h, d in enumerate(dates, start=1):
                rows.append(
                    {
                        "date": d.strftime("%Y-%m-%d"),
                        "category": cat,
                        "model": model,
                        "predicted_sales": float(h + (10 if cat == "N02BE" else 0)),
                        "forecast_horizon": h,
                        "forecast_origin": "2022-01-31",
                    }
                )
    fc_df = pd.DataFrame(rows)

    sub_7, sum_7 = filter_forecast_data(fc_df, "N02BE", "Random Forest", horizon=7)
    assert len(sub_7) == 7
    assert sum_7["total_predicted_demand"] == pytest.approx(sum(range(11, 18)))
    assert sum_7["forecast_origin"] == "2022-01-31"
    assert sum_7["forecast_end"] == "2022-02-07"

    sub_14, _ = filter_forecast_data(fc_df, "M01AB", "Seasonal Naive", horizon=14)
    assert len(sub_14) == 14

    sub_30, _ = filter_forecast_data(fc_df, "N02BE", "Random Forest", horizon=30)
    assert len(sub_30) == 30

    with pytest.raises(ValueError, match="No forecast rows found"):
        filter_forecast_data(fc_df, "UNKNOWN", "Random Forest", horizon=7)


def test_streamlit_app_renders_all_seven_pages_without_errors() -> None:
    from streamlit.testing.v1 import AppTest

    pages = [
        "Overview",
        "Exploratory Data Analysis",
        "Demand Trends",
        "Model Performance",
        "Forecast Explorer",
        "Backtesting & Reliability",
        "Data Quality",
    ]
    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on {page_name}: {at.exception}"
        assert len(at.error) == 0, f"Error alert on {page_name}"
