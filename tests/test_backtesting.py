"""Unit tests for PharmaCast rolling-origin 30-day recursive backtesting."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.backtesting import (
    run_rolling_backtest,
    select_rolling_origins,
    summarize_backtest_metrics,
)


class _Lag1EchoModel:
    """Dummy model predicting exact lag_1 so we can prove no future actuals leak in backtest."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_1"].to_numpy(dtype=float)


def test_select_rolling_origins_seven_day_spacing_and_complete_windows() -> None:
    dates = pd.date_range("2022-01-01", periods=90, freq="D")  # ends 2022-03-31
    origins = select_rolling_origins(dates, test_start_date="2022-02-01", horizon=30, step_days=7)

    # Last valid origin must be <= 2022-03-01 (30 days before 2022-03-31)
    assert origins[0] == pd.Timestamp("2022-02-01")
    assert origins[-1] <= pd.Timestamp("2022-03-01")
    assert all(
        (origins[i + 1] - origins[i]).days == 7 for i in range(len(origins) - 1)
    )
    date_set = set(dates)
    for orig in origins:
        for h in range(1, 31):
            assert orig + pd.Timedelta(days=h) in date_set


def test_backtest_uses_recursive_predictions_not_future_actuals(tmp_path: Path) -> None:
    cats = ("M01AB", "N02BE")
    dates = pd.date_range("2022-01-01", periods=80, freq="D")
    # Monotonically increasing actuals: 1..80 for M01AB, 101..180 for N02BE
    wide = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "M01AB": np.arange(1.0, 81.0),
            "N02BE": np.arange(101.0, 181.0),
        }
    )
    cleaned_path = tmp_path / "daily_sales_cleaned.csv"
    wide.to_csv(cleaned_path, index=False)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for cat in cats:
        joblib.dump(_Lag1EchoModel(), models_dir / f"random_forest_{cat}.joblib")

    bt = run_rolling_backtest(
        cleaned_data_path=cleaned_path,
        models_dir=models_dir,
        outputs_dir=tmp_path / "outputs",
        plots_dir=None,
        test_start_date="2022-02-10",  # index 40 (value=41.0 for M01AB)
        horizon=30,
        step_days=7,
        categories=cats,
    )

    preds = bt["backtest_predictions"]
    assert (tmp_path / "outputs" / "backtest_predictions.csv").exists()
    assert (tmp_path / "outputs" / "backtest_metrics_by_horizon.csv").exists()
    assert (tmp_path / "outputs" / "backtest_summary.csv").exists()

    # Check expected combinations: n_origins * 2 categories * 2 models * 30 horizons
    n_origins = len(bt["origins"])
    assert n_origins >= 2
    assert len(preds) == n_origins * len(cats) * 2 * 30

    # Because _Lag1EchoModel predicts lag_1 recursively without peeking at future actuals,
    # for origin 2022-02-10 (M01AB value=41.0), ALL horizons 1..30 must predict 41.0!
    # If future actuals had leaked into lag_1, horizon 2 would have predicted 42.0 instead of 41.0.
    first_orig_rf = preds.loc[
        (preds["origin_date"] == "2022-02-10")
        & (preds["category"] == "M01AB")
        & (preds["model"] == "Random Forest")
    ]
    assert np.allclose(first_orig_rf["predicted"], 41.0)


def test_summarize_backtest_metrics_exact_calculations_and_macro_average() -> None:
    df = pd.DataFrame(
        [
            # Category A: error=2.0 on h=1, error=0.0 on (0,0) on h=2
            {"origin_date": "2022-01-01", "date": "2022-01-02", "category": "A", "model": "RF", "horizon": 1, "actual": 10.0, "predicted": 8.0},
            {"origin_date": "2022-01-01", "date": "2022-01-03", "category": "A", "model": "RF", "horizon": 2, "actual": 0.0, "predicted": 0.0},
            # Category B: error=4.0 on h=1, error=4.0 on h=2 -> MAE=4.0, RMSE=4.0
            {"origin_date": "2022-01-01", "date": "2022-01-02", "category": "B", "model": "RF", "horizon": 1, "actual": 10.0, "predicted": 14.0},
            {"origin_date": "2022-01-01", "date": "2022-01-03", "category": "B", "model": "RF", "horizon": 2, "actual": 0.0, "predicted": 4.0},
        ]
    )
    by_h, summary = summarize_backtest_metrics(df, horizon_bands=(("All (1-30)", 1, 30),))
    assert len(by_h) == 4

    cat_a = summary.loc[(summary["category"] == "A") & (summary["model"] == "RF")].iloc[0]
    assert cat_a["MAE"] == pytest.approx(1.0)
    assert cat_a["RMSE"] == pytest.approx(np.sqrt(2.0), abs=1e-4)
    # sMAPE on (10,8) = 200*2/18 = 22.2222; (0,0) = 0 -> mean = 11.1111
    assert cat_a["sMAPE"] == pytest.approx(11.1111, abs=1e-3)

    cat_b = summary.loc[(summary["category"] == "B") & (summary["model"] == "RF")].iloc[0]
    assert cat_b["MAE"] == pytest.approx(4.0)
    assert cat_b["RMSE"] == pytest.approx(4.0)
    # sMAPE on (10,14)=200*4/24=33.3333; (0,4)=200 -> mean = 116.6667
    assert cat_b["sMAPE"] == pytest.approx(116.6667, abs=1e-3)

    macro = summary.loc[(summary["category"] == "MACRO_AVERAGE") & (summary["model"] == "RF")].iloc[0]
    assert macro["MAE"] == pytest.approx((1.0 + 4.0) / 2.0, abs=1e-4)
    assert macro["RMSE"] == pytest.approx((cat_a["RMSE"] + cat_b["RMSE"]) / 2.0, abs=1e-4)
    assert macro["sMAPE"] == pytest.approx((cat_a["sMAPE"] + cat_b["sMAPE"]) / 2.0, abs=1e-4)
