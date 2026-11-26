"""Unit tests for PharmaCast recursive 30-day forecasting engine."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import ATC_CATEGORIES
from src.feature_engineering import build_next_step_features, get_feature_columns
from src.forecast import (
    forecast_recursive_random_forest,
    forecast_recursive_seasonal_naive,
    generate_30_day_forecasts,
)


class _RecordingLag1Model:
    """Dummy model that records received feature DataFrames and predicts lag_1 + 1.0."""

    def __init__(self, offset: float = 1.0) -> None:
        self.offset = offset
        self.recorded_frames: list[pd.DataFrame] = []

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.recorded_frames.append(X.copy())
        return X["lag_1"].to_numpy(dtype=float) + self.offset


class _NegativeOutputModel:
    """Dummy model that always returns negative values to test non-negativity clipping."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), -5.25, dtype=float)


def test_build_next_step_features_matches_training_order_and_math() -> None:
    history = np.arange(1.0, 31.0)  # 30 days: 1.0 .. 30.0
    feats = build_next_step_features(history, "2022-02-05")  # Saturday

    assert list(feats.keys()) == get_feature_columns()
    assert feats["lag_1"] == pytest.approx(30.0)
    assert feats["lag_7"] == pytest.approx(24.0)
    assert feats["lag_14"] == pytest.approx(17.0)
    assert feats["lag_28"] == pytest.approx(3.0)
    assert feats["rolling_mean_7"] == pytest.approx(np.mean(history[-7:]))
    assert feats["rolling_mean_28"] == pytest.approx(np.mean(history[-28:]))
    assert feats["day_of_week"] == 5
    assert feats["day_of_month"] == 5
    assert feats["month"] == 2
    assert feats["is_weekend"] == 1


def test_recursive_rf_horizon_dates_recursion_and_feature_order() -> None:
    dates = pd.date_range("2022-01-01", periods=35, freq="D")
    values = np.arange(10.0, 45.0)  # last value is 44.0 on 2022-02-04
    model = _RecordingLag1Model(offset=1.0)

    fc = forecast_recursive_random_forest(dates, values, model=model, horizon=30, category="M01AB")

    assert len(fc) == 30
    assert fc["forecast_horizon"].tolist() == list(range(1, 31))
    assert (fc["forecast_origin"] == pd.Timestamp("2022-02-04")).all()
    expected_dates = pd.date_range("2022-02-05", periods=30, freq="D").tolist()
    assert fc["date"].tolist() == expected_dates

    # Verify feature column ordering passed to model on every recursive step
    for frame in model.recorded_frames:
        assert list(frame.columns) == get_feature_columns()

    # Step 1: lag_1 = 44.0 -> pred = 45.0
    # Step 2: lag_1 must equal step 1 pred (45.0) -> pred = 46.0
    # Step 8: lag_7 must equal step 1 pred (45.0)
    assert fc.loc[0, "predicted_sales"] == pytest.approx(45.0)
    assert model.recorded_frames[1].iloc[0]["lag_1"] == pytest.approx(45.0)
    assert fc.loc[1, "predicted_sales"] == pytest.approx(46.0)
    assert model.recorded_frames[7].iloc[0]["lag_7"] == pytest.approx(45.0)


def test_recursive_rf_clips_negative_predictions() -> None:
    dates = pd.date_range("2022-01-01", periods=30, freq="D")
    values = np.ones(30) * 5.0
    fc = forecast_recursive_random_forest(dates, values, model=_NegativeOutputModel(), horizon=30)
    assert (fc["predicted_sales"] == 0.0).all()
    assert (fc["predicted_sales"] >= 0.0).all()


def test_recursive_seasonal_naive_uses_history_then_recursive_predictions() -> None:
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    # Last 7 values are [11, 12, 13, 14, 15, 16, 17]
    values = np.arange(8.0, 18.0)

    fc = forecast_recursive_seasonal_naive(dates, values, horizon=14, category="N05C")
    assert len(fc) == 14
    # Days 1..7 repeat [11..17]; Days 8..14 recursively repeat days 1..7 ([11..17])
    assert fc["predicted_sales"].iloc[:7].tolist() == [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    assert fc["predicted_sales"].iloc[7:14].tolist() == [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]


def test_generate_30_day_forecasts_all_eight_categories(tmp_path: Path) -> None:
    dates = pd.date_range("2022-01-01", periods=40, freq="D")
    wide = pd.DataFrame({"date": dates.strftime("%Y-%m-%d")})
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for idx, cat in enumerate(ATC_CATEGORIES):
        wide[cat] = np.linspace(5.0 + idx, 15.0 + idx, 40)
        joblib.dump(_RecordingLag1Model(offset=0.5), models_dir / f"random_forest_{cat}.joblib")

    cleaned_path = tmp_path / "daily_sales_cleaned.csv"
    wide.to_csv(cleaned_path, index=False)
    out_csv = tmp_path / "forecast_30_days.csv"

    result = generate_30_day_forecasts(
        cleaned_data_path=cleaned_path,
        models_dir=models_dir,
        output_csv_path=out_csv,
        plots_dir=None,
        horizon=30,
    )

    assert out_csv.exists()
    assert len(result) == 8 * 30 * 2  # 480 rows
    assert set(result["category"].unique()) == set(ATC_CATEGORIES)
    assert set(result["model"].unique()) == {"Random Forest", "Seasonal Naive"}
    assert (result["predicted_sales"] >= 0.0).all()
    assert result["date"].min() == "2022-02-10"
    assert result["date"].max() == "2022-03-11"


def test_forecasting_errors_on_short_history_or_missing_model(tmp_path: Path) -> None:
    short_dates = pd.date_range("2022-01-01", periods=10, freq="D")
    short_vals = np.ones(10)
    with pytest.raises(ValueError, match="At least 28"):
        forecast_recursive_random_forest(short_dates, short_vals, model=_RecordingLag1Model())

    cleaned_path = tmp_path / "cleaned.csv"
    pd.DataFrame({"date": ["2022-01-01"] * 30, "M01AB": np.ones(30)}).to_csv(cleaned_path, index=False)
    with pytest.raises(ValueError, match="duplicate dates"):
        forecast_recursive_seasonal_naive(
            pd.to_datetime(["2022-01-01", "2022-01-01", "2022-01-02", "2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"]),
            np.ones(7),
        )

    # Missing model raises FileNotFoundError
    dates = pd.date_range("2022-01-01", periods=35, freq="D")
    wide = pd.DataFrame({"date": dates.strftime("%Y-%m-%d")})
    for cat in ATC_CATEGORIES:
        wide[cat] = np.ones(35)
    valid_cleaned = tmp_path / "valid_cleaned.csv"
    wide.to_csv(valid_cleaned, index=False)
    with pytest.raises(FileNotFoundError):
        generate_30_day_forecasts(
            cleaned_data_path=valid_cleaned,
            models_dir=tmp_path / "empty_models",
            output_csv_path=tmp_path / "out.csv",
            plots_dir=None,
        )
