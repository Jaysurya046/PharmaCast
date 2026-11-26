"""Unit tests for PharmaCast baseline, Random Forest training, evaluation, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import compute_regression_metrics, compute_smape, evaluate_and_export
from src.feature_engineering import create_all_category_features, get_feature_columns
from src.train import load_trained_model, predict_seasonal_naive, train_all_models


def _make_synthetic_features_csv(tmp_path: Path, days: int = 90) -> tuple[Path, tuple[str, str]]:
    cats = ("M01AB", "N02BE")
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    rng = np.random.default_rng(42)
    wide = pd.DataFrame(
        {
            "date": dates,
            "M01AB": 10.0 + np.sin(np.arange(days) * 2 * np.pi / 7) + rng.normal(0, 0.5, days),
            "N02BE": 30.0 + np.cos(np.arange(days) * 2 * np.pi / 7) + rng.normal(0, 1.0, days),
        }
    )
    wide["M01AB"] = np.clip(wide["M01AB"], 0.0, None)
    wide["N02BE"] = np.clip(wide["N02BE"], 0.0, None)

    feat_df = create_all_category_features(wide, categories=cats, dropna=True)
    feat_path = tmp_path / "features_dataset.csv"
    feat_df.to_csv(feat_path, index=False)
    return feat_path, cats


def test_predict_seasonal_naive() -> None:
    df = pd.DataFrame({"lag_7": [5.0, 0.0, -1.0, 12.5]})
    preds = predict_seasonal_naive(df)
    assert np.allclose(preds, [5.0, 0.0, 0.0, 12.5])

    with pytest.raises(ValueError, match="Missing values"):
        predict_seasonal_naive(pd.DataFrame({"lag_7": [5.0, np.nan]}))


def test_safe_smape_handles_zeros_and_edge_cases() -> None:
    # Both zero -> 0 contribution; (0, 10) -> 200
    assert compute_smape([0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)
    assert compute_smape([0.0, 10.0], [0.0, 10.0]) == pytest.approx(0.0)
    assert compute_smape([0.0], [10.0]) == pytest.approx(200.0)

    metrics = compute_regression_metrics([0.0, 10.0], [0.0, 12.0])
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2.0), abs=1e-4)
    assert metrics["smape"] > 0.0


def test_training_persistence_and_evaluation_pipeline(tmp_path: Path) -> None:
    feat_path, cats = _make_synthetic_features_csv(tmp_path, days=90)
    models_dir = tmp_path / "models"
    meta_path = models_dir / "model_metadata.json"
    outputs_dir = tmp_path / "outputs"

    eval_out = evaluate_and_export(
        features_path=feat_path,
        models_dir=models_dir,
        metadata_path=meta_path,
        outputs_dir=outputs_dir,
        categories=cats,
        tune_on_validation=False,
    )

    for cat in cats:
        model_file = models_dir / f"random_forest_{cat}.joblib"
        assert model_file.exists()
        loaded_model = load_trained_model(cat, models_dir=models_dir)
        assert list(loaded_model.feature_names_in_) == get_feature_columns()

    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["feature_columns"] == get_feature_columns()
    assert set(meta["categories"].keys()) == set(cats)

    assert (outputs_dir / "model_metrics.csv").exists()
    assert (outputs_dir / "test_predictions.csv").exists()
    assert (outputs_dir / "model_comparison.csv").exists()
    assert (outputs_dir / "feature_importance.csv").exists()

    # Check both models evaluated on exact same test dates
    preds_df = eval_out["test_predictions"]
    sn_dates = preds_df.loc[preds_df["model"] == "Seasonal Naive", ["category", "date"]].reset_index(drop=True)
    rf_dates = preds_df.loc[preds_df["model"] == "Random Forest", ["category", "date"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(sn_dates, rf_dates)


def test_load_trained_model_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_trained_model("M01AB", models_dir=tmp_path)


def test_train_all_models_missing_features_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        train_all_models(features_path=tmp_path / "missing.csv", models_dir=tmp_path / "models")
