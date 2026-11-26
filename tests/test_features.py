"""Unit tests for PharmaCast time-series feature engineering and chronological splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    chronological_split,
    create_all_category_features,
    create_category_features,
    get_feature_columns,
    validate_feature_data,
)


def _make_synthetic_wide_df(days: int = 60, categories: tuple[str, ...] = ("M01AB", "N02BE")) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    data: dict[str, object] = {"date": dates}
    for idx, cat in enumerate(categories):
        data[cat] = [float((idx + 1) * 10 + d) for d in range(days)]
    return pd.DataFrame(data)


def test_feature_columns_consistency() -> None:
    expected = [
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
    ]
    assert get_feature_columns() == expected


def test_lag_and_rolling_calculations() -> None:
    df = _make_synthetic_wide_df(days=40, categories=("M01AB",))
    # Shuffle rows to ensure function sorts chronologically
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    feat = create_category_features(shuffled, category="M01AB", dropna=True)
    # 40 - 28 initial rows = 12 rows remaining
    assert len(feat) == 12
    assert feat["date"].is_monotonic_increasing

    # First valid row corresponds to day index 28 (sales = 10 + 28 = 38.0)
    first = feat.iloc[0]
    assert first["sales"] == pytest.approx(38.0)
    assert first["lag_1"] == pytest.approx(37.0)
    assert first["lag_7"] == pytest.approx(31.0)
    assert first["lag_14"] == pytest.approx(24.0)
    assert first["lag_28"] == pytest.approx(10.0)
    # rolling_mean_7 uses days 21..27 (sales 31..37) -> mean = 34.0
    assert first["rolling_mean_7"] == pytest.approx(34.0)
    # rolling_mean_28 uses days 0..27 (sales 10..37) -> mean = 23.5
    assert first["rolling_mean_28"] == pytest.approx(23.5)


def test_no_target_leakage_from_current_or_future_sales() -> None:
    df = _make_synthetic_wide_df(days=40, categories=("M01AB",))
    baseline_feat = create_category_features(df, category="M01AB", dropna=True)

    # Perturb sales on the last day and verify features ON THAT SAME DAY do not change
    perturbed = df.copy()
    perturbed.loc[perturbed.index[-1], "M01AB"] = 9999.0
    perturbed_feat = create_category_features(perturbed, category="M01AB", dropna=True)

    feature_cols = get_feature_columns()
    assert np.allclose(
        baseline_feat[feature_cols].to_numpy(),
        perturbed_feat[feature_cols].to_numpy(),
    )


def test_category_isolation() -> None:
    df = _make_synthetic_wide_df(days=40, categories=("M01AB", "N02BE"))
    feat_base = create_all_category_features(df, categories=("M01AB", "N02BE"), dropna=True)

    # Corrupt N02BE wildly; M01AB features must remain identical
    df_mod = df.copy()
    df_mod["N02BE"] = df_mod["N02BE"] * 100.0 + 500.0
    feat_mod = create_all_category_features(df_mod, categories=("M01AB", "N02BE"), dropna=True)

    m01_base = feat_base.loc[feat_base["category"] == "M01AB"].reset_index(drop=True)
    m01_mod = feat_mod.loc[feat_mod["category"] == "M01AB"].reset_index(drop=True)
    pd.testing.assert_frame_equal(m01_base, m01_mod)


def test_chronological_splitting_per_category() -> None:
    df = _make_synthetic_wide_df(days=128, categories=("M01AB", "N02BE"))
    feat = create_all_category_features(df, categories=("M01AB", "N02BE"), dropna=True)
    # 100 rows per category
    train_df, val_df, test_df = chronological_split(feat, 0.70, 0.15, 0.15)

    assert len(train_df) == 140
    assert len(val_df) == 30
    assert len(test_df) == 30

    for cat in ("M01AB", "N02BE"):
        tr_c = train_df.loc[train_df["category"] == cat]
        va_c = val_df.loc[val_df["category"] == cat]
        te_c = test_df.loc[test_df["category"] == cat]
        assert tr_c["date"].max() < va_c["date"].min()
        assert va_c["date"].max() < te_c["date"].min()


def test_validate_feature_data_detects_leakage() -> None:
    df = _make_synthetic_wide_df(days=40, categories=("M01AB",))
    feat = create_all_category_features(df, categories=("M01AB",), dropna=True)

    assert validate_feature_data(feat, source_daily_df=df, categories=("M01AB",))["valid"] is True

    leaked = feat.copy()
    leaked["rolling_mean_7"] = leaked["sales"]
    with pytest.raises(ValueError, match="Leakage or calculation mismatch"):
        validate_feature_data(leaked, source_daily_df=df, categories=("M01AB",))
