"""Model training and persistence for PharmaCast (Seasonal Naive & Random Forest)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.data_loader import ATC_CATEGORIES, PROJECT_ROOT
from src.feature_engineering import (
    DEFAULT_FEATURES_PATH,
    chronological_split,
    get_feature_columns,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_METADATA_PATH = DEFAULT_MODELS_DIR / "model_metadata.json"

DEFAULT_RF_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

# Lightweight candidate set evaluated ONLY on validation split (never test split)
CANDIDATE_RF_CONFIGS: list[dict[str, Any]] = [
    {**DEFAULT_RF_PARAMS},
    {**DEFAULT_RF_PARAMS, "max_depth": 8, "min_samples_leaf": 4},
    {**DEFAULT_RF_PARAMS, "max_depth": 16, "min_samples_leaf": 2},
]


def predict_seasonal_naive(df: pd.DataFrame, lag_col: str = "lag_7") -> np.ndarray:
    """Generate Seasonal Naive predictions using sales from 7 days prior.

    Args:
        df: Chronologically ordered DataFrame containing ``lag_col``.
        lag_col: Column holding the 7-day lagged actual sales value.

    Returns:
        NumPy array of non-negative predictions.
    """
    if lag_col not in df.columns:
        raise ValueError(f"Expected '{lag_col}' column for Seasonal Naive baseline.")
    if df[lag_col].isna().any():
        raise ValueError(
            f"Missing values detected in '{lag_col}'. "
            "Drop or handle initial unavailable lag observations before prediction."
        )
    return np.clip(df[lag_col].to_numpy(dtype=float), a_min=0.0, a_max=None)


def select_best_rf_config_on_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    candidates: Sequence[dict[str, Any]] = CANDIDATE_RF_CONFIGS,
) -> tuple[dict[str, Any], RandomForestRegressor, dict[str, float]]:
    """Select Random Forest hyperparameters strictly on the chronological validation split.

    Returns the best config, the model fitted on ``X_train``, and its validation metrics.
    """
    best_config: dict[str, Any] | None = None
    best_val_model: RandomForestRegressor | None = None
    best_val_rmse = float("inf")
    best_val_mae = float("inf")

    for cfg in candidates:
        model = RandomForestRegressor(**cfg)
        model.fit(X_train, y_train)
        val_pred = np.clip(model.predict(X_val), a_min=0.0, a_max=None)
        val_rmse = float(root_mean_squared_error(y_val, val_pred))
        val_mae = float(mean_absolute_error(y_val, val_pred))

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_val_mae = val_mae
            best_config = dict(cfg)
            best_val_model = model

    assert best_config is not None and best_val_model is not None
    return best_config, best_val_model, {"val_rmse": best_val_rmse, "val_mae": best_val_mae}


def get_model_path(category: str, models_dir: Path | str = DEFAULT_MODELS_DIR) -> Path:
    """Return the canonical Joblib path for a category's Random Forest model."""
    return Path(models_dir) / f"random_forest_{category}.joblib"


def train_category_model(
    cat_features_df: pd.DataFrame,
    category: str,
    feature_cols: Sequence[str] | None = None,
    tune_on_validation: bool = True,
) -> dict[str, Any]:
    """Train and validate a Random Forest Regressor for a single ATC category.

    1. Splits chronologically into Train (70%), Validation (15%), and Test (15%).
    2. Evaluates candidate configs on Validation (never touching Test).
    3. Saves the validation-fitted model (for leak-free validation permutation
       importance) and refits the selected config on Train + Validation prior to
       final Test evaluation and persistence.
    """
    features = list(feature_cols or get_feature_columns())
    train_df, val_df, test_df = chronological_split(cat_features_df)

    X_train, y_train = train_df[features], train_df["sales"]
    X_val, y_val = val_df[features], val_df["sales"]

    if tune_on_validation:
        selected_params, val_model, val_metrics = select_best_rf_config_on_validation(
            X_train, y_train, X_val, y_val
        )
    else:
        selected_params = dict(DEFAULT_RF_PARAMS)
        val_model = RandomForestRegressor(**selected_params)
        val_model.fit(X_train, y_train)
        val_pred = np.clip(val_model.predict(X_val), a_min=0.0, a_max=None)
        val_metrics = {
            "val_rmse": float(root_mean_squared_error(y_val, val_pred)),
            "val_mae": float(mean_absolute_error(y_val, val_pred)),
        }

    # Refit selected hyperparameters on combined chronological train + validation window
    train_val_df = pd.concat([train_df, val_df], ignore_index=True).sort_values("date")
    final_model = RandomForestRegressor(**selected_params)
    final_model.fit(train_val_df[features], train_val_df["sales"])

    return {
        "category": category,
        "final_model": final_model,
        "val_model": val_model,
        "selected_params": selected_params,
        "val_metrics": val_metrics,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "split_info": {
            "train_rows": int(len(train_df)),
            "train_start": train_df["date"].min().strftime("%Y-%m-%d"),
            "train_end": train_df["date"].max().strftime("%Y-%m-%d"),
            "val_rows": int(len(val_df)),
            "val_start": val_df["date"].min().strftime("%Y-%m-%d"),
            "val_end": val_df["date"].max().strftime("%Y-%m-%d"),
            "test_rows": int(len(test_df)),
            "test_start": test_df["date"].min().strftime("%Y-%m-%d"),
            "test_end": test_df["date"].max().strftime("%Y-%m-%d"),
        },
    }


def train_all_models(
    features_path: Path | str = DEFAULT_FEATURES_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
    categories: Sequence[str] = ATC_CATEGORIES,
    tune_on_validation: bool = True,
) -> dict[str, Any]:
    """Train Random Forest models for all ATC categories and persist artifacts."""
    feat_path = Path(features_path)
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Engineered features dataset not found: {feat_path}. "
            "Run src/feature_engineering.py first."
        )

    features_df = pd.read_csv(feat_path)
    features_df["date"] = pd.to_datetime(features_df["date"], errors="raise")
    feature_cols = get_feature_columns()

    out_models_dir = Path(models_dir)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    metadata_categories: dict[str, Any] = {}

    for cat in categories:
        cat_df = features_df.loc[features_df["category"] == cat].copy()
        if cat_df.empty:
            raise ValueError(f"No feature rows found for category '{cat}'.")

        trained = train_category_model(
            cat_df,
            category=cat,
            feature_cols=feature_cols,
            tune_on_validation=tune_on_validation,
        )
        model_file = get_model_path(cat, out_models_dir)
        joblib.dump(trained["final_model"], model_file)

        results[cat] = trained
        metadata_categories[cat] = {
            "model_file": str(model_file.relative_to(PROJECT_ROOT))
            if model_file.is_relative_to(PROJECT_ROOT)
            else str(model_file),
            "hyperparameters": trained["selected_params"],
            "validation_metrics": trained["val_metrics"],
            "splits": trained["split_info"],
        }

    metadata_payload = {
        "random_state": 42,
        "feature_columns": feature_cols,
        "default_hyperparameters": DEFAULT_RF_PARAMS,
        "categories": metadata_categories,
    }
    meta_file = Path(metadata_path)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {"results": results, "metadata": metadata_payload}


def load_trained_model(category: str, models_dir: Path | str = DEFAULT_MODELS_DIR) -> RandomForestRegressor:
    """Load a persisted Random Forest model for an ATC category."""
    model_path = get_model_path(category, models_dir=models_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found for category '{category}' at {model_path}. "
            "Run src/train.py first."
        )
    return joblib.load(model_path)


if __name__ == "__main__":
    output = train_all_models()
    meta = output["metadata"]
    first_cat = next(iter(meta["categories"].values()))
    splits = first_cat["splits"]
    print(f"Trained {len(meta['categories'])} Random Forest models.")
    print(
        f"Train: {splits['train_start']} to {splits['train_end']} ({splits['train_rows']} rows/cat) | "
        f"Val: {splits['val_start']} to {splits['val_end']} ({splits['val_rows']} rows/cat) | "
        f"Test: {splits['test_start']} to {splits['test_end']} ({splits['test_rows']} rows/cat)"
    )
