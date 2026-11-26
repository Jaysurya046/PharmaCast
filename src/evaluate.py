"""Model evaluation, safe sMAPE, feature importance, and diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.data_loader import ATC_CATEGORIES, PROJECT_ROOT
from src.feature_engineering import DEFAULT_FEATURES_PATH, get_feature_columns
from src.train import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODELS_DIR,
    predict_seasonal_naive,
    train_all_models,
)

DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_PLOTS_DIR = DEFAULT_OUTPUTS_DIR / "plots"


def compute_smape(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Compute symmetric Mean Absolute Percentage Error (sMAPE) in percent [0, 200].

    When both ``actual == 0`` and ``predicted == 0``, that observation contributes ``0.0``
    to avoid division-by-zero errors.
    """
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if actual.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {actual.shape} vs y_pred {pred.shape}.")
    if actual.size == 0:
        raise ValueError("Cannot compute sMAPE on empty arrays.")

    numerator = 200.0 * np.abs(actual - pred)
    denominator = np.abs(actual) + np.abs(pred)
    ratios = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0.0,
    )
    return float(np.mean(ratios))


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and safe sMAPE for regression forecasts."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": round(float(mean_absolute_error(actual, pred)), 4),
        "rmse": round(float(root_mean_squared_error(actual, pred)), 4),
        "smape": round(compute_smape(actual, pred), 4),
        "n_samples": int(len(actual)),
    }


def _generate_evaluation_plots(
    predictions_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    """Generate interactive Plotly HTML charts for Phase 3 evaluation."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs Predicted across categories (faceted)
    fig_avp = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=[f"Category {cat}" for cat in ATC_CATEGORIES],
        shared_xaxes=False,
        vertical_spacing=0.07,
    )
    for idx, cat in enumerate(ATC_CATEGORIES):
        row = idx // 2 + 1
        col = idx % 2 + 1
        cat_rf = predictions_df.loc[
            (predictions_df["category"] == cat) & (predictions_df["model"] == "Random Forest")
        ]
        cat_sn = predictions_df.loc[
            (predictions_df["category"] == cat) & (predictions_df["model"] == "Seasonal Naive")
        ]
        show_legend = idx == 0
        fig_avp.add_trace(
            go.Scatter(
                x=cat_rf["date"],
                y=cat_rf["actual"],
                mode="lines",
                name="Actual",
                line=dict(color="#1f2937", width=1.6),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig_avp.add_trace(
            go.Scatter(
                x=cat_rf["date"],
                y=cat_rf["predicted"],
                mode="lines",
                name="Random Forest",
                line=dict(color="#2563eb", width=1.4),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
        fig_avp.add_trace(
            go.Scatter(
                x=cat_sn["date"],
                y=cat_sn["predicted"],
                mode="lines",
                name="Seasonal Naive",
                line=dict(color="#d97706", width=1.2, dash="dot"),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
    fig_avp.update_layout(
        title="Test Period: Actual vs Predicted Daily Sales Across All ATC Categories",
        template="plotly_white",
        height=1100,
    )
    fig_avp.write_html(plots_dir / "actual_vs_predicted.html")

    # 2. Residual distributions
    fig_res = px.box(
        predictions_df,
        x="category",
        y="residual",
        color="model",
        title="Test Set Residual Distribution (Actual - Predicted) by Category & Model",
        labels={"residual": "Residual (Actual - Predicted)", "category": "ATC Category"},
        template="plotly_white",
        height=520,
    )
    fig_res.add_hline(y=0, line_dash="dash", line_color="#6b7280")
    fig_res.write_html(plots_dir / "residual_distribution.html")

    # 3. Category-wise RMSE comparison
    cat_only = comparison_df.loc[comparison_df["category"] != "MACRO_AVERAGE"].copy()
    comp_long = cat_only.melt(
        id_vars=["category"],
        value_vars=["seasonal_naive_rmse", "random_forest_rmse"],
        var_name="model",
        value_name="rmse",
    )
    comp_long["model"] = comp_long["model"].map(
        {"seasonal_naive_rmse": "Seasonal Naive", "random_forest_rmse": "Random Forest"}
    )
    fig_comp = px.bar(
        comp_long,
        x="category",
        y="rmse",
        color="model",
        barmode="group",
        title="Test RMSE Comparison: Seasonal Naive vs Random Forest",
        labels={"rmse": "RMSE", "category": "ATC Category"},
        template="plotly_white",
        height=460,
    )
    fig_comp.write_html(plots_dir / "model_comparison.html")

    # 4. Combined Feature Importance heatmap
    pivot_imp = importance_df.pivot(
        index="feature", columns="category", values="gini_importance"
    ).loc[get_feature_columns()]
    fig_imp = px.imshow(
        pivot_imp.round(3),
        text_auto=True,
        color_continuous_scale="Blues",
        title="Random Forest Gini Feature Importance Across ATC Categories",
        labels={"color": "Importance"},
        template="plotly_white",
        height=520,
    )
    fig_imp.write_html(plots_dir / "feature_importance.html")


def evaluate_and_export(
    features_path: Path | str = DEFAULT_FEATURES_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    categories: Sequence[str] = ATC_CATEGORIES,
    tune_on_validation: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train (if needed) and evaluate Seasonal Naive vs Random Forest on identical test dates."""
    trained_bundle = train_all_models(
        features_path=features_path,
        models_dir=models_dir,
        metadata_path=metadata_path,
        categories=categories,
        tune_on_validation=tune_on_validation,
    )
    results = trained_bundle["results"]
    feature_cols = get_feature_columns()

    metrics_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    importance_rows: list[dict[str, Any]] = []

    for cat in categories:
        bundle = results[cat]
        val_df = bundle["val_df"]
        test_df = bundle["test_df"]
        final_model = bundle["final_model"]
        val_model = bundle["val_model"]
        split_info = bundle["split_info"]

        y_test = test_df["sales"].to_numpy(dtype=float)

        # Model A: Seasonal Naive (lag_7)
        sn_pred = predict_seasonal_naive(test_df, lag_col="lag_7")
        sn_metrics = compute_regression_metrics(y_test, sn_pred)

        # Model B: Random Forest
        rf_pred = np.clip(final_model.predict(test_df[feature_cols]), a_min=0.0, a_max=None)
        rf_metrics = compute_regression_metrics(y_test, rf_pred)

        for model_name, m in [("Seasonal Naive", sn_metrics), ("Random Forest", rf_metrics)]:
            metrics_rows.append(
                {
                    "category": cat,
                    "model": model_name,
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "smape": m["smape"],
                    "n_test": m["n_samples"],
                    "test_start": split_info["test_start"],
                    "test_end": split_info["test_end"],
                }
            )

        best_rmse_model = "Random Forest" if rf_metrics["rmse"] < sn_metrics["rmse"] else "Seasonal Naive"
        best_mae_model = "Random Forest" if rf_metrics["mae"] < sn_metrics["mae"] else "Seasonal Naive"
        best_smape_model = "Random Forest" if rf_metrics["smape"] < sn_metrics["smape"] else "Seasonal Naive"

        comparison_rows.append(
            {
                "category": cat,
                "seasonal_naive_mae": sn_metrics["mae"],
                "random_forest_mae": rf_metrics["mae"],
                "seasonal_naive_rmse": sn_metrics["rmse"],
                "random_forest_rmse": rf_metrics["rmse"],
                "seasonal_naive_smape": sn_metrics["smape"],
                "random_forest_smape": rf_metrics["smape"],
                "rmse_improvement_pct": round(
                    ((sn_metrics["rmse"] - rf_metrics["rmse"]) / sn_metrics["rmse"]) * 100, 2
                )
                if sn_metrics["rmse"] > 0
                else 0.0,
                "best_model_mae": best_mae_model,
                "best_model_rmse": best_rmse_model,
                "best_model_smape": best_smape_model,
            }
        )

        for model_name, preds in [("Seasonal Naive", sn_pred), ("Random Forest", rf_pred)]:
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "date": test_df["date"].dt.strftime("%Y-%m-%d"),
                        "category": cat,
                        "model": model_name,
                        "actual": np.round(y_test, 6),
                        "predicted": np.round(preds, 6),
                        "residual": np.round(y_test - preds, 6),
                    }
                )
            )

        # Feature importance: Gini on final model + Permutation on held-out validation set
        # Use single-threaded prediction on small validation slice to avoid joblib dispatch overhead
        orig_n_jobs = getattr(val_model, "n_jobs", None)
        val_model.n_jobs = 1
        try:
            perm = permutation_importance(
                val_model,
                val_df[feature_cols],
                val_df["sales"],
                n_repeats=10,
                random_state=42,
                n_jobs=1,
            )
        finally:
            val_model.n_jobs = orig_n_jobs
        gini_vals = final_model.feature_importances_
        ranks = pd.Series(gini_vals).rank(ascending=False, method="min").astype(int).tolist()
        for feat_idx, feat_name in enumerate(feature_cols):
            importance_rows.append(
                {
                    "category": cat,
                    "feature": feat_name,
                    "gini_importance": round(float(gini_vals[feat_idx]), 6),
                    "permutation_importance_val_mean": round(float(perm.importances_mean[feat_idx]), 6),
                    "permutation_importance_val_std": round(float(perm.importances_std[feat_idx]), 6),
                    "gini_rank": ranks[feat_idx],
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    comparison_df = pd.DataFrame(comparison_rows)
    importance_df = pd.DataFrame(importance_rows).sort_values(
        ["category", "gini_importance"], ascending=[True, False]
    ).reset_index(drop=True)

    # Append macro-average row to comparison_df and model_metrics.csv
    macro_sn = metrics_df.loc[metrics_df["model"] == "Seasonal Naive", ["mae", "rmse", "smape"]].mean()
    macro_rf = metrics_df.loc[metrics_df["model"] == "Random Forest", ["mae", "rmse", "smape"]].mean()
    macro_row = {
        "category": "MACRO_AVERAGE",
        "seasonal_naive_mae": round(float(macro_sn["mae"]), 4),
        "random_forest_mae": round(float(macro_rf["mae"]), 4),
        "seasonal_naive_rmse": round(float(macro_sn["rmse"]), 4),
        "random_forest_rmse": round(float(macro_rf["rmse"]), 4),
        "seasonal_naive_smape": round(float(macro_sn["smape"]), 4),
        "random_forest_smape": round(float(macro_rf["smape"]), 4),
        "rmse_improvement_pct": round(
            ((macro_sn["rmse"] - macro_rf["rmse"]) / macro_sn["rmse"]) * 100, 2
        ),
        "best_model_mae": "Random Forest" if macro_rf["mae"] < macro_sn["mae"] else "Seasonal Naive",
        "best_model_rmse": "Random Forest" if macro_rf["rmse"] < macro_sn["rmse"] else "Seasonal Naive",
        "best_model_smape": "Random Forest" if macro_rf["smape"] < macro_sn["smape"] else "Seasonal Naive",
    }
    comparison_df = pd.concat([comparison_df, pd.DataFrame([macro_row])], ignore_index=True)

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_dir / "model_metrics.csv", index=False)
    predictions_df.to_csv(out_dir / "test_predictions.csv", index=False)
    comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)
    importance_df.to_csv(out_dir / "feature_importance.csv", index=False)

    # Update metadata with test evaluation summary
    meta_file = Path(metadata_path)
    if meta_file.exists():
        meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
        meta_json["macro_average_test_metrics"] = {
            "Seasonal Naive": {k: round(float(v), 4) for k, v in macro_sn.items()},
            "Random Forest": {k: round(float(v), 4) for k, v in macro_rf.items()},
        }
        meta_file.write_text(json.dumps(meta_json, indent=2), encoding="utf-8")

    _generate_evaluation_plots(predictions_df, comparison_df, importance_df, out_dir / "plots")

    return {
        "model_metrics": metrics_df,
        "test_predictions": predictions_df,
        "model_comparison": comparison_df,
        "feature_importance": importance_df,
    }


if __name__ == "__main__":
    eval_outputs = evaluate_and_export()
    print("=== Model Comparison (Test Set) ===")
    print(eval_outputs["model_comparison"].to_string(index=False))
    print("\n=== Top Feature Importance (Mean Across Categories) ===")
    mean_imp = (
        eval_outputs["feature_importance"]
        .groupby("feature")[["gini_importance", "permutation_importance_val_mean"]]
        .mean()
        .sort_values("gini_importance", ascending=False)
        .round(4)
    )
    print(mean_imp.to_string())
