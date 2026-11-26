# PharmaCast Architecture

## System Overview

PharmaCast separates batch data engineering, ML training, multi-step forecasting, and rolling-origin backtesting (`src/`) from interactive visualization (`dashboard/`). The Streamlit app reads precomputed artifacts in `data/processed/` and `outputs/` without retraining models on startup.

```mermaid
flowchart LR
    A["data/raw/<br/>Kaggle POS CSVs"] --> B["src/data_loader.py<br/>Discovery & Schema Inspection"]
    B --> C["src/preprocessing.py<br/>Validation, Cleaning & Quality Report"]
    C --> D["data/processed/<br/>daily_sales_cleaned.csv"]
    D --> E["notebooks/<br/>exploratory_analysis.ipynb"]
    D --> F["src/feature_engineering.py<br/>Lags, Rolling Means & Calendar"]
    F --> G["data/processed/<br/>features_dataset.csv"]
    G --> H["src/train.py<br/>8 Random Forest Models + Seasonal Naive"]
    H --> I["models/<br/>random_forest_*.joblib & metadata"]
    H --> J["src/evaluate.py<br/>One-Step-Ahead Test Metrics"]
    D --> K["src/forecast.py<br/>Recursive 30-Day Forecasting"]
    I --> K
    D --> L["src/backtesting.py<br/>41-Origin Rolling Backtest"]
    I --> L
    C --> M["outputs/<br/>Reports, Metrics & Forecasts"]
    J --> M
    K --> M
    L --> M
    D --> N["dashboard/app.py<br/>7-Page Streamlit Analytics UI"]
    M --> N
```

## Module Responsibilities

| Module | Responsibility | Primary Outputs |
| :--- | :--- | :--- |
| `src/data_loader.py` | Discovers CSVs in `data/raw/`, inspects schema, parses dates. | In-memory DataFrames & summaries |
| `src/preprocessing.py` | Validates schema, preserves `NaN`s, detects duplicates/negatives, sorts chronologically. | `data/processed/daily_sales_cleaned.csv`, `outputs/data_quality_report.csv` |
| `src/feature_engineering.py` | Builds isolated per-category lags, `shift(1)` rolling means, calendar features, and `build_next_step_features()`. | `data/processed/features_dataset.csv` |
| `src/train.py` | Chronological 70/15/15 split, validation tuning, final Train+Val fit, Joblib persistence. | `models/random_forest_<CAT>.joblib`, `models/model_metadata.json` |
| `src/evaluate.py` | Evaluates one-step-ahead test performance, safe sMAPE, Gini & validation permutation importance. | `outputs/model_comparison.csv`, `model_metrics.csv`, `test_predictions.csv`, `feature_importance.csv` |
| `src/forecast.py` | Deterministic 30-day recursive forecasting (`Random Forest` & `Seasonal Naive`) with non-negativity clipping. | `outputs/forecast_30_days.csv`, `outputs/forecast_30_days_complete_origin.csv` |
| `src/backtesting.py` | Rolling-origin 30-day recursive backtesting across 41 weekly origins. | `outputs/backtest_predictions.csv`, `backtest_metrics_by_horizon.csv`, `backtest_summary.csv` |
| `dashboard/app.py` | 7-page Streamlit UI backed by `dashboard/data_utils.py` and `dashboard/charts.py`. | Interactive browser UI |
