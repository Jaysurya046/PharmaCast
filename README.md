# PharmaCast — Pharmaceutical Demand Forecasting & Analytics Platform

PharmaCast is an end-to-end educational data science and machine learning platform for analyzing historical pharmaceutical sales and forecasting 30-day category-level demand across eight Anatomical Therapeutic Chemical (ATC) categories.

> **Scope & Disclaimer:** PharmaCast is an educational analytics prototype built on public 2014–2019 pharmacy point-of-sale (POS) data. **not** a clinical decision-support tool, and **not** a production inventory replenishment system.

---

## Dashboard Preview

Interactive 7-page Streamlit analytics application (`dashboard/app.py`):
- **Overview** · **Exploratory Data Analysis** · **Demand Trends** · **Model Performance** · **Forecast Explorer** · **Backtesting & Reliability** · **Data Quality**

> **Screenshots Placeholder:** Live browser screenshots are not yet committed. To add screenshots locally:
> 1. Run `python -m streamlit run dashboard/app.py`
> 2. Capture screenshots of Overview, EDA, Model Performance, Forecast Explorer, Backtesting & Reliability, and Data Quality.
> 3. Save PNGs under `docs/screenshots/` and link them here.

---

## Key Results

Eight category-specific `RandomForestRegressor` models were trained chronologically and compared against a `Seasonal Naive` (`t - 7`) baseline under two distinct evaluation regimes:

### 1. Rolling One-Step-Ahead Test Evaluation (`2018-12-01` to `2019-10-08`, `312` days/category)
- **Random Forest Macro-Average:** MAE `3.2776`, RMSE `4.3754`, sMAPE `66.60%`
- **Seasonal Naive Macro-Average:** MAE `4.3963`, RMSE `5.9348`, sMAPE `76.16%`
- **Macro-Average RMSE Reduction:** `+26.28%` (Random Forest beats Seasonal Naive on MAE and RMSE across all 8 categories).

### 2. Rolling-Origin 30-Day Recursive Backtest (`41` weekly origins, `2018-12-01` to `2019-09-07`)
- **Random Forest Macro-Average (All 1–30 days):** MAE `3.3579`, RMSE `4.5416`, sMAPE `66.80%` (`9,840` evaluated predictions)
- **Seasonal Naive Macro-Average (All 1–30 days):** MAE `4.6450`, RMSE `6.2825`, sMAPE `77.80%` (`9,840` evaluated predictions)
- **N05C Intermittent-Demand Exception:** On `N05C` (`67.90%` zero-sales days), Random Forest achieves lower MAE (`0.8268` vs `1.0821`) and RMSE (`1.1430` vs `1.6308`), **but Seasonal Naive achieves lower sMAPE (`108.65%` vs `159.27%`)** because `lag_7 == 0` produces exact `0.0` forecasts (`0%` sMAPE on zero-actual days) whereas tree-ensemble conditional means incur `200%` sMAPE penalties whenever actual sales are `0.0`.

See [docs/results.md](docs/results.md) for full category-wise and horizon-band tables.

---

## Dataset

- **Dataset:** [Pharma sales data](https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data) by Milan Zdravković (Kaggle)
- **Period:** `2014-01-02` to `2019-10-08` (`2,106` consecutive daily observations; `127,595.5` cumulative POS units across all categories)
- **Categories (8 ATC codes):** `M01AB`, `M01AE`, `N02BA`, `N02BE`, `N05B`, `N05C`, `R03`, `R06`
- **Selected Granularity:** Daily (`salesdaily.csv`), matching the 30-day forecasting horizon and lag/calendar feature structure.
- **License:** Creative Commons Attribution-NonCommercial 4.0 International (**CC BY-NC 4.0**). Raw CSVs are excluded from version control (`.gitignore`) and must be downloaded directly from Kaggle.
- **Attribution Notice:** Public pharmacy point-of-sale data; not MSD internal data and not representative of current real-world pharmaceutical demand.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Data<br/>(data/raw/salesdaily.csv)"] --> B["Data Validation & Preprocessing<br/>(src/data_loader.py, src/preprocessing.py)"]
    B --> C["Exploratory Data Analysis<br/>(notebooks/exploratory_analysis.ipynb)"]
    B --> D["Temporal Feature Engineering<br/>(src/feature_engineering.py)"]
    D --> E["Seasonal Naive & Random Forest Models<br/>(src/train.py, src/evaluate.py)"]
    E --> F["Recursive 30-Day Forecasting<br/>(src/forecast.py)"]
    E --> G["Rolling-Origin Backtesting<br/>(src/backtesting.py)"]
    F --> H["Streamlit Dashboard<br/>(dashboard/app.py)"]
    G --> H
    B --> H
```

Further details: [docs/architecture.md](docs/architecture.md).

---

## Methodology

- **Data Cleaning & Completeness:** Preserves original columns and units, enforces chronological ordering, retains outliers and zero-sales days without fabricating missing values as zero. Cross-verification with `saleshourly.csv` confirms `Hour == 276` ($\sum_{h=0}^{23} h$) denotes a complete 24-hour day; `2019-10-08` (`Hour = 190`) is a partial day, so `2019-10-07` (`Hour = 276`) is used as the primary dashboard forecast origin (`2019-10-08` to `2019-11-06`), while `outputs/forecast_30_days.csv` retains the original `2019-10-08` origin separately.
- **Category-Specific Feature Engineering:** Computes `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7` (with `shift(1)`), `rolling_mean_28` (with `shift(1)`), `day_of_week`, `day_of_month`, `month`, and `is_weekend` independently per category (`16,624` total rows after dropping the first 28 initialization days).
- **Chronological Splitting & Validation Tuning:** Each category uses earliest 70% Train (`2014-01-30`–`2018-01-22`), middle 15% Validation (`2018-01-23`–`2018-11-30`), and latest 15% Test (`2018-12-01`–`2019-10-08`). Validation RMSE selects hyperparameters before refitting on `Train + Validation`.
- **Recursive Forecasting & Backtesting:** Predictions are clipped at `0.0` and fed back sequentially into the history buffer without peeking at future actuals. One-step-ahead test evaluation (realized lags up to `t-1`) is strictly separated from multi-step rolling-origin recursive backtesting (`41` origins × `30` days).

Further details: [docs/methodology.md](docs/methodology.md).

---

## Results and Insights

- **Category Demand Variation:** `N02BE` accounts for `63,005.40` cumulative units (`49.38%` of total volume), whereas `N05C` accounts for `1,249.96` units with `67.90%` zero-sales days (`CV = 1.84`).
- **Predictive Features (Non-Causal):** `rolling_mean_28` (`0.2303` mean Gini) and `rolling_mean_7` (`0.2036` mean Gini; `+0.0472` mean validation permutation score) carry the strongest predictive signal, supplemented by calendar seasonality (`month`, `day_of_week`).
- **Recursive Error Growth:** Across horizons `1–30`, Random Forest macro-average MAE rises gradually from `3.2781` (days `1–7`) to `3.4388` (days `22–30`), while Seasonal Naive rises from `4.4041` to `4.8789`.
- **Metric Selection Matters:** On sparse/intermittent series (`N05C`), absolute-error metrics (`MAE`, `RMSE`) and symmetric percentage error (`sMAPE`) disagree on model ranking.

---

## Project Structure

```text
PharmaCast/
├── dashboard/
│   ├── __init__.py
│   ├── app.py
│   ├── charts.py
│   ├── data_utils.py
│   └── README.md
├── data/
│   ├── raw/                  # Place Kaggle CSVs here (ignored in git)
│   └── processed/            # Cleaned & engineered CSVs
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   └── results.md
├── models/                   # Persisted Random Forest .joblib models & model_metadata.json
├── notebooks/
│   └── exploratory_analysis.ipynb
├── outputs/                  # Metrics, backtest results, forecasts, and plots/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── forecast.py
│   └── backtesting.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_features.py
│   ├── test_training.py
│   ├── test_forecasting.py
│   ├── test_backtesting.py
│   └── test_dashboard.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation and Setup

Tested on **Python 3.13.5** (Windows PowerShell):

```powershell
git clone <repository-url>
cd PharmaCast
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dataset Setup (Required)
Raw Kaggle CSVs are not committed to respect CC BY-NC 4.0 redistribution terms:
1. Download the dataset from https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data.
2. Extract the CSV files (`salesdaily.csv`, `saleshourly.csv`, `salesweekly.csv`, `salesmonthly.csv`) into `data/raw/`.

---

## Running the Project

### 1. Run the End-to-End Pipeline (if artifacts are not yet generated)
```powershell
python -m src.preprocessing
python -m src.feature_engineering
python -m src.evaluate
python -m src.forecast
python -m src.backtesting
python -c "from src.forecast import generate_30_day_forecasts; generate_30_day_forecasts(output_csv_path='outputs/forecast_30_days_complete_origin.csv', plots_dir=None, end_date='2019-10-07')"
```

### 2. Launch the Streamlit Dashboard
Requires precomputed outputs in `data/processed/` and `outputs/`:

```powershell
python -m streamlit run dashboard/app.py
```

---

## Testing

Run the full automated test suite:

```powershell
python -m pytest tests/ -v
```

Current status: **35 passed** across preprocessing, feature engineering, training/evaluation, recursive forecasting, rolling-origin backtesting, and Streamlit dashboard smoke tests.

---

## Limitations and Future Improvements

### Current Limitations
- **Historical scope:** Covers `2014–2019` public pharmacy POS data only; does not reflect current pharmaceutical demand.
- **Point forecasts only:** Recursive Random Forest outputs deterministic conditional means without prediction intervals.
- **No operational inventory inputs:** Lacks stock-on-hand, supplier lead times, reorder points, and batch constraints.
- **Intermittent demand sensitivity:** Standard squared/absolute-loss trees produce non-zero fractional expectations on zero-heavy categories like `N05C`.

### Future Improvements
- Conformal or quantile prediction intervals for multi-step uncertainty quantification.
- Specialized intermittent-demand (Croston/SBA/Zero-Inflated) and gradient-boosted or probabilistic global time-series models.
- External covariates (holidays, flu/allergy incidence proxies, promotions).
- Integration with real lead-time and service-level optimization when operational inventory data is available.
- Automated drift monitoring and scheduled retraining pipelines.
