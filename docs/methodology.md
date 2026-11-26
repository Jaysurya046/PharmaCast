# PharmaCast Methodology

## 1. Completeness Verification (`Hour == 276`)

Cross-referencing `data/raw/salesdaily.csv` against `data/raw/saleshourly.csv` across all 2,106 calendar days confirms that the daily `Hour` column equals the sum of hourly indices (`0` through `23`) observed on that date:

- Complete 24-hour day (`hours 0..23`): $\sum_{h=0}^{23} h = 276$.
- `2014-01-02`: 16 recorded hours (`8..23`), `Hour = 248`.
- `2019-10-08`: 20 recorded hours (`0..19`), `Hour = 190`.

All other 2,104 days (`2014-01-03` through `2019-10-07`) have `Hour = 276`. Accordingly:
- `outputs/forecast_30_days.csv` retains the original end-of-file origin (`2019-10-08`, forecasting `2019-10-09` to `2019-11-07`).
- `outputs/forecast_30_days_complete_origin.csv` uses the last verified complete day (`2019-10-07`, forecasting `2019-10-08` to `2019-11-06`) as the primary dashboard forecast origin.

## 2. Feature Engineering & Leakage Controls

Ten features are constructed independently for each of the eight ATC categories:
- **Lags:** `lag_1`, `lag_7`, `lag_14`, `lag_28`
- **Rolling means (strictly past via `shift(1)`):** `rolling_mean_7`, `rolling_mean_28`
- **Calendar features:** `day_of_week` (0–6), `day_of_month` (1–31), `month` (1–12), `is_weekend` (0/1)

Dropping the initial 28 rows required to populate `lag_28` and `rolling_mean_28` yields `2,078` modeling observations per category (`16,624` total rows in `data/processed/features_dataset.csv`). Both training (`create_category_features`) and recursive inference (`build_next_step_features`) share the exact feature definition and ordering.

## 3. Chronological Splitting & Training

Each category is split chronologically (no shuffling):
- **Train (70%):** `2014-01-30` to `2018-01-22` (`1,454` rows/category)
- **Validation (15%):** `2018-01-23` to `2018-11-30` (`312` rows/category)
- **Test (15%):** `2018-12-01` to `2019-10-08` (`312` rows/category)

Three lightweight `RandomForestRegressor` configurations (`n_estimators=200, min_samples_split=5, random_state=42` with `max_depth` in `{8, 12, 16}` and `min_samples_leaf` in `{2, 4}`) are evaluated on Validation RMSE only. Selected configs are refitted on `Train + Validation` before scoring the untouched `Test` split.

## 4. One-Step-Ahead vs. Recursive Multi-Step Evaluation

- **Phase 3 (One-Step-Ahead Test Evaluation):** At each test date $t$, lag features use realized actual sales up to $t-1$. This measures short-term next-day predictive accuracy.
- **Phase 4 (Rolling-Origin 30-Day Recursive Backtest):** Across `41` weekly origins (`2018-12-01` to `2019-09-07`), only historical sales $\le$ origin are visible. For horizons $h = 1 \dots 30$, each day's clipped prediction (`max(0.0, y_hat)`) is appended to the history buffer to compute features for $h + 1$. Seasonal Naive uses `value(t - 7)`, referencing history for days `1–7` and recursive predictions for days `8–30`.

## 5. Evaluation Metrics

- **MAE** and **RMSE** measure absolute error in original sales units.
- **Safe sMAPE:** $\frac{1}{n} \sum \frac{200 |y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$, with $(y_i = 0, \hat{y}_i = 0)$ defined to contribute `0.0` so zero-sales days never trigger division-by-zero errors.
- **Macro-Average:** Computed as the unweighted mean across the 8 category metrics so high-volume categories (such as `N02BE`) do not mask errors on lower-volume categories.
