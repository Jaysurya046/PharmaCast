# PharmaCast Dashboard

Interactive Streamlit analytics and forecasting dashboard for the PharmaCast project.

## Structure

- `dashboard/app.py`: Main Streamlit application with sidebar navigation and 7 analytical pages.
- `dashboard/data_utils.py`: Pure Python/Pandas data loading, validation, filtering, aggregation, and KPI calculation utilities (decoupled from Streamlit for testability).
- `dashboard/charts.py`: Reusable Plotly visualization builders with consistent formatting and tooltips.

## Pages

1. **Overview**: Dynamic KPIs, combined daily sales trend, category totals, box plots, monthly demand, and data-derived insights.
2. **Exploratory Data Analysis**: Multi-category time series, monthly seasonality, day-of-week patterns, distributions, outlier inspection, zero-sales frequency, and pairwise correlations.
3. **Demand Trends**: Daily/Weekly/Monthly aggregation, 7-day & 28-day rolling averages, and year-over-year comparisons.
4. **Model Performance**: Phase 3 rolling one-step-ahead test evaluation, Phase 4 recursive 30-day backtesting comparison (highlighting the `N05C` sMAPE exception), and feature importance.
5. **Forecast Explorer**: Interactive 7/14/30-day forecast viewer using the verified last complete day (`2019-10-07`) as the primary origin, with CSV export.
6. **Backtesting & Reliability**: Rolling-origin (41 origins) horizon error curves (days 1–30), banded metrics, and recursive uncertainty discussion.
7. **Data Quality**: Missing values, duplicates, negative checks, boundary partial days, IQR outlier counts, and dataset attribution (Milan Zdravković, Kaggle, CC BY-NC 4.0).

## Run Locally

From the project root (`PharmaCast/`):

```bash
streamlit run dashboard/app.py
```

## Notes

- The dashboard reads precomputed CSV outputs from `data/processed/` and `outputs/` without retraining models or running the pipeline on startup.
- Forecast outputs are historical dataset-based estimates (`2014–2019` public pharmacy POS data), not current pharmaceutical demand or validated inventory replenishment advice.
