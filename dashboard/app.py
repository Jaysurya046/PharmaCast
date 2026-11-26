"""PharmaCast Interactive Analytics & Forecasting Streamlit Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.charts import (
    plot_backtest_horizon_curve,
    plot_calendar_seasonality,
    plot_category_distribution_box,
    plot_correlation_heatmap,
    plot_cumulative_by_category,
    plot_distribution_histogram,
    plot_feature_importance_bars,
    plot_forecast_explorer,
    plot_metric_comparison_bar,
    plot_monthly_historical_sales,
    plot_multi_category_timeseries,
    plot_rolling_averages,
    plot_total_daily_trend,
    plot_weekday_pattern,
    plot_yoy_monthly_comparison,
)
from dashboard.data_utils import (
    ATC_CATEGORIES,
    DashboardPaths,
    aggregate_demand,
    compute_overview_kpis,
    compute_rolling_averages,
    filter_daily_by_date,
    filter_forecast_data,
    get_last_complete_day,
    load_csv_safe,
    load_daily_sales,
)

PATHS = DashboardPaths()

PAGES = [
    "Overview",
    "Exploratory Data Analysis",
    "Demand Trends",
    "Model Performance",
    "Forecast Explorer",
    "Backtesting & Reliability",
    "Data Quality",
]


@st.cache_data(show_spinner=False)
def _cached_daily_sales(path_str: str) -> pd.DataFrame:
    return load_daily_sales(path_str)


@st.cache_data(show_spinner=False)
def _cached_csv(path_str: str, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return load_csv_safe(path_str, parse_dates=parse_dates)


def _load_required_data() -> dict[str, pd.DataFrame]:
    """Load precomputed pipeline outputs with friendly error messages if missing."""
    data: dict[str, pd.DataFrame] = {}
    data["daily"] = _cached_daily_sales(str(PATHS.daily_sales))
    data["quality"] = _cached_csv(str(PATHS.data_quality_report))
    data["model_comparison"] = _cached_csv(str(PATHS.model_comparison))
    data["model_metrics"] = _cached_csv(str(PATHS.model_metrics))
    data["feature_importance"] = _cached_csv(str(PATHS.feature_importance))
    data["backtest_summary"] = _cached_csv(str(PATHS.backtest_summary))
    data["backtest_horizon"] = _cached_csv(str(PATHS.backtest_metrics_by_horizon))

    if PATHS.forecast_complete.exists():
        data["forecast_primary"] = _cached_csv(
            str(PATHS.forecast_complete), parse_dates=("date", "forecast_origin")
        )
        data["primary_origin_is_complete"] = True
    else:
        data["forecast_primary"] = _cached_csv(
            str(PATHS.forecast_original), parse_dates=("date", "forecast_origin")
        )
        data["primary_origin_is_complete"] = False

    if PATHS.forecast_original.exists():
        data["forecast_original"] = _cached_csv(
            str(PATHS.forecast_original), parse_dates=("date", "forecast_origin")
        )
    return data


def _render_overview(data: dict[str, pd.DataFrame]) -> None:
    st.header("Executive Overview")
    st.caption(
        "Historical pharmacy POS demand analytics and multi-step forecasting summary "
        "(educational prototype based on public 2014–2019 data)."
    )

    daily = data["daily"]
    bt_summary = data["backtest_summary"]
    kpis = compute_overview_kpis(daily, bt_summary)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Historical Sales", f"{kpis['total_sales']:,.1f}")
    c2.metric("ATC Categories", f"{kpis['num_categories']}")
    c3.metric(
        "Historical Date Range",
        f"{kpis['min_date'].strftime('%Y-%m-%d')} → {kpis['max_date'].strftime('%Y-%m-%d')}",
    )
    c4.metric("Daily Observations", f"{kpis['total_observations']:,}")
    c5.metric("Best Model (Macro MAE)", kpis["best_model_macro_mae"])
    c6.metric(
        "Backtest Macro MAE (30d)",
        f"{kpis['best_macro_mae_value']:.3f}" if kpis["best_macro_mae_value"] is not None else "N/A",
    )

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(plot_total_daily_trend(daily), width="stretch")
    with col_b:
        st.plotly_chart(plot_cumulative_by_category(daily), width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(plot_category_distribution_box(daily), width="stretch")
    with col_d:
        st.plotly_chart(plot_monthly_historical_sales(daily), width="stretch")

    st.subheader("Key Data-Derived Insights")
    weekend_relation = (
        "higher" if kpis["weekend_mean_total"] > kpis["weekday_mean_total"] else "lower"
    )
    insights = [
        f"**Highest cumulative-demand category:** `{kpis['highest_category']}` "
        f"({kpis['highest_category_total']:,.2f} total units).",
        f"**Lowest cumulative-demand category:** `{kpis['lowest_category']}` "
        f"({kpis['lowest_category_total']:,.2f} total units).",
        f"**Most volatile category:** `{kpis['most_volatile_category']}` "
        f"(Coefficient of Variation = `{kpis['most_volatile_cv']:.2f}`).",
        f"**Weekend vs. weekday demand:** Combined mean daily demand is {weekend_relation} on weekends "
        f"(`{kpis['weekend_mean_total']:.2f}`) than on weekdays (`{kpis['weekday_mean_total']:.2f}`).",
        f"**Strongest seasonal swing:** `{kpis['strongest_seasonal_category']}` peaks in calendar month "
        f"`{kpis['strongest_seasonal_month']}` (mean `{kpis['strongest_seasonal_peak_mean']:.2f}`/day, "
        f"`{kpis['strongest_seasonal_ratio']:.2f}x` its overall daily mean).",
    ]
    for item in insights:
        st.markdown(f"- {item}")


def _render_eda(
    data: dict[str, pd.DataFrame],
    default_cat: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> None:
    st.header("Exploratory Data Analysis")
    daily = filter_daily_by_date(data["daily"], start_date, end_date)
    if daily.empty:
        st.warning("No observations fall within the selected date range.")
        return

    selected_cats = st.multiselect(
        "Select ATC Categories to Compare",
        options=list(ATC_CATEGORIES),
        default=[default_cat],
    )
    if not selected_cats:
        st.warning("Select at least one ATC category to render exploratory charts.")
        return

    st.plotly_chart(
        plot_multi_category_timeseries(
            daily[["date"] + selected_cats],
            selected_cats,
            title="Daily Sales Time Series (Selected ATC Categories)",
        ),
        width="stretch",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_calendar_seasonality(daily, selected_cats), width="stretch")
    with c2:
        st.plotly_chart(plot_weekday_pattern(daily, selected_cats), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_distribution_histogram(daily, selected_cats), width="stretch")
    with c4:
        st.plotly_chart(plot_category_distribution_box(daily, selected_cats), width="stretch")

    # Zero-sales frequency across all 8 categories and correlation heatmap
    c5, c6 = st.columns(2)
    with c5:
        zero_df = pd.DataFrame(
            {
                "category": list(ATC_CATEGORIES),
                "zero_pct": [round(float((daily[c] == 0).mean() * 100), 2) for c in ATC_CATEGORIES],
            }
        ).sort_values("zero_pct", ascending=False)
        fig_zero = px.bar(
            zero_df,
            x="category",
            y="zero_pct",
            text_auto=".1f",
            title="Zero-Sales Day Frequency by Category (%)",
            labels={"category": "ATC Category", "zero_pct": "Zero-Sales Days (%)"},
            template="plotly_white",
            height=480,
        )
        st.plotly_chart(fig_zero, width="stretch")
    with c6:
        st.plotly_chart(plot_correlation_heatmap(daily), width="stretch")

    # Concise interpretation of primary selected category
    focus_cat = selected_cats[0]
    s = daily[focus_cat]
    month_means = daily.assign(m=daily["date"].dt.month).groupby("m")[focus_cat].mean()
    st.subheader(f"Interpretation: {focus_cat}")
    st.markdown(
        f"Across `{len(daily):,}` days (`{daily['date'].min().strftime('%Y-%m-%d')}` to "
        f"`{daily['date'].max().strftime('%Y-%m-%d')}`), `{focus_cat}` averages `{s.mean():.2f}` units/day "
        f"(median `{s.median():.2f}`, std `{s.std():.2f}`, max `{s.max():.2f}`). "
        f"`{(s == 0).sum()}` days (`{(s == 0).mean() * 100:.1f}%`) recorded zero sales, "
        f"and average daily demand peaks in calendar month `{int(month_means.idxmax())}` "
        f"(`{month_means.max():.2f}` units/day)."
    )


def _render_demand_trends(
    data: dict[str, pd.DataFrame],
    default_cat: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> None:
    st.header("Demand Trends & Seasonality")
    daily = filter_daily_by_date(data["daily"], start_date, end_date)
    if daily.empty:
        st.warning("No observations fall within the selected date range.")
        return

    c_freq, c_cats = st.columns([1, 3])
    with c_freq:
        freq = st.radio("Aggregation Level", ["Daily", "Weekly", "Monthly"], horizontal=True)
    with c_cats:
        selected_cats = st.multiselect(
            "Categories for Aggregated Trend",
            options=list(ATC_CATEGORIES),
            default=[default_cat, "M01AB", "R03"] if default_cat != "M01AB" else ["M01AB", "N02BE", "R03"],
        )

    if not selected_cats:
        st.warning("Please select at least one ATC category.")
        return

    agg_df = aggregate_demand(daily, categories=selected_cats, freq=freq)
    st.plotly_chart(
        plot_multi_category_timeseries(
            agg_df,
            selected_cats,
            title=f"{freq} Aggregated Sales Trend",
            y_label=f"{freq} Sales Quantity",
        ),
        width="stretch",
    )

    st.subheader(f"Rolling Averages & Year-over-Year Profile: {default_cat}")
    c1, c2 = st.columns(2)
    with c1:
        rolling_df = compute_rolling_averages(daily, default_cat, windows=(7, 28))
        st.plotly_chart(plot_rolling_averages(rolling_df, default_cat), width="stretch")
    with c2:
        st.plotly_chart(plot_yoy_monthly_comparison(daily, default_cat), width="stretch")
    st.caption(
        "Note: 2019 includes observations only through 2019-10-08, so October 2019 is an incomplete month."
    )

    st.plotly_chart(
        plot_calendar_seasonality(daily, list(ATC_CATEGORIES), title="Calendar-Month Seasonality Across All Categories"),
        width="stretch",
    )


def _render_model_performance(data: dict[str, pd.DataFrame], default_cat: str) -> None:
    st.header("Model Performance & Feature Importance")

    # Section A: Phase 3 one-step-ahead test evaluation
    st.subheader("Phase 3: Rolling One-Step-Ahead Test Evaluation (2018-12-01 to 2019-10-08)")
    st.caption(
        "This evaluation uses realized lag values up to t-1 for each test day t (one-step-ahead). "
        "Multi-step 30-day recursive evaluation is shown separately below."
    )
    comp_df = data["model_comparison"]
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_metric_comparison_bar(
                comp_df,
                "random_forest_mae",
                "seasonal_naive_mae",
                "One-Step-Ahead Test MAE by Category",
                "MAE",
            ),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            plot_metric_comparison_bar(
                comp_df,
                "random_forest_rmse",
                "seasonal_naive_rmse",
                "One-Step-Ahead Test RMSE by Category",
                "RMSE",
            ),
            width="stretch",
        )

    st.divider()

    # Section B: Phase 4 recursive 30-day backtesting
    st.subheader("Phase 4: Recursive 30-Day Backtesting (41 Rolling Origins)")
    bt_summary = data["backtest_summary"]
    bt_all = bt_summary.loc[bt_summary["horizon_band"] == "All (1-30)"].copy()
    macro_rf = bt_all.loc[(bt_all["category"] == "MACRO_AVERAGE") & (bt_all["model"] == "Random Forest")].iloc[0]
    macro_sn = bt_all.loc[(bt_all["category"] == "MACRO_AVERAGE") & (bt_all["model"] == "Seasonal Naive")].iloc[0]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("RF Macro MAE", f"{macro_rf['MAE']:.4f}")
    m2.metric("SN Macro MAE", f"{macro_sn['MAE']:.4f}")
    m3.metric("RF Macro RMSE", f"{macro_rf['RMSE']:.4f}")
    m4.metric("SN Macro RMSE", f"{macro_sn['RMSE']:.4f}")
    m5.metric("RF Macro sMAPE", f"{macro_rf['sMAPE']:.2f}%")
    m6.metric("SN Macro sMAPE", f"{macro_sn['sMAPE']:.2f}%")

    bt_pivot = bt_all.pivot(index="category", columns="model", values=["MAE", "RMSE", "sMAPE"])
    bt_flat = pd.DataFrame(
        {
            "category": bt_pivot.index,
            "random_forest_mae": bt_pivot[("MAE", "Random Forest")].values,
            "seasonal_naive_mae": bt_pivot[("MAE", "Seasonal Naive")].values,
            "random_forest_rmse": bt_pivot[("RMSE", "Random Forest")].values,
            "seasonal_naive_rmse": bt_pivot[("RMSE", "Seasonal Naive")].values,
            "random_forest_smape": bt_pivot[("sMAPE", "Random Forest")].values,
            "seasonal_naive_smape": bt_pivot[("sMAPE", "Seasonal Naive")].values,
        }
    )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_metric_comparison_bar(
                bt_flat,
                "random_forest_mae",
                "seasonal_naive_mae",
                "30-Day Recursive Backtest MAE by Category",
                "MAE",
            ),
            width="stretch",
        )
    with c4:
        st.plotly_chart(
            plot_metric_comparison_bar(
                bt_flat,
                "random_forest_smape",
                "seasonal_naive_smape",
                "30-Day Recursive Backtest sMAPE (%) by Category",
                "sMAPE (%)",
            ),
            width="stretch",
        )

    st.dataframe(bt_flat.round(4), width="stretch", hide_index=True)

    st.info(
        "**N05C sMAPE Exception:** `N05C` has a high proportion of zero-sales observations (67.90% of days). "
        "Percentage-based metrics like sMAPE can behave differently from absolute-error metrics on intermittent demand: "
        "Random Forest achieves lower MAE and RMSE on `N05C`, while Seasonal Naive achieves lower sMAPE because it more "
        "frequently outputs exact `0.0` predictions when `lag_7 == 0`."
    )

    st.divider()

    # Section C: Feature Importance
    st.subheader(f"Feature Importance — {default_cat}")
    st.caption(
        "Feature importance reflects predictive association inside the Random Forest splits and held-out "
        "validation permutations; it is NOT causal evidence."
    )
    imp_df = data["feature_importance"]
    st.plotly_chart(plot_feature_importance_bars(imp_df, default_cat), width="stretch")
    st.dataframe(
        imp_df.loc[imp_df["category"] == default_cat].reset_index(drop=True),
        width="stretch",
        hide_index=True,
    )


def _render_forecast_explorer(data: dict[str, pd.DataFrame], default_cat: str) -> None:
    st.header("Forecast Explorer")
    daily = data["daily"]
    last_complete = get_last_complete_day(daily)

    if data["primary_origin_is_complete"] and last_complete is not None:
        st.success(
            f"Using verified last complete day **{last_complete.strftime('%Y-%m-%d')}** (`Hour = 276`) "
            "as the primary forecast origin (forecast window: `2019-10-08` to `2019-11-06`). "
            "Partial final day `2019-10-08` (`Hour = 190`) is excluded from the primary forecast origin."
        )
    else:
        st.warning(
            "Complete-origin forecast artifact not found; displaying original forecast from `2019-10-08` "
            "(partial final day `Hour = 190`)."
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cat = st.selectbox(
            "ATC Category",
            options=list(ATC_CATEGORIES),
            index=list(ATC_CATEGORIES).index(default_cat),
        )
    with c2:
        model_choice = st.selectbox("Forecast Model", options=["Random Forest", "Seasonal Naive"])
    with c3:
        horizon = st.selectbox("Forecast Horizon (Days)", options=[7, 14, 30], index=2)
    with c4:
        origin_options = ["Primary: 2019-10-07 (Last Complete Day)"]
        if "forecast_original" in data and data["primary_origin_is_complete"]:
            origin_options.append("Original: 2019-10-08 (Partial Final Day)")
        origin_choice = st.selectbox("Forecast Origin", options=origin_options)

    active_forecast_df = (
        data["forecast_original"]
        if origin_choice.startswith("Original") and "forecast_original" in data
        else data["forecast_primary"]
    )
    other_model = "Seasonal Naive" if model_choice == "Random Forest" else "Random Forest"

    fc_subset, fc_summary = filter_forecast_data(active_forecast_df, cat, model_choice, horizon=horizon)
    comp_subset, _ = filter_forecast_data(active_forecast_df, cat, other_model, horizon=horizon)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Total Predicted ({horizon}d)", f"{fc_summary['total_predicted_demand']:,.2f}")
    k2.metric("Average Predicted / Day", f"{fc_summary['average_daily_demand']:.2f}")
    k3.metric("Max Predicted Day", f"{fc_summary['max_demand_value']:.2f}", fc_summary["max_demand_date"])
    k4.metric("Min Predicted Day", f"{fc_summary['min_demand_value']:.2f}", fc_summary["min_demand_date"])

    hist_rolling = compute_rolling_averages(daily, cat, windows=(7, 28))
    show_comp = st.checkbox(f"Overlay {other_model} comparison", value=True)
    st.plotly_chart(
        plot_forecast_explorer(
            hist_rolling,
            fc_subset,
            category=cat,
            selected_model=model_choice,
            comparison_subset=comp_subset if show_comp else None,
        ),
        width="stretch",
    )

    display_table = fc_subset[["date", "forecast_horizon", "predicted_sales", "model", "category"]].copy()
    display_table["date"] = display_table["date"].dt.strftime("%Y-%m-%d")
    display_table["predicted_sales"] = display_table["predicted_sales"].round(4)

    st.download_button(
        label="Download Selected Forecast (CSV)",
        data=display_table.to_csv(index=False).encode("utf-8"),
        file_name=f"pharmacast_{cat}_{model_choice.lower().replace(' ', '_')}_{horizon}d.csv",
        mime="text/csv",
    )
    st.dataframe(display_table, width="stretch", hide_index=True)

    st.caption(
        "**Important Disclaimer:** These values are deterministic recursive model estimates based on historical "
        "2014–2019 public POS data—they are NOT actual sales, guaranteed demand, or current real-world demand. "
        "No inventory replenishment quantity is recommended because the dataset lacks stock-on-hand, lead time, "
        "and supplier constraint data."
    )


def _render_backtesting(data: dict[str, pd.DataFrame], default_cat: str) -> None:
    st.header("Backtesting & Forecast Reliability")
    bt_summary = data["backtest_summary"]
    bt_horizon = data["backtest_horizon"]

    macro_all = bt_summary.loc[
        (bt_summary["category"] == "MACRO_AVERAGE") & (bt_summary["horizon_band"] == "All (1-30)")
    ]
    n_preds_per_model = int(macro_all["n_predictions"].iloc[0])
    n_origins = int(n_preds_per_model // (len(ATC_CATEGORIES) * 30))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rolling Origins", f"{n_origins}")
    k2.metric("Forecast Horizon", "30 days")
    k3.metric("Total Evaluated Rows", f"{n_preds_per_model * 2:,}")
    rf_macro = macro_all.loc[macro_all["model"] == "Random Forest"].iloc[0]
    k4.metric("RF Macro RMSE (All 30d)", f"{rf_macro['RMSE']:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        cat_filter = st.selectbox(
            "Category Scope",
            options=["MACRO_AVERAGE"] + list(ATC_CATEGORIES),
            index=0,
        )
    with c2:
        metric_choice = st.radio("Error Metric", options=["MAE", "RMSE", "sMAPE"], horizontal=True)

    st.plotly_chart(
        plot_backtest_horizon_curve(bt_horizon, category=cat_filter, metric=metric_choice),
        width="stretch",
    )

    st.subheader(f"Horizon-Band Comparison ({cat_filter})")
    band_order = ["1-7", "8-14", "15-21", "22-30", "All (1-30)"]
    band_table = bt_summary.loc[bt_summary["category"] == cat_filter].copy()
    band_table["horizon_band"] = pd.Categorical(
        band_table["horizon_band"], categories=band_order, ordered=True
    )
    band_table = band_table.sort_values(["horizon_band", "model"])
    st.dataframe(band_table, width="stretch", hide_index=True)

    st.subheader(f"Category-Level All-30-Day Backtest Summary (Selected: {default_cat})")
    cat_table = bt_summary.loc[
        (bt_summary["horizon_band"] == "All (1-30)") & (bt_summary["category"] != "MACRO_AVERAGE")
    ].sort_values(["category", "model"])
    st.dataframe(cat_table, width="stretch", hide_index=True)

    st.info(
        "**Why Longer Horizons Are Less Certain:** In recursive multi-step forecasting, prediction errors from early "
        "days feed back into `lag_1`, `lag_7`, `lag_14`, `lag_28`, and rolling averages for later days. As a result, "
        "errors generally accumulate over horizons 1–30 and point forecasts regress toward conditional seasonal averages. "
        "Historical rolling-origin backtest error measures past reliability and does not guarantee future forecast accuracy."
    )


def _render_data_quality(data: dict[str, pd.DataFrame]) -> None:
    st.header("Data Quality & Dataset Attribution")
    daily = data["daily"]
    quality = data["quality"]

    partial_days = daily.loc[daily["Hour"] != 276, ["date", "Hour", "Weekday Name"]]
    total_missing = int(quality["missing_count"].sum())
    total_negatives = int(quality["negative_count"].sum())
    total_dups = int(quality["duplicate_date_count"].max())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Dimensions", f"{daily.shape[0]:,} × {daily.shape[1]}")
    k2.metric("Missing Values", f"{total_missing}")
    k3.metric("Duplicate Dates", f"{total_dups}")
    k4.metric("Negative Values", f"{total_negatives}")
    k5.metric("Boundary Partial Days", f"{len(partial_days)}")
    k6.metric("Date Range", f"{daily['date'].min().strftime('%Y-%m-%d')} → {daily['date'].max().strftime('%Y-%m-%d')}")

    st.subheader("Per-Category Data Quality Summary")
    st.dataframe(quality, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_z = px.bar(
            quality.sort_values("zero_pct", ascending=False),
            x="category",
            y="zero_pct",
            text_auto=".1f",
            title="Zero-Sales Percentage by ATC Category",
            labels={"category": "ATC Category", "zero_pct": "Zero-Sales Days (%)"},
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig_z, width="stretch")
    with c2:
        fig_o = px.bar(
            quality.sort_values("iqr_outlier_count", ascending=False),
            x="category",
            y="iqr_outlier_count",
            text_auto=True,
            title="IQR Outlier Observations Retained per Category",
            labels={"category": "ATC Category", "iqr_outlier_count": "Outlier Count"},
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig_o, width="stretch")

    if not partial_days.empty:
        st.subheader("Boundary Partial Days (`Hour != 276`)")
        st.dataframe(partial_days, width="stretch", hide_index=True)

    st.subheader("Dataset Information & Scope")
    st.markdown(
        """
- **Dataset:** Pharma Sales (`milanzdravkovic/pharma-sales-data`)
- **Source:** Milan Zdravković, Kaggle
- **Dataset period:** 2014–2019 (`2014-01-02` to `2019-10-08`)
- **License:** CC BY-NC 4.0
- **Data provenance:** Public pharmacy point-of-sale (POS) data aggregated into eight ATC codes (`M01AB`, `M01AE`, `N02BA`, `N02BE`, `N05B`, `N05C`, `R03`, `R06`).
- **Disclaimers:** It is **not** MSD internal data, and it **does not** represent current real-world pharmaceutical demand. Category codes are displayed directly without unverified drug-name claims.
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="PharmaCast Analytics",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        data = _load_required_data()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Dashboard data loading error: {exc}")
        st.stop()

    daily = data["daily"]
    min_d = daily["date"].min().date()
    max_d = daily["date"].max().date()

    with st.sidebar:
        st.title("PharmaCast")
        st.caption("Pharmaceutical Demand Forecasting & Analytics")
        st.divider()

        page = st.radio("Navigation", PAGES, index=0)
        default_cat = st.selectbox(
            "Default ATC Category",
            options=list(ATC_CATEGORIES),
            index=list(ATC_CATEGORIES).index("N02BE"),
        )
        date_range = st.date_input(
            "Historical Date Range (EDA & Trends)",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        else:
            start_dt, end_dt = pd.Timestamp(min_d), pd.Timestamp(max_d)

        st.divider()
        primary_origin = pd.Timestamp(data["forecast_primary"]["forecast_origin"].iloc[0]).strftime("%Y-%m-%d")
        st.caption(
            f"**Historical Data:** {min_d} to {max_d}\n\n"
            f"**Primary Forecast Origin:** {primary_origin}\n\n"
            "*Educational prototype — historical dataset-based forecasts only.*"
        )

    if page == "Overview":
        _render_overview(data)
    elif page == "Exploratory Data Analysis":
        _render_eda(data, default_cat, start_dt, end_dt)
    elif page == "Demand Trends":
        _render_demand_trends(data, default_cat, start_dt, end_dt)
    elif page == "Model Performance":
        _render_model_performance(data, default_cat)
    elif page == "Forecast Explorer":
        _render_forecast_explorer(data, default_cat)
    elif page == "Backtesting & Reliability":
        _render_backtesting(data, default_cat)
    elif page == "Data Quality":
        _render_data_quality(data)


if __name__ == "__main__":
    main()
