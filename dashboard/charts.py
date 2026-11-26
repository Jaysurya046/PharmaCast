"""Reusable Plotly chart builders for the PharmaCast Streamlit dashboard."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.data_utils import ATC_CATEGORIES

PRIMARY_COLOR = "#2563eb"
SECONDARY_COLOR = "#d97706"
NEUTRAL_DARK = "#1f2937"
NEUTRAL_MUTED = "#6b7280"
TEAL_ACCENT = "#0f766e"


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 430) -> go.Figure:
    """Apply consistent typography, spacing, and white template across charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NEUTRAL_DARK)),
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=24, t=56, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def plot_total_daily_trend(daily_df: pd.DataFrame, categories: Sequence[str] = ATC_CATEGORIES) -> go.Figure:
    """Plot combined daily sales across categories with a 30-day moving average."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    df = daily_df[["date"] + valid_cats].sort_values("date").copy()
    df["total_sales"] = df[valid_cats].sum(axis=1)
    df["ma_30"] = df["total_sales"].rolling(30, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["total_sales"],
            mode="lines",
            name="Daily Combined Sales",
            line=dict(color="rgba(37, 99, 235, 0.30)", width=1.1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["ma_30"],
            mode="lines",
            name="30-Day Moving Average",
            line=dict(color=PRIMARY_COLOR, width=2.4),
        )
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Sales Quantity")
    return _apply_clean_layout(fig, "Total Daily Pharmaceutical Sales Across All ATC Categories")


def plot_cumulative_by_category(daily_df: pd.DataFrame, categories: Sequence[str] = ATC_CATEGORIES) -> go.Figure:
    """Plot cumulative historical sales by ATC category."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    totals = (
        daily_df[valid_cats]
        .sum()
        .reset_index()
        .rename(columns={"index": "category", 0: "total_sales"})
        .sort_values("total_sales", ascending=False)
    )
    fig = px.bar(
        totals,
        x="category",
        y="total_sales",
        text_auto=".3s",
        color_discrete_sequence=[PRIMARY_COLOR],
        labels={"category": "ATC Category", "total_sales": "Cumulative Sales Quantity"},
    )
    fig.update_layout(hovermode="closest")
    return _apply_clean_layout(fig, "Cumulative Historical Sales by ATC Category")


def plot_category_distribution_box(
    daily_df: pd.DataFrame,
    categories: Sequence[str] = ATC_CATEGORIES,
    title: str = "Daily Sales Distribution by ATC Category (Outliers Retained)",
) -> go.Figure:
    """Plot box plots of daily sales across categories without hiding outliers."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    long_df = daily_df[["date"] + valid_cats].melt(
        id_vars="date", var_name="category", value_name="sales"
    )
    fig = px.box(
        long_df,
        x="category",
        y="sales",
        color="category",
        labels={"category": "ATC Category", "sales": "Daily Sales Quantity"},
    )
    fig.update_layout(showlegend=False, hovermode="closest")
    return _apply_clean_layout(fig, title)


def plot_monthly_historical_sales(
    daily_df: pd.DataFrame,
    categories: Sequence[str] = ATC_CATEGORIES,
) -> go.Figure:
    """Plot total monthly sales across selected categories."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    monthly = (
        daily_df.assign(month_start=daily_df["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month_start", as_index=False)[valid_cats]
        .sum()
    )
    monthly["total_sales"] = monthly[valid_cats].sum(axis=1)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["month_start"],
            y=monthly["total_sales"],
            name="Monthly Total Sales",
            marker_color=TEAL_ACCENT,
        )
    )
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Monthly Sales Quantity")
    return _apply_clean_layout(fig, "Historical Monthly Sales Volume")


def plot_multi_category_timeseries(
    agg_df: pd.DataFrame,
    categories: Sequence[str],
    title: str,
    y_label: str = "Sales Quantity",
) -> go.Figure:
    """Plot multi-category line series from aggregated demand data."""
    long_df = agg_df.melt(
        id_vars="date",
        value_vars=[c for c in categories if c in agg_df.columns],
        var_name="category",
        value_name="sales",
    )
    fig = px.line(
        long_df,
        x="date",
        y="sales",
        color="category",
        labels={"date": "Date", "sales": y_label, "category": "ATC Category"},
    )
    return _apply_clean_layout(fig, title)


def plot_calendar_seasonality(
    daily_df: pd.DataFrame,
    categories: Sequence[str],
    title: str = "Monthly Seasonality (Mean Daily Sales by Calendar Month)",
) -> go.Figure:
    """Plot mean daily sales across calendar months 1..12."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    monthly = (
        daily_df.assign(month=daily_df["date"].dt.month)
        .groupby("month", as_index=False)[valid_cats]
        .mean()
        .melt(id_vars="month", var_name="category", value_name="mean_sales")
    )
    fig = px.line(
        monthly,
        x="month",
        y="mean_sales",
        color="category",
        markers=True,
        labels={"month": "Calendar Month", "mean_sales": "Mean Daily Sales", "category": "ATC Category"},
    )
    fig.update_xaxes(dtick=1)
    return _apply_clean_layout(fig, title)


def plot_weekday_pattern(daily_df: pd.DataFrame, categories: Sequence[str]) -> go.Figure:
    """Plot mean daily demand by day of week (Monday..Sunday)."""
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    valid_cats = [c for c in categories if c in daily_df.columns]
    df = daily_df.assign(weekday=daily_df["date"].dt.day_name())
    grouped = (
        df.groupby("weekday")[valid_cats]
        .mean()
        .reindex(weekday_order)
        .reset_index()
        .melt(id_vars="weekday", var_name="category", value_name="mean_sales")
    )
    fig = px.bar(
        grouped,
        x="weekday",
        y="mean_sales",
        color="category",
        barmode="group",
        labels={"weekday": "Day of Week", "mean_sales": "Mean Daily Sales", "category": "ATC Category"},
    )
    fig.update_layout(hovermode="closest")
    return _apply_clean_layout(fig, "Day-of-Week Demand Pattern (Mean Daily Sales)")


def plot_distribution_histogram(daily_df: pd.DataFrame, categories: Sequence[str]) -> go.Figure:
    """Plot daily sales distribution histogram for selected categories."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    long_df = daily_df[["date"] + valid_cats].melt(
        id_vars="date", var_name="category", value_name="sales"
    )
    fig = px.histogram(
        long_df,
        x="sales",
        color="category",
        nbins=40,
        barmode="overlay",
        opacity=0.65,
        labels={"sales": "Daily Sales Quantity", "category": "ATC Category"},
    )
    fig.update_layout(hovermode="closest")
    return _apply_clean_layout(fig, "Daily Sales Distribution Histogram")


def plot_correlation_heatmap(daily_df: pd.DataFrame, categories: Sequence[str] = ATC_CATEGORIES) -> go.Figure:
    """Plot pairwise correlation heatmap across ATC categories."""
    valid_cats = [c for c in categories if c in daily_df.columns]
    corr = daily_df[valid_cats].corr().round(3)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        labels={"color": "Pearson r"},
    )
    fig.update_layout(hovermode="closest")
    return _apply_clean_layout(fig, "Category Pairwise Daily Sales Correlation", height=480)


def plot_yoy_monthly_comparison(daily_df: pd.DataFrame, category: str) -> go.Figure:
    """Plot year-over-year monthly demand comparison for a selected category."""
    df = daily_df[["date", category]].copy()
    df["year"] = df["date"].dt.year.astype(str)
    df["month"] = df["date"].dt.month
    monthly = df.groupby(["year", "month"], as_index=False)[category].sum()
    fig = px.line(
        monthly,
        x="month",
        y=category,
        color="year",
        markers=True,
        labels={"month": "Calendar Month", category: "Monthly Sales Quantity", "year": "Year"},
    )
    fig.update_xaxes(dtick=1)
    return _apply_clean_layout(fig, f"Year-over-Year Monthly Demand: {category}")


def plot_rolling_averages(rolling_df: pd.DataFrame, category: str) -> go.Figure:
    """Plot daily sales alongside 7-day and 28-day historical rolling averages."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rolling_df["date"],
            y=rolling_df["sales"],
            mode="lines",
            name="Daily Sales",
            line=dict(color="rgba(107, 114, 128, 0.35)", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_df["date"],
            y=rolling_df["rolling_7"],
            mode="lines",
            name="7-Day Rolling Mean",
            line=dict(color=SECONDARY_COLOR, width=1.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_df["date"],
            y=rolling_df["rolling_28"],
            mode="lines",
            name="28-Day Rolling Mean",
            line=dict(color=PRIMARY_COLOR, width=2.4),
        )
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Sales Quantity")
    return _apply_clean_layout(fig, f"Rolling Demand Averages (7-Day & 28-Day): {category}")


def plot_forecast_explorer(
    hist_rolling_df: pd.DataFrame,
    forecast_subset: pd.DataFrame,
    category: str,
    selected_model: str,
    comparison_subset: pd.DataFrame | None = None,
    history_window_days: int = 120,
) -> go.Figure:
    """Plot historical sales, rolling averages, origin marker, and recursive forecast."""
    hist_tail = hist_rolling_df.tail(history_window_days).copy()
    origin_ts = pd.Timestamp(forecast_subset["forecast_origin"].iloc[0])
    # Restrict historical view up to forecast origin so actual vs forecast never overlaps ambiguously
    hist_tail = hist_tail.loc[hist_tail["date"] <= origin_ts].copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_tail["date"],
            y=hist_tail["sales"],
            mode="lines",
            name="Historical Daily Sales",
            line=dict(color=NEUTRAL_DARK, width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist_tail["date"],
            y=hist_tail["rolling_7"],
            mode="lines",
            name="Historical 7-Day Rolling Mean",
            line=dict(color="#9ca3af", width=1.4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist_tail["date"],
            y=hist_tail["rolling_28"],
            mode="lines",
            name="Historical 28-Day Rolling Mean",
            line=dict(color=TEAL_ACCENT, width=1.6),
        )
    )

    bridge_x = pd.concat([hist_tail["date"].tail(1), forecast_subset["date"]])
    bridge_y = pd.concat([hist_tail["sales"].tail(1), forecast_subset["predicted_sales"]])
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"{selected_model} Forecast",
            line=dict(color=PRIMARY_COLOR, width=2.5),
            marker=dict(size=6),
        )
    )

    if comparison_subset is not None and not comparison_subset.empty:
        comp_model = str(comparison_subset["model"].iloc[0])
        comp_x = pd.concat([hist_tail["date"].tail(1), comparison_subset["date"]])
        comp_y = pd.concat([hist_tail["sales"].tail(1), comparison_subset["predicted_sales"]])
        fig.add_trace(
            go.Scatter(
                x=comp_x,
                y=comp_y,
                mode="lines+markers",
                name=f"{comp_model} (Comparison)",
                line=dict(color=SECONDARY_COLOR, width=1.8, dash="dash"),
                marker=dict(size=4),
            )
        )

    fig.add_vline(
        x=origin_ts.to_pydatetime(),
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.5,
    )
    fig.add_vrect(
        x0=origin_ts.to_pydatetime(),
        x1=pd.Timestamp(forecast_subset["date"].max()).to_pydatetime(),
        fillcolor="rgba(37, 99, 235, 0.06)",
        line_width=0,
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Sales Quantity")
    return _apply_clean_layout(
        fig,
        f"{category}: Historical Demand vs {len(forecast_subset)}-Day Recursive Forecast (Origin: {origin_ts.strftime('%Y-%m-%d')})",
        height=480,
    )


def plot_metric_comparison_bar(
    df: pd.DataFrame,
    metric_col_rf: str,
    metric_col_sn: str,
    title: str,
    y_label: str,
) -> go.Figure:
    """Plot grouped bar chart comparing Random Forest vs Seasonal Naive across categories."""
    sub = df.loc[df["category"] != "MACRO_AVERAGE"].copy()
    melted = sub.melt(
        id_vars="category",
        value_vars=[metric_col_rf, metric_col_sn],
        var_name="model",
        value_name="value",
    )
    melted["model"] = melted["model"].map(
        {metric_col_rf: "Random Forest", metric_col_sn: "Seasonal Naive"}
    )
    fig = px.bar(
        melted,
        x="category",
        y="value",
        color="model",
        barmode="group",
        color_discrete_map={"Random Forest": PRIMARY_COLOR, "Seasonal Naive": SECONDARY_COLOR},
        labels={"category": "ATC Category", "value": y_label, "model": "Model"},
    )
    fig.update_layout(hovermode="closest")
    return _apply_clean_layout(fig, title)


def plot_backtest_horizon_curve(
    metrics_by_horizon: pd.DataFrame,
    category: str = "MACRO_AVERAGE",
    metric: str = "RMSE",
) -> go.Figure:
    """Plot horizon-wise MAE, RMSE, or sMAPE (days 1–30) for both models."""
    if category == "MACRO_AVERAGE":
        plot_df = (
            metrics_by_horizon.groupby(["model", "horizon"], as_index=False)[["MAE", "RMSE", "sMAPE"]]
            .mean()
            .sort_values(["model", "horizon"])
        )
    else:
        plot_df = (
            metrics_by_horizon.loc[metrics_by_horizon["category"] == category]
            .sort_values(["model", "horizon"])
        )

    fig = px.line(
        plot_df,
        x="horizon",
        y=metric,
        color="model",
        markers=True,
        color_discrete_map={"Random Forest": PRIMARY_COLOR, "Seasonal Naive": SECONDARY_COLOR},
        labels={"horizon": "Forecast Horizon (Days)", metric: metric, "model": "Model"},
    )
    fig.update_xaxes(dtick=2)
    return _apply_clean_layout(fig, f"Backtest {metric} by Forecast Horizon (1–30 Days): {category}")


def plot_feature_importance_bars(
    importance_df: pd.DataFrame,
    category: str,
) -> go.Figure:
    """Plot Random Forest Gini and validation permutation importance for a category."""
    sub = importance_df.loc[importance_df["category"] == category].sort_values(
        "gini_importance", ascending=True
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=sub["feature"],
            x=sub["gini_importance"],
            orientation="h",
            name="Gini Importance (Train+Val Fit)",
            marker_color=PRIMARY_COLOR,
        )
    )
    if "permutation_importance_val_mean" in sub.columns:
        fig.add_trace(
            go.Bar(
                y=sub["feature"],
                x=sub["permutation_importance_val_mean"],
                orientation="h",
                name="Validation Permutation Importance",
                marker_color=SECONDARY_COLOR,
            )
        )
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_xaxes(title_text="Importance Score (Predictive Association Only)")
    fig.update_yaxes(title_text="Engineered Feature")
    return _apply_clean_layout(fig, f"Feature Importance (Non-Causal Predictive Association): {category}", height=460)
