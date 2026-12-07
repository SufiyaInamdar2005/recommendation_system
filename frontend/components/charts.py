"""Interactive Plotly visualizations for EDA and Model Analytics pages."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(19, 26, 42, 0.55)",
    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
    margin=dict(l=30, r=20, t=48, b=30),
)


def plot_error_metrics(metrics_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing RMSE and MAE across all models."""
    melted = metrics_df.melt(
        id_vars=["model_name"],
        value_vars=["rmse", "mae"],
        var_name="Metric",
        value_name="Error",
    )
    melted["Metric"] = melted["Metric"].str.upper()
    fig = px.bar(
        melted,
        x="model_name",
        y="Error",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#6366F1", "#06B6D4"],
        title="Rating Prediction Error (Lower is Better)",
    )
    fig.update_layout(**DARK_LAYOUT, xaxis_title="Algorithm", yaxis_title="Error")
    return fig


def plot_ranking_metrics(metrics_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Precision@K, Recall@K, F1@K, MAP@K, and NDCG@K."""
    cols = ["precision_at_k", "recall_at_k", "f1_at_k", "map_at_k", "ndcg_at_k"]
    melted = metrics_df.melt(
        id_vars=["model_name"],
        value_vars=cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = (
        melted["Metric"]
        .str.replace("_at_k", "@K", regex=False)
        .str.upper()
    )
    fig = px.bar(
        melted,
        x="model_name",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#10B981", "#3B82F6", "#A855F7", "#F59E0B", "#EC4899"],
        title="Top-K Ranking Quality Comparison (Higher is Better)",
    )
    fig.update_layout(**DARK_LAYOUT, xaxis_title="Algorithm", yaxis_title="Score")
    return fig


def plot_beyond_accuracy(metrics_df: pd.DataFrame) -> go.Figure:
    """Scatter plot comparing Catalog Coverage vs Intra-List Diversity sized by Novelty."""
    fig = px.scatter(
        metrics_df,
        x="catalog_coverage",
        y="diversity",
        size="novelty",
        color="model_name",
        text="model_name",
        title="Catalog Coverage vs Recommendation Diversity (Bubble Size = Novelty)",
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(
        **DARK_LAYOUT,
        xaxis_title="Catalog Coverage",
        yaxis_title="Intra-List Diversity",
        showlegend=False,
    )
    return fig


def plot_rating_distribution(ratings_df: pd.DataFrame) -> go.Figure:
    """Histogram of user ratings grouped by domain."""
    fig = px.histogram(
        ratings_df,
        x="rating",
        color="domain",
        barmode="group",
        nbins=10,
        color_discrete_map={"movie": "#6366F1", "book": "#F59E0B", "product": "#06B6D4"},
        title="Rating Distribution Across Domains",
    )
    fig.update_layout(**DARK_LAYOUT, xaxis_title="Rating (1.0 - 5.0)", yaxis_title="Count")
    return fig


def plot_category_distribution(items_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top categories across catalog domains."""
    agg = (
        items_df.groupby(["domain", "category"])["item_id"]
        .count()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_n)
    )
    fig = px.bar(
        agg,
        y="category",
        x="count",
        color="domain",
        orientation="h",
        color_discrete_map={"movie": "#6366F1", "book": "#F59E0B", "product": "#06B6D4"},
        title=f"Top {top_n} Item Categories",
    )
    fig.update_layout(**DARK_LAYOUT, xaxis_title="Number of Items", yaxis_title="")
    return fig
