"""PAGE 6: Model Analytics & Algorithm Comparison Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy.orm import Session

from backend.database import Item, ModelMetric, Rating
from backend.services.recommender_service import recommender_manager
from frontend.components.charts import (
    plot_beyond_accuracy,
    plot_category_distribution,
    plot_error_metrics,
    plot_ranking_metrics,
    plot_rating_distribution,
)
from frontend.styles.theme import render_hero, render_kpi_card


def render_model_analytics_page(db: Session) -> None:
    """Render PAGE 6: Objective model metrics, ranking charts, coverage, diversity, and distributions."""
    recommender_manager.initialize(db)
    render_hero(
        "Model Analytics & Benchmarking",
        "Objective offline evaluation on held-out test interactions (80/20 user-stratified split) comparing all six recommendation algorithms.",
    )

    metric_rows = db.query(ModelMetric).order_by(ModelMetric.ndcg_at_k.desc()).all()
    if not metric_rows:
        st.warning("No evaluation metrics found yet. Trigger an evaluation from the Admin Dashboard.")
        return

    metrics_df = pd.DataFrame(
        [
            {
                "model_name": r.model_name,
                "k": r.k,
                "rmse": r.rmse,
                "mae": r.mae,
                "precision_at_k": r.precision_at_k,
                "recall_at_k": r.recall_at_k,
                "f1_at_k": r.f1_at_k,
                "map_at_k": r.map_at_k,
                "ndcg_at_k": r.ndcg_at_k,
                "catalog_coverage": r.catalog_coverage,
                "diversity": r.diversity,
                "novelty": r.novelty,
                "popularity_bias_ratio": r.popularity_bias_ratio,
                "is_best": r.is_best,
            }
            for r in metric_rows
        ]
    )

    best_row = metrics_df[metrics_df["is_best"]].iloc[0] if metrics_df["is_best"].any() else metrics_df.iloc[0]
    lowest_rmse = metrics_df.sort_values("rmse").iloc[0]
    highest_cov = metrics_df.sort_values("catalog_coverage", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Best Overall Model", str(best_row["model_name"]).upper(), f"NDCG@10: {best_row['ndcg_at_k']:.4f}")
    with k2:
        render_kpi_card("Best Precision@10", f"{metrics_df['precision_at_k'].max():.4f}", str(metrics_df.sort_values('precision_at_k', ascending=False).iloc[0]['model_name']))
    with k3:
        render_kpi_card("Lowest RMSE", f"{lowest_rmse['rmse']:.4f}", str(lowest_rmse["model_name"]))
    with k4:
        render_kpi_card("Top Catalog Coverage", f"{highest_cov['catalog_coverage']:.1%}", str(highest_cov["model_name"]))

    st.subheader("📊 Full Algorithm Comparison Table")
    display_df = metrics_df.drop(columns=["k"]).copy()
    display_df["is_best"] = display_df["is_best"].map(lambda b: "🏆 Best" if b else "")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_error_metrics(metrics_df), use_container_width=True)
    with c2:
        st.plotly_chart(plot_ranking_metrics(metrics_df), use_container_width=True)

    st.plotly_chart(plot_beyond_accuracy(metrics_df), use_container_width=True)

    # Dataset rating & category analytics
    st.subheader("📈 Catalog & Rating Analytics")
    ratings_rows = db.query(Rating.domain, Rating.rating).all()
    items_rows = db.query(Item.item_id, Item.domain, Item.category).all()
    if ratings_rows and items_rows:
        r_df = pd.DataFrame(ratings_rows, columns=["domain", "rating"])
        i_df = pd.DataFrame(items_rows, columns=["item_id", "domain", "category"])
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(plot_rating_distribution(r_df), use_container_width=True)
        with d2:
            st.plotly_chart(plot_category_distribution(i_df), use_container_width=True)
