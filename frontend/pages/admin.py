"""PAGE 7: Admin & Dataset Provenance Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import Item, Rating, User, UserInteraction
from backend.services.recommender_service import recommender_manager
from config import PROCESSED_DATA_DIR
from frontend.styles.theme import render_hero, render_kpi_card


def render_admin_page(db: Session, current_user: dict) -> None:
    """Render PAGE 7: Dataset statistics, synthetic data transparency, quality checks & model retraining."""
    recommender_manager.initialize(db)
    render_hero(
        "Admin & Dataset Governance",
        "Inspect live database health, explicit real vs. synthetic dataset provenance, preprocessing audit logs, and model retraining controls.",
    )

    total_users = int(db.query(func.count(User.user_id)).scalar() or 0)
    total_items = int(db.query(func.count(Item.item_id)).scalar() or 0)
    total_ratings = int(db.query(func.count(Rating.rating_id)).scalar() or 0)
    total_interactions = int(db.query(func.count(UserInteraction.interaction_id)).scalar() or 0)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Registered + Historical Users", f"{total_users:,}")
    with k2:
        render_kpi_card("Catalog Items", f"{total_items:,}", "Movies • Books • Products")
    with k3:
        render_kpi_card("Stored Ratings", f"{total_ratings:,}")
    with k4:
        render_kpi_card("Logged Interactions", f"{total_interactions:,}")

    report_path = Path(PROCESSED_DATA_DIR) / "data_quality_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    st.subheader("🔍 Dataset Provenance & Synthetic Data Disclosure")
    domains_meta = report.get("manifest", {}).get("domains", {})
    if domains_meta:
        prov_rows = []
        for dom, info in domains_meta.items():
            prov_rows.append(
                {
                    "Domain": dom.title(),
                    "Data Source": info.get("data_source", "Unknown"),
                    "Catalog Type": "Synthetic" if info.get("is_synthetic_catalog") else "Real-World Dataset",
                    "Interactions Type": "Synthetic (Preference-Clustered)" if info.get("is_synthetic_interactions") else "Real User Ratings",
                    "Selected Items": info.get("selected_items", 0),
                    "Selected Ratings": info.get("selected_ratings", 0),
                    "License": info.get("license", ""),
                }
            )
        st.dataframe(pd.DataFrame(prov_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🧹 Preprocessing & Data Quality Report")
        if report:
            st.json(
                {
                    "raw_items_shape": report.get("raw_items_shape"),
                    "clean_items_shape": report.get("clean_items_shape"),
                    "raw_ratings_shape": report.get("raw_ratings_shape"),
                    "clean_ratings_shape": report.get("clean_ratings_shape"),
                    "duplicate_items_removed": report.get("duplicate_items_removed"),
                    "duplicate_ratings_removed": report.get("duplicate_ratings_removed"),
                    "orphan_ratings_dropped": report.get("orphan_ratings_dropped"),
                    "matrix_sparsity": report.get("sparsity"),
                }
            )
    with c2:
        st.subheader("⚙️ Model Training & Persistence Status")
        st.write(f"**Loaded Models:** `{', '.join(recommender_manager.models.keys())}`")
        st.write(f"**Last Trained (UTC):** `{recommender_manager.last_trained_at or 'Unknown'}`")
        st.write(f"**Model Artifact:** `{recommender_manager.bundle_path}`")
        st.write(f"**Cache Entries:** `{len(recommender_manager.cache)}`")

        if current_user.get("role") == "admin":
            run_eval = st.checkbox("Re-run full 6-model benchmark evaluation after retrain", value=True)
            if st.button("🔄 Retrain All Models on Live Database", type="primary"):
                with st.spinner("Retraining models on live SQLite ratings..."):
                    out = recommender_manager.retrain_models(db=db, run_evaluation=run_eval)
                st.success(f"{out['message']} (Items: {out['trained_items']}, Ratings: {out['trained_ratings']})")
        else:
            st.info("Log in as `admin` (`AdminPass123!`) to trigger full model retraining and benchmark refreshes.")
