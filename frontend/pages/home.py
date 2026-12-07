"""PAGE 1: Home Dashboard."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.database import Item
from backend.services.recommender_service import recommender_manager
from backend.services.user_service import _item_to_dict, get_user_history
from frontend.components.cards import render_card_grid
from frontend.styles.theme import render_hero, render_kpi_card


def _render_grid(db: Session, entries: list[dict], user_id: int, prefix: str, cols_per_row: int = 3) -> None:
    render_card_grid(db=db, entries=entries, user_id=user_id, prefix=prefix)


def render_home_page(db: Session, current_user: dict) -> None:
    """Render PAGE 1: Home Dashboard with featured, trending, popular, personalized & recently viewed."""
    user_id = int(current_user["user_id"])
    username = current_user["username"]

    render_hero(
        f"Welcome back, {username}",
        "Your unified AI personalization hub across Movies, Books, and Products — powered by Collaborative Filtering, SVD, TF-IDF Content Matching, and Hybrid Re-Ranking.",
    )

    history = get_user_history(db, user_id)
    prefs = history["preferences"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Your Ratings", str(len(history["ratings"])), "Feeds CF & SVD")
    with k2:
        render_kpi_card("Favorites", str(len(history["favorites"])), "Boosts Category Affinity")
    with k3:
        render_kpi_card("Preferred Topics", str(len(prefs["preferred_categories"])), "Cold-Start & Hybrid")
    with k4:
        mode = "Cold-Start Onboarding" if len(history["ratings"]) == 0 else "Personalized Active"
        render_kpi_card("Engine State", mode, "Real-time Updates")

    if len(history["ratings"]) == 0:
        st.info(
            "You have not rated items yet — showing cold-start recommendations tailored to your selected categories/genres. Rate or like items below to watch your recommendations adapt immediately!"
        )

    domain_choice = st.radio(
        "Filter Home Feed by Domain",
        options=["all", "movie", "book", "product"],
        format_func=lambda d: {"all": "All Domains", "movie": "Movies", "book": "Books", "product": "Products"}[d],
        horizontal=True,
        key="home_domain_filter",
    )

    # Personalized Recommendations (Hybrid)
    st.subheader("✨ Personalized For You (Hybrid Engine)")
    pers_resp = recommender_manager.get_recommendations(
        db=db, user_id=user_id, algorithm="hybrid", domain=domain_choice, top_n=6
    )
    _render_grid(db, pers_resp["recommendations"], user_id, "home_pers", cols_per_row=3)

    # Trending / Popular Recommendations
    st.subheader("🔥 Trending & Popular Picks (Bayesian Weighted)")
    pop_resp = recommender_manager.get_recommendations(
        db=db, user_id=user_id, algorithm="popularity", domain=domain_choice, top_n=3
    )
    _render_grid(db, pop_resp["recommendations"], user_id, "home_pop", cols_per_row=3)

    # Featured High-Rated Items across domains
    st.subheader("🏆 Featured Top-Rated Catalog Highlights")
    feat_q = db.query(Item).filter(Item.rating_count >= 15)
    if domain_choice != "all":
        feat_q = feat_q.filter(Item.domain == domain_choice)
    featured = [_item_to_dict(i) for i in feat_q.order_by(desc(Item.avg_rating)).limit(3).all()]
    _render_grid(db, featured, user_id, "home_feat", cols_per_row=3)

    # Recently Viewed
    if history["recently_viewed"]:
        st.subheader("👁️ Recently Viewed")
        _render_grid(db, history["recently_viewed"][:3], user_id, "home_recent", cols_per_row=3)
