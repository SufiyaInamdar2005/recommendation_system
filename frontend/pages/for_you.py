"""PAGE 3: For You — Personalized Recommendations & Algorithm Explorer."""

from __future__ import annotations

import streamlit as st
from sqlalchemy.orm import Session

from backend.services.recommender_service import recommender_manager
from frontend.components.cards import render_card_grid
from frontend.styles.theme import render_hero


ALGO_LABELS = {
    "hybrid": "Hybrid Engine (CF + Content + Popularity + Preference)",
    "svd": "Matrix Factorization (SVD)",
    "user_cf": "User-Based Collaborative Filtering",
    "item_cf": "Item-Based Collaborative Filtering",
    "content_based": "TF-IDF Content-Based Filtering",
    "popularity": "Bayesian Weighted Popularity",
}


def render_for_you_page(db: Session, current_user: dict) -> None:
    """Render PAGE 3: Personalized feed with algorithm selector, top-N, weights, and explanations."""
    user_id = int(current_user["user_id"])
    render_hero(
        "For You — Personalized Feed",
        "Compare recommendation engines side by side, tune Hybrid signal weights, and inspect grounded explanations for every pick.",
    )

    c1, c2, c3 = st.columns([2.0, 1.2, 1.0])
    with c1:
        algo = st.selectbox(
            "Recommendation Algorithm",
            options=list(ALGO_LABELS.keys()),
            format_func=lambda k: ALGO_LABELS[k],
            key="fy_algo",
        )
    with c2:
        domain = st.selectbox(
            "Domain",
            options=["all", "movie", "book", "product"],
            format_func=lambda d: {"all": "All Domains", "movie": "Movies", "book": "Books", "product": "Products"}[d],
            key="fy_domain",
        )
    with c3:
        top_n = st.selectbox("Recommendations", options=[5, 10, 20], index=1, key="fy_topn")

    weights_override = None
    if algo == "hybrid":
        with st.expander("Tune Hybrid Algorithm Weights", expanded=False):
            wc1, wc2, wc3, wc4 = st.columns(4)
            w_cf = wc1.slider("Collaborative (CF+SVD)", 0.0, 1.0, 0.40, 0.05)
            w_cnt = wc2.slider("Content (TF-IDF)", 0.0, 1.0, 0.30, 0.05)
            w_pop = wc3.slider("Popularity", 0.0, 1.0, 0.20, 0.05)
            w_pref = wc4.slider("User Preference", 0.0, 1.0, 0.10, 0.05)
            weights_override = {
                "collaborative": w_cf,
                "content": w_cnt,
                "popularity": w_pop,
                "preference": w_pref,
            }

    resp = recommender_manager.get_recommendations(
        db=db,
        user_id=user_id,
        algorithm=algo,
        domain=domain,
        top_n=int(top_n),
        weights_override=weights_override,
    )

    if resp["is_cold_start"]:
        st.info(
            "Cold-Start Adaptation Active: Because you have no prior ratings yet, collaborative signals are gracefully reallocated to your preferred categories, content matching, and Bayesian popularity."
        )

    recs = resp["recommendations"]
    if not recs:
        st.warning("No unconsumed candidate items remain in this domain.")
        return

    render_card_grid(db=db, entries=recs, user_id=user_id, prefix=f"fy_{algo}")
