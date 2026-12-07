"""PAGE 4: Similar Items Explorer."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.database import Item
from backend.services.recommender_service import recommender_manager
from frontend.components.cards import render_card_grid, render_item_card
from frontend.styles.theme import render_hero


def render_similar_items_page(db: Session, current_user: dict) -> None:
    """Render PAGE 4: Select any item and explore similar items with similarity scores & explanations."""
    user_id = int(current_user["user_id"])
    render_hero(
        "Similar Items Discovery",
        "Select any Movie, Book, or Product to discover nearest neighbors via TF-IDF Content Similarity and Item-Based Collaborative Filtering.",
    )

    items = db.query(Item).order_by(desc(Item.rating_count), Item.title).all()
    if not items:
        st.warning("Catalog is empty.")
        return

    item_options = {
        int(i.item_id): f"[{i.domain.upper()}] {i.title} — {i.category} (★ {i.avg_rating:.2f})"
        for i in items
    }

    c1, c2, c3, c4 = st.columns([2.5, 1.3, 0.9, 1.0])
    with c1:
        selected_id = st.selectbox(
            "Choose a Seed Item",
            options=list(item_options.keys()),
            format_func=lambda iid: item_options[iid],
            key="sim_seed_item",
        )
    with c2:
        sim_algo = st.selectbox(
            "Similarity Engine",
            options=["hybrid", "content_based", "item_cf"],
            format_func=lambda a: {
                "hybrid": "Hybrid (Item-CF + TF-IDF)",
                "content_based": "TF-IDF Content Similarity",
                "item_cf": "Item-Based Collaborative Filtering",
            }[a],
            key="sim_algo",
        )
    with c3:
        top_n = st.selectbox("Count", options=[6, 10, 15], index=0, key="sim_topn")
    with c4:
        same_domain = st.checkbox("Same Domain Only", value=True, key="sim_same_domain")

    resp = recommender_manager.get_similar_items(
        db=db,
        item_id=int(selected_id),
        top_n=int(top_n),
        algorithm=sim_algo,
        same_domain_only=same_domain,
    )

    st.subheader("🎯 Selected Reference Item")
    render_item_card(
        db=db,
        item=resp["source_item"],
        user_id=user_id,
        key_prefix="sim_src",
        show_actions=True,
    )

    st.subheader("🔗 Most Similar Items")
    sim_entries = resp["similar_items"]
    if not sim_entries:
        st.info("No collaborative or content neighbors found with current constraints. Try unchecking 'Same Domain Only' or switching to Content-Based.")
        return

    render_card_grid(db=db, entries=sim_entries, user_id=user_id, prefix=f"sim_{selected_id}")
