"""PAGE 5: User Profile, Onboarding Preferences & Interaction History."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy.orm import Session

from backend.database import Item
from backend.services.recommender_service import recommender_manager
from backend.services.user_service import get_user_history, update_preferences
from frontend.components.cards import render_card_grid
from frontend.styles.theme import render_hero
from utils.helpers import parse_tokens


def render_profile_page(db: Session, current_user: dict) -> None:
    """Render PAGE 5: User preferences, favorite categories/genres, rating history, favorites & searches."""
    user_id = int(current_user["user_id"])
    render_hero(
        f"Profile & Preferences — {current_user['username']}",
        "Customize your preferred domains, categories, and genres. Your ratings, favorites, and search history continuously refine your personalized feed.",
    )

    history = get_user_history(db, user_id)
    prefs = history["preferences"]

    all_cats = sorted({row[0] for row in db.query(Item.category).distinct().all() if row[0]})
    all_genres = sorted({tok for row in db.query(Item.genres).all() for tok in parse_tokens(row[0])})

    with st.form("profile_prefs_form"):
        st.subheader("🎯 Personalization & Cold-Start Preferences")
        c1, c2 = st.columns(2)
        with c1:
            sel_domains = st.multiselect(
                "Preferred Domains",
                options=["movie", "book", "product"],
                default=[d for d in prefs.get("preferred_domains", ["movie", "book", "product"]) if d in {"movie", "book", "product"}],
            )
            sel_cats = st.multiselect(
                "Favorite Categories",
                options=all_cats,
                default=[c for c in prefs.get("preferred_categories", []) if c in all_cats],
            )
        with c2:
            sel_genres = st.multiselect(
                "Favorite Genres / Tags",
                options=all_genres,
                default=[g for g in prefs.get("preferred_genres", []) if g in all_genres],
            )
        submitted = st.form_submit_button("Save Preferences", type="primary")
        if submitted:
            updated = update_preferences(
                db=db,
                user_id=user_id,
                preferred_categories=sel_cats,
                preferred_genres=sel_genres,
                preferred_domains=sel_domains or ["movie", "book", "product"],
            )
            recommender_manager.invalidate_user_cache(user_id)
            st.session_state["current_user"] = updated
            st.success("Preferences updated! Recommendations have been refreshed.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["⭐ Rating History", "❤️ Favorites", "👁️ Recently Viewed & Activity", "🔍 Search History"]
    )

    with tab1:
        if history["ratings"]:
            st.dataframe(pd.DataFrame(history["ratings"]), use_container_width=True, hide_index=True)
        else:
            st.info("You haven't rated any items yet. Head to Discover or Home to rate items from 1 to 5 stars.")

    with tab2:
        favs = history["favorites"]
        if favs:
            render_card_grid(db=db, entries=favs, user_id=user_id, prefix="prof_fav")
        else:
            st.info("No favorites saved yet. Click ❤️ on any item card to save it here.")

    with tab3:
        if history["interactions"]:
            st.dataframe(pd.DataFrame(history["interactions"]), use_container_width=True, hide_index=True)
        else:
            st.info("No recorded views or interactions yet.")

    with tab4:
        if history["search_history"]:
            st.dataframe(pd.DataFrame(history["search_history"]), use_container_width=True, hide_index=True)
        else:
            st.info("No searches logged yet.")
