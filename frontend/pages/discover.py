"""PAGE 2: Discover & Explore Items."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import asc, desc, or_
from sqlalchemy.orm import Session

from backend.database import Item
from backend.services.recommender_service import recommender_manager
from backend.services.user_service import _item_to_dict, record_search
from frontend.components.cards import render_card_grid
from frontend.styles.theme import render_hero
from utils.helpers import parse_tokens


def render_discover_page(db: Session, current_user: dict) -> None:
    """Render PAGE 2: Search, domain/category/genre filtering, sorting, and item exploration."""
    user_id = int(current_user["user_id"])
    render_hero(
        "Discover Catalog",
        "Search across Movies, Books, and Products. Every search and interaction dynamically refines your future recommendations.",
    )

    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.3, 1.2])
    with c1:
        search_q = st.text_input("Search titles, authors, brands, tags...", key="discover_search")
    with c2:
        domain = st.selectbox(
            "Domain",
            options=["all", "movie", "book", "product"],
            format_func=lambda d: {"all": "All Domains", "movie": "Movies", "book": "Books", "product": "Products"}[d],
            key="discover_domain",
        )
    with c3:
        cat_q = db.query(Item.category).distinct()
        if domain != "all":
            cat_q = cat_q.filter(Item.domain == domain)
        categories = ["All"] + sorted({row[0] for row in cat_q.all() if row[0]})
        category = st.selectbox("Category", options=categories, key="discover_category")
    with c4:
        sort_opt = st.selectbox(
            "Sort By",
            options=["Most Popular", "Highest Rated", "Newest", "Title (A-Z)"],
            key="discover_sort",
        )

    # Genre filter derived dynamically from filtered domain
    genre_q = db.query(Item.genres)
    if domain != "all":
        genre_q = genre_q.filter(Item.domain == domain)
    all_genres = sorted({tok for row in genre_q.all() for tok in parse_tokens(row[0])})
    genre = st.selectbox("Genre / Attribute Filter", options=["All"] + all_genres, key="discover_genre")

    if search_q.strip() and st.session_state.get("last_logged_search") != search_q.strip():
        record_search(db, user_id, search_q.strip(), domain=None if domain == "all" else domain)
        recommender_manager.invalidate_user_cache(user_id)
        st.session_state["last_logged_search"] = search_q.strip()

    query = db.query(Item)
    if domain != "all":
        query = query.filter(Item.domain == domain)
    if category != "All":
        query = query.filter(Item.category == category)
    if genre != "All":
        query = query.filter(Item.genres.ilike(f"%{genre}%"))
    if search_q.strip():
        term = f"%{search_q.strip()}%"
        query = query.filter(
            or_(
                Item.title.ilike(term),
                Item.creator.ilike(term),
                Item.category.ilike(term),
                Item.genres.ilike(term),
                Item.tags.ilike(term),
                Item.description.ilike(term),
            )
        )

    if sort_opt == "Most Popular":
        query = query.order_by(desc(Item.rating_count), desc(Item.avg_rating))
    elif sort_opt == "Highest Rated":
        query = query.order_by(desc(Item.avg_rating), desc(Item.rating_count))
    elif sort_opt == "Newest":
        query = query.order_by(desc(Item.release_year), desc(Item.rating_count))
    else:
        query = query.order_by(asc(Item.title))

    total = query.count()
    page_size = 12
    total_pages = max(1, (total + page_size - 1) // page_size)
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    st.caption(f"Showing page {page_num} of {total_pages} ({total} matching items)")

    rows = query.offset((page_num - 1) * page_size).limit(page_size).all()
    items_list = [_item_to_dict(r) for r in rows]

    if not items_list:
        st.warning("No items match your current filters. Try broadening your search or category.")
        return

    render_card_grid(db=db, entries=items_list, user_id=user_id, prefix=f"disc_{page_num}")
