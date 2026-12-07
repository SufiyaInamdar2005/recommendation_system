"""Streamlit entry point for the AI-Powered Personalized Recommendation System."""

from __future__ import annotations

import streamlit as st

from backend.database import SessionLocal, User, init_db
from backend.services.recommender_service import recommender_manager
from backend.services.user_service import (
    authenticate_user,
    build_user_profile_payload,
    register_user,
)
from frontend.pages.admin import render_admin_page
from frontend.pages.discover import render_discover_page
from frontend.pages.for_you import render_for_you_page
from frontend.pages.home import render_home_page
from frontend.pages.model_analytics import render_model_analytics_page
from frontend.pages.profile import render_profile_page
from frontend.pages.similar_items import render_similar_items_page
from frontend.styles.theme import inject_theme

st.set_page_config(
    page_title="RecSysAI | Personalized Recommendation Engine",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing AI recommendation engines and datasets...")
def bootstrap_system() -> bool:
    """Initialize SQLite schema, seed data, and fit/load ML models once per process."""
    init_db()
    db = SessionLocal()
    try:
        recommender_manager.initialize(db)
    finally:
        db.close()
    return True


def _ensure_default_demo_session(db) -> None:
    """Auto-load demo_user on initial visit so the app is immediately interactive."""
    if "current_user" not in st.session_state or st.session_state["current_user"] is None:
        demo = db.query(User).filter(User.username == "demo_user").first()
        if demo:
            st.session_state["current_user"] = build_user_profile_payload(db, demo)


def _render_sidebar_auth(db) -> None:
    """Render sidebar login, registration with cold-start onboarding, and active user switcher."""
    st.sidebar.markdown("## ✨ RecSysAI")
    st.sidebar.caption("Movies • Books • Products")

    cur = st.session_state.get("current_user")
    if cur:
        st.sidebar.success(f"Signed in as **{cur['username']}** (`{cur['role']}`)")
        st.sidebar.caption(
            f"Ratings: {cur.get('rating_count', 0)} | Favorites: {cur.get('favorite_count', 0)}"
        )

    with st.sidebar.expander("Switch Account / Register", expanded=False):
        auth_tab = st.radio("Account Action", ["Login", "Register (Cold-Start)"], horizontal=True)
        if auth_tab == "Login":
            uname = st.text_input("Username", value="demo_user", key="login_uname")
            pwd = st.text_input("Password", value="DemoPass123!", type="password", key="login_pwd")
            c1, c2 = st.columns(2)
            if c1.button("Sign In", use_container_width=True):
                try:
                    res = authenticate_user(db, uname, pwd)
                    st.session_state["current_user"] = res["user"]
                    st.session_state["access_token"] = res["access_token"]
                    st.rerun()
                except Exception as exc:
                    st.error(getattr(exc, "detail", str(exc)))
            if c2.button("Admin Demo", use_container_width=True):
                try:
                    res = authenticate_user(db, "admin", "AdminPass123!")
                    st.session_state["current_user"] = res["user"]
                    st.session_state["access_token"] = res["access_token"]
                    st.rerun()
                except Exception as exc:
                    st.error(getattr(exc, "detail", str(exc)))
        else:
            new_u = st.text_input("New Username", key="reg_uname", placeholder="alex_ai")
            new_e = st.text_input("Email (optional)", key="reg_email", placeholder="alex@example.com")
            new_p = st.text_input("Password (6+ chars)", type="password", key="reg_pwd")
            onboard_domains = st.multiselect(
                "Preferred Domains",
                options=["movie", "book", "product"],
                default=["movie", "book", "product"],
                key="reg_dom",
            )
            onboard_cats = st.multiselect(
                "Pick Favorite Categories (Cold-Start Onboarding)",
                options=[
                    "Sci-Fi", "Action", "Drama", "Comedy", "Thriller",
                    "Science Fiction", "Fantasy", "Mystery & Thriller", "Non-Fiction & Biography",
                    "Audio & Headphones", "Computing & Peripherals", "Smart Home", "Gaming",
                ],
                default=["Sci-Fi", "Science Fiction", "Audio & Headphones"],
                key="reg_cats",
            )
            if st.button("Create Account", type="primary", use_container_width=True):
                try:
                    res = register_user(
                        db=db,
                        username=new_u,
                        password=new_p,
                        email=new_e or None,
                        preferred_categories=onboard_cats,
                        preferred_genres=onboard_cats,
                        preferred_domains=onboard_domains or ["movie", "book", "product"],
                    )
                    st.session_state["current_user"] = res["user"]
                    st.session_state["access_token"] = res["access_token"]
                    st.success(f"Welcome, {res['user']['username']}!")
                    st.rerun()
                except Exception as exc:
                    st.error(getattr(exc, "detail", str(exc)))


def _render_detail_drawer() -> None:
    """Display rich item details panel when user clicks Details on any item card."""
    detail = st.session_state.get("selected_detail_item")
    if not detail:
        return
    with st.expander(f"📌 Item Details: {detail['title']}", expanded=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"**Domain:** `{detail['domain'].upper()}` | **Code:** `{detail['item_code']}`")
            st.markdown(f"**Creator / Brand:** {detail['creator']} | **Category:** {detail['category']}")
            st.markdown(f"**Genres / Attributes:** {detail['genres'].replace('|', ', ')}")
            st.markdown(f"**Tags:** {detail['tags'] or 'N/A'}")
            st.write(detail["description"])
        with c2:
            st.metric("Community Rating", f"{detail['avg_rating']:.2f} ★", f"{detail['rating_count']} ratings")
            if detail.get("price") is not None:
                st.metric("Price", f"${float(detail['price']):.2f}")
            if st.button("Close Details"):
                st.session_state["selected_detail_item"] = None
                st.rerun()


def main() -> None:
    inject_theme()
    bootstrap_system()

    db = SessionLocal()
    try:
        _ensure_default_demo_session(db)
        _render_sidebar_auth(db)

        pages = [
            "🏠 Home Dashboard",
            "🔎 Discover",
            "✨ For You",
            "🔗 Similar Items",
            "👤 User Profile",
            "📊 Model Analytics",
            "🛡️ Admin / Dataset",
        ]
        st.sidebar.markdown("---")
        selected_page = st.sidebar.radio("Navigation", pages, key="nav_page")

        current_user = st.session_state.get("current_user")
        if not current_user:
            st.warning("Please sign in or register from the sidebar.")
            return

        # Refresh profile counts in session
        fresh_u = db.query(User).filter(User.user_id == int(current_user["user_id"])).first()
        if fresh_u:
            current_user = build_user_profile_payload(db, fresh_u)
            st.session_state["current_user"] = current_user

        _render_detail_drawer()

        if selected_page == "🏠 Home Dashboard":
            render_home_page(db, current_user)
        elif selected_page == "🔎 Discover":
            render_discover_page(db, current_user)
        elif selected_page == "✨ For You":
            render_for_you_page(db, current_user)
        elif selected_page == "🔗 Similar Items":
            render_similar_items_page(db, current_user)
        elif selected_page == "👤 User Profile":
            render_profile_page(db, current_user)
        elif selected_page == "📊 Model Analytics":
            render_model_analytics_page(db)
        elif selected_page == "🛡️ Admin / Dataset":
            render_admin_page(db, current_user)
    finally:
        db.close()


if __name__ == "__main__":
    main()
