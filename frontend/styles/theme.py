"""Custom dark streaming & e-commerce inspired CSS theme for Streamlit."""

from __future__ import annotations

import streamlit as st


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at top right, #161E35 0%, #0B0F19 45%, #070A12 100%);
    color: #F1F5F9;
    overflow-x: hidden;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1424 0%, #090D18 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

.hero-banner {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.22) 0%, rgba(6, 182, 212, 0.14) 55%, rgba(16, 185, 129, 0.12) 100%);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 18px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    backdrop-filter: blur(12px);
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #F8FAFC 0%, #A5B4FC 55%, #67E8F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.35rem 0;
}

.hero-subtitle {
    color: #CBD5E1;
    font-size: 0.96rem;
    margin: 0;
    line-height: 1.5;
}

.kpi-card {
    background: rgba(19, 26, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.kpi-card:hover {
    border-color: rgba(99, 102, 241, 0.45);
    transform: translateY(-2px);
}

.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
}

/* ============================================================================
   RESPONSIVE RECOMMENDATION CARD GRID
   Desktop (>=1121px): 3 cards per row
   Laptop/Tablet (641px..1120px): 2 cards per row
   Mobile (<=640px): 1 card per row
   ============================================================================ */
[class*="st-key-card_grid_"] {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 1rem !important;
    width: 100% !important;
    align-items: stretch !important;
    box-sizing: border-box !important;
}

[class*="st-key-card_grid_"] > div {
    min-width: 0 !important;
    width: 100% !important;
    height: 100% !important;
}

[class*="st-key-card_grid_"] [data-testid="stLayoutWrapper"] {
    height: 100% !important;
    min-width: 0 !important;
}

@media (max-width: 1120px) {
    [class*="st-key-card_grid_"] {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}

@media (max-width: 640px) {
    [class*="st-key-card_grid_"] {
        grid-template-columns: minmax(0, 1fr) !important;
    }
}

/* ============================================================================
   UNIFIED RECOMMENDATION CARD CONTAINER
   ============================================================================ */
[class*="st-key-rec_card_"] {
    background: linear-gradient(160deg, rgba(22, 30, 50, 0.92) 0%, rgba(15, 20, 34, 0.96) 100%) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 16px !important;
    padding: 1.05rem 1.05rem 0.95rem 1.05rem !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25) !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    gap: 0.7rem !important;
    height: 100% !important;
    width: 100% !important;
    min-width: 0 !important;
    overflow: hidden !important;
    box-sizing: border-box !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[class*="st-key-rec_card_"]:hover {
    border-color: rgba(99, 102, 241, 0.42) !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.34) !important;
}

[class*="st-key-rec_card_"] > div {
    min-width: 0 !important;
    width: 100% !important;
}

.rec-card-body {
    display: flex;
    flex-direction: column;
    min-width: 0;
    word-wrap: break-word;
    overflow-wrap: break-word;
}

.rec-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.45rem 0 0.22rem 0;
    line-height: 1.32;
    word-break: break-word;
}

.rec-card-meta {
    font-size: 0.83rem;
    color: #94A3B8;
    margin-bottom: 0.45rem;
}

.rec-card-desc {
    font-size: 0.84rem;
    color: #CBD5E1;
    line-height: 1.48;
    margin-bottom: 0.25rem;
}

.badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-right: 0.35rem;
    margin-bottom: 0.15rem;
}

.badge-movie { background: rgba(99, 102, 241, 0.22); color: #A5B4FC; border: 1px solid rgba(99, 102, 241, 0.4); }
.badge-book { background: rgba(245, 158, 11, 0.20); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.4); }
.badge-product { background: rgba(6, 182, 212, 0.20); color: #67E8F9; border: 1px solid rgba(6, 182, 212, 0.4); }
.badge-synthetic { background: rgba(236, 72, 153, 0.16); color: #F9A8D4; border: 1px solid rgba(236, 72, 153, 0.35); }
.badge-real { background: rgba(16, 185, 129, 0.18); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.35); }

.expl-box {
    background: rgba(99, 102, 241, 0.10);
    border-left: 3px solid #6366F1;
    border-radius: 0 8px 8px 0;
    padding: 0.45rem 0.7rem;
    font-size: 0.81rem;
    color: #E2E8F0;
    margin-top: 0.45rem;
}

.score-pill {
    display: inline-block;
    background: rgba(16, 185, 129, 0.18);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 8px;
    padding: 0.15rem 0.5rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.4rem;
    margin-bottom: 0.2rem;
}

/* ============================================================================
   HORIZONTAL RESPONSIVE ACTION TOOLBAR (FLEXBOX + WRAP + NO-WRAP LABELS)
   ============================================================================ */
[class*="st-key-action_bar_"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 0.4rem !important;
    width: 100% !important;
    min-width: 0 !important;
    padding-top: 0.75rem !important;
    margin-top: auto !important;
    border-top: 1px solid rgba(148, 163, 184, 0.14) !important;
    box-sizing: border-box !important;
}

[class*="st-key-action_bar_"] > div {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    max-width: 100% !important;
}

/* Rating Selectbox: fixed minimum width so "5.0 ★" + chevron never clip */
[class*="st-key-action_bar_"] [class*="st-key-sel_"],
[class*="st-key-action_bar_"] > div:has([data-testid="stSelectbox"]) {
    flex: 0 0 88px !important;
    width: 88px !important;
    min-width: 88px !important;
}

[class*="st-key-action_bar_"] [data-testid="stSelectbox"] {
    width: 88px !important;
    min-width: 88px !important;
}

[class*="st-key-action_bar_"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    min-height: 2.25rem !important;
    height: 2.25rem !important;
    padding-left: 0.5rem !important;
    padding-right: 0.35rem !important;
    background-color: rgba(15, 23, 42, 0.88) !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    border-radius: 10px !important;
}

/* Action Buttons: consistent height, no vertical letter breaking */
[class*="st-key-action_bar_"] div[data-testid="stButton"] {
    width: auto !important;
}

[class*="st-key-action_bar_"] div[data-testid="stButton"] > button {
    width: auto !important;
    min-width: 40px !important;
    min-height: 2.25rem !important;
    height: 2.25rem !important;
    padding: 0.35rem 0.72rem !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    line-height: 1.1 !important;
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    background: rgba(30, 41, 59, 0.72) !important;
    color: #F1F5F9 !important;
}

[class*="st-key-action_bar_"] [class*="st-key-rate_"] div[data-testid="stButton"] > button {
    min-width: 58px !important;
}

[class*="st-key-action_bar_"] [class*="st-key-view_"] div[data-testid="stButton"] > button {
    min-width: 70px !important;
}

[class*="st-key-action_bar_"] [class*="st-key-like_"] div[data-testid="stButton"] > button,
[class*="st-key-action_bar_"] [class*="st-key-fav_"] div[data-testid="stButton"] > button {
    min-width: 40px !important;
    padding: 0.35rem 0.55rem !important;
}

[class*="st-key-action_bar_"] div[data-testid="stButton"] > button p,
[class*="st-key-action_bar_"] div[data-testid="stButton"] > button span,
[class*="st-key-action_bar_"] div[data-testid="stButton"] > button div {
    white-space: nowrap !important;
    word-break: keep-all !important;
    margin: 0 !important;
}

[class*="st-key-action_bar_"] div[data-testid="stButton"] > button:hover {
    border-color: rgba(99, 102, 241, 0.65) !important;
    background: rgba(99, 102, 241, 0.22) !important;
}

div[data-testid="stButton"] > button {
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.15s ease;
}
</style>
"""


def inject_theme() -> None:
    """Inject global custom dark theme CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render a styled gradient hero header."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a styled KPI metric card."""
    delta_html = f'<div style="font-size:0.78rem;color:#34D399;margin-top:0.2rem;">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
