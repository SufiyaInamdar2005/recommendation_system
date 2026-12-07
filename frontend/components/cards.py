"""Interactive item cards, responsive card grids, and feedback widgets for Streamlit pages."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st
from sqlalchemy.orm import Session

from backend.services.recommender_service import recommender_manager
from backend.services.user_service import record_like_action, record_rating, record_view


def render_item_card(
    db: Session,
    item: dict[str, Any],
    user_id: int | None = None,
    key_prefix: str = "card",
    predicted_rating: float | None = None,
    match_score: float | None = None,
    explanation: str | None = None,
    signals: dict[str, float] | None = None,
    show_actions: bool = True,
) -> None:
    """Render a unified recommendation card with responsive horizontal action toolbar."""
    domain = str(item.get("domain", "movie")).lower()
    badge_cls = f"badge-{domain}" if domain in {"movie", "book", "product"} else "badge-movie"
    domain_label = {"movie": "Movie", "book": "Book", "product": "Product"}.get(domain, domain.title())

    is_syn = bool(item.get("is_synthetic", False))
    prov_badge = (
        '<span class="badge badge-synthetic">Synthetic</span>'
        if is_syn
        else '<span class="badge badge-real">Real Catalog</span>'
    )

    title_esc = html.escape(str(item.get("title", "Untitled")))
    creator_esc = html.escape(str(item.get("creator", "")))
    cat_esc = html.escape(str(item.get("category", "General")))
    genres_esc = html.escape(str(item.get("genres", "")).replace("|", " · "))
    desc_raw = str(item.get("description", ""))
    desc_esc = html.escape(desc_raw[:155] + ("..." if len(desc_raw) > 155 else ""))

    year_val = item.get("release_year")
    price_val = item.get("price")
    meta_parts = [p for p in [creator_esc, cat_esc, str(int(year_val)) if year_val else None] if p]
    if price_val is not None and not (isinstance(price_val, float) and price_val != price_val):
        meta_parts.append(f"${float(price_val):.2f}")
    meta_line = " • ".join(meta_parts)

    avg_r = float(item.get("avg_rating", 0.0))
    cnt_r = int(item.get("rating_count", 0))

    pills_html = f'<span class="score-pill">★ {avg_r:.2f} ({cnt_r})</span>'
    if predicted_rating is not None:
        pills_html += (
            f'<span class="score-pill" style="background:rgba(99,102,241,0.18);'
            f'color:#A5B4FC;border-color:rgba(99,102,241,0.35);">Pred: {predicted_rating:.2f}★</span>'
        )
    if match_score is not None:
        pct = min(100, max(0, int(round(match_score * 100))))
        pills_html += (
            f'<span class="score-pill" style="background:rgba(6,182,212,0.16);'
            f'color:#67E8F9;border-color:rgba(6,182,212,0.35);">Score: {pct}%</span>'
        )

    expl_html = (
        f'<div class="expl-box">💡 {html.escape(explanation)}</div>'
        if explanation
        else ""
    )

    sig_html = ""
    if signals:
        sig_parts = [f"{k.title()}: {v:.2f}" for k, v in signals.items() if v > 0]
        if sig_parts:
            sig_html = (
                f'<div style="font-size:0.74rem;color:#94A3B8;margin-top:0.35rem;">'
                f'Signals → {" | ".join(sig_parts)}</div>'
            )

    item_id = int(item["item_id"])
    btn_base = f"{key_prefix}_{item_id}"

    with st.container(key=f"rec_card_{btn_base}"):
        st.markdown(
            f"""
            <div class="rec-card-body">
                <div>
                    <span class="badge {badge_cls}">{domain_label}</span>
                    {prov_badge}
                </div>
                <div class="rec-card-title">{title_esc}</div>
                <div class="rec-card-meta">{meta_line}</div>
                <div style="margin-bottom:0.35rem;">{pills_html}</div>
                <div style="font-size:0.76rem;color:#94A3B8;margin-bottom:0.35rem;">{genres_esc}</div>
                <div class="rec-card-desc">{desc_esc}</div>
                {expl_html}
                {sig_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if show_actions and user_id is not None:
            uid = int(user_id)
            with st.container(
                key=f"action_bar_{btn_base}",
                horizontal=True,
                gap="small",
                vertical_alignment="center",
            ):
                chosen_r = st.selectbox(
                    "Rate",
                    options=[5.0, 4.5, 4.0, 3.5, 3.0, 2.0, 1.0],
                    format_func=lambda x: f"{x:.1f} ★",
                    key=f"sel_{btn_base}",
                    label_visibility="collapsed",
                    width=88,
                )
                if st.button("Rate", key=f"rate_{btn_base}", width="content"):
                    record_rating(db, uid, item_id, float(chosen_r))
                    recommender_manager.invalidate_user_cache(uid)
                    st.toast(f"Rated '{item['title']}' {chosen_r:.1f}★")
                    st.rerun()
                if st.button("👍", key=f"like_{btn_base}", help="Like item", width="content"):
                    record_like_action(db, uid, item_id, "like")
                    recommender_manager.invalidate_user_cache(uid)
                    st.toast(f"Liked '{item['title']}'")
                    st.rerun()
                if st.button("❤️", key=f"fav_{btn_base}", help="Save to favorites", width="content"):
                    record_like_action(db, uid, item_id, "favorite")
                    recommender_manager.invalidate_user_cache(uid)
                    st.toast(f"Saved '{item['title']}' to favorites")
                    st.rerun()
                if st.button("Details", key=f"view_{btn_base}", width="content"):
                    record_view(db, uid, item_id, source=key_prefix)
                    st.session_state["selected_detail_item"] = item
                    st.toast(f"Viewed '{item['title']}'")


def render_card_grid(
    db: Session,
    entries: list[dict[str, Any]],
    user_id: int,
    prefix: str,
) -> None:
    """Render cards inside a responsive CSS Grid (3 cols desktop, 2 cols tablet, 1 col mobile)."""
    if not entries:
        return
    with st.container(key=f"card_grid_{prefix}"):
        for idx, entry in enumerate(entries):
            if "item" in entry:
                render_item_card(
                    db=db,
                    item=entry["item"],
                    user_id=user_id,
                    key_prefix=f"{prefix}_{idx}",
                    predicted_rating=entry.get("predicted_rating"),
                    match_score=entry.get("score"),
                    explanation=entry.get("explanation"),
                    signals=entry.get("signals"),
                )
            else:
                render_item_card(
                    db=db,
                    item=entry,
                    user_id=user_id,
                    key_prefix=f"{prefix}_{idx}",
                )
