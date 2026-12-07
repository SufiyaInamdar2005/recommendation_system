"""User authentication, preference management, and interaction logging services."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.database import (
    Favorite,
    Item,
    Rating,
    SearchHistory,
    User,
    UserInteraction,
    UserPreference,
)
from backend.security import create_access_token, hash_password, verify_password
from utils.helpers import clean_text


def _item_to_dict(item: Item) -> dict[str, Any]:
    return {
        "item_id": int(item.item_id),
        "item_code": str(item.item_code),
        "domain": str(item.domain),
        "title": str(item.title),
        "creator": str(item.creator),
        "category": str(item.category),
        "genres": str(item.genres),
        "tags": str(item.tags),
        "description": str(item.description),
        "release_year": item.release_year,
        "price": item.price,
        "image_url": str(item.image_url or ""),
        "rating_count": int(item.rating_count),
        "avg_rating": round(float(item.avg_rating), 3),
        "is_synthetic": bool(item.is_synthetic),
    }


def build_user_profile_payload(db: Session, user: User) -> dict[str, Any]:
    """Assemble safe public profile payload for a user without leaking other users' private data."""
    pref = db.query(UserPreference).filter(UserPreference.user_id == user.user_id).first()
    recent_searches = (
        db.query(SearchHistory)
        .filter(SearchHistory.user_id == user.user_id)
        .order_by(desc(SearchHistory.created_at))
        .limit(10)
        .all()
    )
    rating_count = db.query(func.count(Rating.rating_id)).filter(Rating.user_id == user.user_id).scalar() or 0
    favorite_count = db.query(func.count(Favorite.favorite_id)).filter(Favorite.user_id == user.user_id).scalar() or 0

    return {
        "user_id": int(user.user_id),
        "username": str(user.username),
        "email": user.email,
        "role": str(user.role),
        "preferred_categories": pref.preferred_categories if pref else [],
        "preferred_genres": pref.preferred_genres if pref else [],
        "preferred_domains": pref.preferred_domains if pref else ["movie", "book", "product"],
        "recent_searches": [s.query for s in recent_searches],
        "rating_count": int(rating_count),
        "favorite_count": int(favorite_count),
    }


def register_user(
    db: Session,
    username: str,
    password: str,
    email: str | None = None,
    preferred_categories: list[str] | None = None,
    preferred_genres: list[str] | None = None,
    preferred_domains: list[str] | None = None,
) -> dict[str, Any]:
    """Register a new user with hashed password and initial onboarding preferences."""
    clean_username = clean_text(username)
    clean_email = clean_text(email) if email else None

    if db.query(User).filter(User.username == clean_username).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{clean_username}' is already registered.",
        )
    if clean_email and db.query(User).filter(User.email == clean_email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Email '{clean_email}' is already registered.",
        )

    user = User(
        username=clean_username,
        email=clean_email,
        password_hash=hash_password(password),
        role="user",
        is_demo=False,
    )
    db.add(user)
    db.flush()

    pref = UserPreference(user_id=user.user_id)
    pref.preferred_categories = preferred_categories or []
    pref.preferred_genres = preferred_genres or []
    pref.preferred_domains = preferred_domains or ["movie", "book", "product"]
    db.add(pref)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.user_id, user.username, user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": build_user_profile_payload(db, user),
    }


def authenticate_user(db: Session, username: str, password: str) -> dict[str, Any]:
    """Validate credentials and issue a signed bearer token."""
    user = db.query(User).filter(User.username == clean_text(username)).first()
    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(user.user_id, user.username, user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": build_user_profile_payload(db, user),
    }


def update_preferences(
    db: Session,
    user_id: int,
    preferred_categories: list[str],
    preferred_genres: list[str],
    preferred_domains: list[str],
) -> dict[str, Any]:
    """Update onboarding / profile category & genre preferences for a user."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    pref = db.query(UserPreference).filter(UserPreference.user_id == user_id).first()
    if not pref:
        pref = UserPreference(user_id=user_id)
        db.add(pref)
    pref.preferred_categories = preferred_categories
    pref.preferred_genres = preferred_genres
    pref.preferred_domains = preferred_domains or ["movie", "book", "product"]
    db.commit()
    return build_user_profile_payload(db, user)


def _require_item(db: Session, item_id: int) -> Item:
    item = db.query(Item).filter(Item.item_id == item_id).first()
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Item {item_id} not found.")
    return item


def record_rating(db: Session, user_id: int, item_id: int, rating_val: float) -> dict[str, Any]:
    """Upsert a user's 1-5 star rating, update item aggregate stats, and log interaction."""
    item = _require_item(db, item_id)
    clamped = round(float(max(1.0, min(5.0, rating_val))) * 2) / 2

    existing = (
        db.query(Rating)
        .filter(Rating.user_id == user_id, Rating.item_id == item_id)
        .first()
    )
    if existing:
        existing.rating = clamped
        existing.is_synthetic = False
        existing.updated_at = datetime.now(timezone.utc)
    else:
        db.add(
            Rating(
                user_id=user_id,
                item_id=item_id,
                domain=item.domain,
                rating=clamped,
                is_synthetic=False,
            )
        )

    db.add(
        UserInteraction(
            user_id=user_id,
            item_id=item_id,
            interaction_type="rate",
            value=clamped,
        )
    )
    db.flush()

    cnt, avg = (
        db.query(func.count(Rating.rating_id), func.avg(Rating.rating))
        .filter(Rating.item_id == item_id)
        .one()
    )
    item.rating_count = int(cnt or 0)
    item.avg_rating = round(float(avg or clamped), 3)
    db.commit()

    return {
        "status": "ok",
        "message": f"Recorded {clamped:.1f}★ rating for '{item.title}'.",
        "user_id": user_id,
        "item_id": item_id,
        "updated_avg_rating": item.avg_rating,
    }


def record_like_action(db: Session, user_id: int, item_id: int, action: str) -> dict[str, Any]:
    """Record like, dislike, favorite, unfavorite, or purchase interactions."""
    item = _require_item(db, item_id)

    if action == "favorite":
        fav = db.query(Favorite).filter(Favorite.user_id == user_id, Favorite.item_id == item_id).first()
        if not fav:
            db.add(Favorite(user_id=user_id, item_id=item_id))
    elif action == "unfavorite":
        db.query(Favorite).filter(Favorite.user_id == user_id, Favorite.item_id == item_id).delete()

    val_map = {"like": 4.5, "favorite": 4.8, "purchase": 5.0, "dislike": 1.5, "unfavorite": 0.0}
    db.add(
        UserInteraction(
            user_id=user_id,
            item_id=item_id,
            interaction_type=action,
            value=val_map.get(action),
        )
    )

    # Auto-enrich user preferred categories on positive signals
    if action in {"like", "favorite", "purchase"}:
        pref = db.query(UserPreference).filter(UserPreference.user_id == user_id).first()
        if pref:
            cats = pref.preferred_categories
            if item.category and item.category not in cats:
                cats.append(item.category)
                pref.preferred_categories = cats[-12:]

    db.commit()
    return {
        "status": "ok",
        "message": f"Recorded '{action}' on '{item.title}'.",
        "user_id": user_id,
        "item_id": item_id,
        "updated_avg_rating": item.avg_rating,
    }


def record_view(db: Session, user_id: int, item_id: int, source: str = "browse") -> dict[str, Any]:
    """Log an item view event in UserInteractions."""
    item = _require_item(db, item_id)
    db.add(
        UserInteraction(
            user_id=user_id,
            item_id=item_id,
            interaction_type="view",
            value=1.0,
        )
    )
    db.commit()
    return {
        "status": "ok",
        "message": f"Logged view for '{item.title}' ({source}).",
        "user_id": user_id,
        "item_id": item_id,
        "updated_avg_rating": item.avg_rating,
    }


def record_search(db: Session, user_id: int, query: str, domain: str | None = None) -> None:
    """Persist search query in SearchHistory."""
    cleaned = clean_text(query)
    if not cleaned:
        return
    db.add(SearchHistory(user_id=user_id, query=cleaned[:200], domain=domain))
    db.commit()


def get_user_history(db: Session, user_id: int) -> dict[str, Any]:
    """Retrieve ratings, favorites, recently viewed items, interactions, and searches for a user."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    ratings_rows = (
        db.query(Rating, Item)
        .join(Item, Rating.item_id == Item.item_id)
        .filter(Rating.user_id == user_id)
        .order_by(desc(Rating.updated_at))
        .all()
    )
    ratings_list = [
        {
            "item_id": int(r.item_id),
            "title": str(i.title),
            "domain": str(i.domain),
            "category": str(i.category),
            "rating": float(r.rating),
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r, i in ratings_rows
    ]

    fav_items = (
        db.query(Item)
        .join(Favorite, Favorite.item_id == Item.item_id)
        .filter(Favorite.user_id == user_id)
        .order_by(desc(Favorite.created_at))
        .all()
    )

    view_rows = (
        db.query(UserInteraction, Item)
        .join(Item, UserInteraction.item_id == Item.item_id)
        .filter(UserInteraction.user_id == user_id, UserInteraction.interaction_type == "view")
        .order_by(desc(UserInteraction.created_at))
        .limit(30)
        .all()
    )
    seen_view_ids: set[int] = set()
    recently_viewed: list[dict[str, Any]] = []
    for _, item in view_rows:
        if item.item_id not in seen_view_ids:
            seen_view_ids.add(item.item_id)
            recently_viewed.append(_item_to_dict(item))
        if len(recently_viewed) >= 12:
            break

    interactions_rows = (
        db.query(UserInteraction, Item)
        .join(Item, UserInteraction.item_id == Item.item_id)
        .filter(UserInteraction.user_id == user_id)
        .order_by(desc(UserInteraction.created_at))
        .limit(50)
        .all()
    )
    interactions_list = [
        {
            "interaction_id": int(ui.interaction_id),
            "item_id": int(ui.item_id),
            "title": str(item.title),
            "domain": str(item.domain),
            "interaction_type": str(ui.interaction_type),
            "value": ui.value,
            "created_at": ui.created_at.isoformat() if ui.created_at else None,
        }
        for ui, item in interactions_rows
    ]

    search_rows = (
        db.query(SearchHistory)
        .filter(SearchHistory.user_id == user_id)
        .order_by(desc(SearchHistory.created_at))
        .limit(20)
        .all()
    )
    search_list = [
        {
            "search_id": int(s.search_id),
            "query": str(s.query),
            "domain": s.domain,
            "created_at": s.created_at.isoformat() if s.created_at else None,
        }
        for s in search_rows
    ]

    return {
        "user_id": int(user.user_id),
        "username": str(user.username),
        "preferences": build_user_profile_payload(db, user),
        "ratings": ratings_list,
        "favorites": [_item_to_dict(i) for i in fav_items],
        "recently_viewed": recently_viewed,
        "interactions": interactions_list,
        "search_history": search_list,
    }


def get_live_user_signals(db: Session, user_id: int) -> tuple[dict[int, float], dict[str, Any]]:
    """Load real-time user rating history + implicit likes/dislikes + preferences + searches for inference."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        return {}, {}

    history: dict[int, float] = {}
    for r in db.query(Rating).filter(Rating.user_id == user_id).all():
        history[int(r.item_id)] = float(r.rating)

    # Fold in implicit likes/dislikes/favorites for items not explicitly rated
    recent_actions = (
        db.query(UserInteraction)
        .filter(
            UserInteraction.user_id == user_id,
            UserInteraction.interaction_type.in_(["like", "dislike", "favorite", "purchase"]),
        )
        .order_by(UserInteraction.created_at)
        .all()
    )
    for act in recent_actions:
        if act.item_id not in history and act.value is not None:
            history[int(act.item_id)] = float(act.value)

    pref = db.query(UserPreference).filter(UserPreference.user_id == user_id).first()
    liked_cats_rows = (
        db.query(Item.category)
        .join(Favorite, Favorite.item_id == Item.item_id)
        .filter(Favorite.user_id == user_id)
        .all()
    )
    search_rows = (
        db.query(SearchHistory.query)
        .filter(SearchHistory.user_id == user_id)
        .order_by(desc(SearchHistory.created_at))
        .limit(10)
        .all()
    )

    profile = {
        "preferred_categories": pref.preferred_categories if pref else [],
        "preferred_genres": pref.preferred_genres if pref else [],
        "preferred_domains": pref.preferred_domains if pref else ["movie", "book", "product"],
        "liked_categories": [row[0] for row in liked_cats_rows],
        "search_history": [row[0] for row in search_rows],
    }
    return history, profile
