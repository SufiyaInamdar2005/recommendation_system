"""User interaction endpoints (rate, like/dislike/favorite/purchase, view, search)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database import User, get_db
from backend.routes.deps import get_current_user
from backend.schemas.api_schemas import (
    InteractionResponse,
    LikeInteractionRequest,
    RateInteractionRequest,
    SearchLogRequest,
    ViewInteractionRequest,
)
from backend.services.recommender_service import recommender_manager
from backend.services.user_service import (
    record_like_action,
    record_rating,
    record_search,
    record_view,
)

router = APIRouter(prefix="/interactions", tags=["Interactions"])


@router.post("/rate", response_model=InteractionResponse)
def rate_item(
    payload: RateInteractionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Submit or update a 1-5 star rating and immediately refresh user personalization."""
    res = record_rating(
        db=db,
        user_id=int(current_user.user_id),
        item_id=payload.item_id,
        rating_val=payload.rating,
    )
    recommender_manager.invalidate_user_cache(int(current_user.user_id))
    return res


@router.post("/like", response_model=InteractionResponse)
def like_item(
    payload: LikeInteractionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Record like, dislike, favorite, unfavorite, or purchase feedback."""
    res = record_like_action(
        db=db,
        user_id=int(current_user.user_id),
        item_id=payload.item_id,
        action=payload.action,
    )
    recommender_manager.invalidate_user_cache(int(current_user.user_id))
    return res


@router.post("/view", response_model=InteractionResponse)
def view_item(
    payload: ViewInteractionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Log an item detail view event."""
    return record_view(
        db=db,
        user_id=int(current_user.user_id),
        item_id=payload.item_id,
        source=payload.source or "browse",
    )


@router.post("/search")
def log_search(
    payload: SearchLogRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Persist a user search query and refresh personalized recommendations."""
    record_search(
        db=db,
        user_id=int(current_user.user_id),
        query=payload.query,
        domain=payload.domain,
    )
    recommender_manager.invalidate_user_cache(int(current_user.user_id))
    return {"status": "ok", "query": payload.query}
