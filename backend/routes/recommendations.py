"""Personalized recommendation and similar-item REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.database import User, get_db
from backend.routes.deps import ensure_user_access, get_optional_user
from backend.schemas.api_schemas import RecommendationListResponse, SimilarItemsResponse
from backend.services.recommender_service import recommender_manager

router = APIRouter(prefix="/recommendations", tags=["Recommendations"])


@router.get("/similar/{item_id}", response_model=SimilarItemsResponse)
def recommend_similar_items(
    item_id: int,
    top_n: int = Query(default=10, ge=1, le=50),
    algorithm: str = Query(default="hybrid", description="hybrid, content_based, or item_cf"),
    same_domain_only: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    """Return items similar to `item_id` with similarity scores and explanations."""
    return recommender_manager.get_similar_items(
        db=db,
        item_id=item_id,
        top_n=top_n,
        algorithm=algorithm,
        same_domain_only=same_domain_only,
    )


@router.get("/{user_id}", response_model=RecommendationListResponse)
def recommend_for_user(
    user_id: int,
    algorithm: str = Query(
        default="hybrid",
        description="popularity, user_cf, item_cf, svd, content_based, or hybrid",
    ),
    domain: str = Query(default="all", description="all, movie, book, or product"),
    top_n: int = Query(default=10, ge=1, le=50),
    w_cf: float | None = Query(default=None, ge=0.0, le=1.0),
    w_content: float | None = Query(default=None, ge=0.0, le=1.0),
    w_popularity: float | None = Query(default=None, ge=0.0, le=1.0),
    w_preference: float | None = Query(default=None, ge=0.0, le=1.0),
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    """Return personalized top-N recommendations for a user."""
    target = db.query(User).filter(User.user_id == user_id).first()
    if not target:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found.",
        )

    # Non-demo users' recommendations are protected by bearer authorization
    if not target.is_demo:
        if current_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required to view personalized recommendations for this account.",
            )
        ensure_user_access(user_id, current_user)

    weights_override = None
    if any(v is not None for v in (w_cf, w_content, w_popularity, w_preference)):
        weights_override = {
            "collaborative": w_cf if w_cf is not None else 0.40,
            "content": w_content if w_content is not None else 0.30,
            "popularity": w_popularity if w_popularity is not None else 0.20,
            "preference": w_preference if w_preference is not None else 0.10,
        }

    return recommender_manager.get_recommendations(
        db=db,
        user_id=user_id,
        algorithm=algorithm,
        domain=domain,
        top_n=top_n,
        weights_override=weights_override,
    )
