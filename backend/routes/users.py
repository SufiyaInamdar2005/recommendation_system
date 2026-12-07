"""User registration, authentication, preferences, and private history routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database import User, get_db
from backend.routes.deps import ensure_user_access, get_current_user
from backend.schemas.api_schemas import (
    UserAuthResponse,
    UserHistoryResponse,
    UserLoginRequest,
    UserPreferenceUpdateRequest,
    UserProfilePayload,
    UserRegisterRequest,
)
from backend.services.recommender_service import recommender_manager
from backend.services.user_service import (
    authenticate_user,
    get_user_history,
    register_user,
    update_preferences,
)

router = APIRouter(prefix="/users", tags=["Users"])


@router.post("/register", response_model=UserAuthResponse, status_code=201)
def register(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    """Register a new user account with onboarding preferences."""
    return register_user(
        db=db,
        username=payload.username,
        password=payload.password,
        email=payload.email,
        preferred_categories=payload.preferred_categories,
        preferred_genres=payload.preferred_genres,
        preferred_domains=payload.preferred_domains,
    )


@router.post("/login", response_model=UserAuthResponse)
def login(payload: UserLoginRequest, db: Session = Depends(get_db)):
    """Authenticate an existing user and return a signed bearer token."""
    return authenticate_user(db=db, username=payload.username, password=payload.password)


@router.get("/{user_id}/history", response_model=UserHistoryResponse)
def user_history(
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retrieve private ratings, favorites, views, and searches for the authorized user."""
    ensure_user_access(user_id, current_user)
    return get_user_history(db=db, user_id=user_id)


@router.put("/{user_id}/preferences", response_model=UserProfilePayload)
def save_user_preferences(
    user_id: int,
    payload: UserPreferenceUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update user onboarding/favorite categories and genres and refresh personalized cache."""
    ensure_user_access(user_id, current_user)
    updated = update_preferences(
        db=db,
        user_id=user_id,
        preferred_categories=payload.preferred_categories,
        preferred_genres=payload.preferred_genres,
        preferred_domains=payload.preferred_domains,
    )
    recommender_manager.invalidate_user_cache(user_id)
    return updated
