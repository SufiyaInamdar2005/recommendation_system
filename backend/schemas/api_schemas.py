"""Pydantic v2 request and response schemas for the Recommendation System REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=60, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str | None = Field(default=None, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    preferred_categories: list[str] = Field(default_factory=list)
    preferred_genres: list[str] = Field(default_factory=list)
    preferred_domains: list[str] = Field(default_factory=lambda: ["movie", "book", "product"])


class UserLoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class UserPreferenceUpdateRequest(BaseModel):
    preferred_categories: list[str] = Field(default_factory=list)
    preferred_genres: list[str] = Field(default_factory=list)
    preferred_domains: list[str] = Field(default_factory=lambda: ["movie", "book", "product"])


class UserProfilePayload(BaseModel):
    user_id: int
    username: str
    email: str | None = None
    role: str
    preferred_categories: list[str]
    preferred_genres: list[str]
    preferred_domains: list[str]
    recent_searches: list[str] = Field(default_factory=list)
    rating_count: int = 0
    favorite_count: int = 0


class UserAuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserProfilePayload


class ItemResponse(BaseModel):
    item_id: int
    item_code: str
    domain: str
    title: str
    creator: str
    category: str
    genres: str
    tags: str
    description: str
    release_year: int | None = None
    price: float | None = None
    image_url: str = ""
    rating_count: int
    avg_rating: float
    is_synthetic: bool


class ItemListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ItemResponse]


class RecommendationEntry(BaseModel):
    item: ItemResponse
    score: float
    predicted_rating: float
    algorithm: str
    explanation: str
    signals: dict[str, float] = Field(default_factory=dict)


class RecommendationListResponse(BaseModel):
    user_id: int
    algorithm: str
    domain: str
    top_n: int
    is_cold_start: bool
    recommendations: list[RecommendationEntry]


class SimilarItemsResponse(BaseModel):
    source_item: ItemResponse
    algorithm: str
    top_n: int
    similar_items: list[RecommendationEntry]


class RateInteractionRequest(BaseModel):
    item_id: int = Field(..., ge=1)
    rating: float = Field(..., ge=1.0, le=5.0)


class LikeInteractionRequest(BaseModel):
    item_id: int = Field(..., ge=1)
    action: Literal["like", "dislike", "favorite", "unfavorite", "purchase"] = "like"


class ViewInteractionRequest(BaseModel):
    item_id: int = Field(..., ge=1)
    source: str | None = Field(default="browse", max_length=64)


class SearchLogRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    domain: str | None = Field(default=None, max_length=24)


class InteractionResponse(BaseModel):
    status: str
    message: str
    user_id: int
    item_id: int
    updated_avg_rating: float | None = None


class UserHistoryResponse(BaseModel):
    user_id: int
    username: str
    preferences: UserProfilePayload
    ratings: list[dict[str, Any]]
    favorites: list[ItemResponse]
    recently_viewed: list[ItemResponse]
    interactions: list[dict[str, Any]]
    search_history: list[dict[str, Any]]


class ModelMetricRow(BaseModel):
    model_name: str
    k: int
    rmse: float
    mae: float
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    map_at_k: float
    ndcg_at_k: float
    catalog_coverage: float
    diversity: float
    novelty: float
    popularity_bias_ratio: float
    is_best: bool
    evaluated_at: datetime | None = None


class ModelPerformanceResponse(BaseModel):
    best_model: str
    k: int
    metrics: list[ModelMetricRow]


class RetrainRequest(BaseModel):
    weights: dict[str, float] | None = None
    run_evaluation: bool = True


class RetrainResponse(BaseModel):
    status: str
    message: str
    trained_items: int
    trained_ratings: int
    best_model: str | None = None
