"""Base classes and shared data structures for recommendation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class RecommendationResult:
    """Single recommended item with score, predicted rating, and grounded explanation."""

    item_id: int
    score: float
    predicted_rating: float
    algorithm: str
    explanation: str
    signals: dict[str, float] = field(default_factory=dict)


class BaseRecommender(ABC):
    """Abstract base interface implemented by all recommenders."""

    name: str = "base"

    def __init__(self) -> None:
        self.is_fitted: bool = False
        self.items_df: pd.DataFrame = pd.DataFrame()
        self.item_ids: list[int] = []
        self.item_id_to_idx: dict[int, int] = {}
        self.item_domain_map: dict[int, str] = {}
        self.global_mean: float = 3.5

    @abstractmethod
    def fit(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> "BaseRecommender":
        """Fit the model on catalog items and historical ratings."""

    @abstractmethod
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating on [1.0, 5.0] scale for a (user_id, item_id) pair."""

    @abstractmethod
    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Return {item_id: (normalized_score, predicted_rating, explanation)} for candidates."""

    def _register_items(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> None:
        """Index catalog items and compute global mean rating."""
        self.items_df = items_df.copy().reset_index(drop=True)
        self.item_ids = self.items_df["item_id"].astype(int).tolist()
        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.item_domain_map = dict(
            zip(self.items_df["item_id"].astype(int), self.items_df["domain"].astype(str))
        )
        if not ratings_df.empty:
            self.global_mean = float(ratings_df["rating"].mean())
        else:
            self.global_mean = 3.5

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        domain: str | None = None,
        exclude_item_ids: set[int] | None = None,
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> list[RecommendationResult]:
        """Generate deduplicated top-N recommendations for a user."""
        if not self.is_fitted or self.items_df.empty:
            return []

        excluded = set(exclude_item_ids or set())
        if user_history:
            excluded.update(user_history.keys())

        candidates_df = self.items_df
        if domain and domain != "all":
            candidates_df = candidates_df[candidates_df["domain"] == domain.lower()]

        candidate_ids = [
            int(iid)
            for iid in candidates_df["item_id"].tolist()
            if int(iid) not in excluded
        ]
        if not candidate_ids:
            return []

        scored = self.score_items_for_user(
            user_id=user_id,
            candidate_item_ids=candidate_ids,
            user_history=user_history,
            user_profile=user_profile,
        )

        ranked = sorted(scored.items(), key=lambda kv: kv[1][0], reverse=True)
        results: list[RecommendationResult] = []
        seen: set[int] = set()
        for iid, (score, pred_rating, explanation) in ranked:
            if iid in seen:
                continue
            seen.add(iid)
            results.append(
                RecommendationResult(
                    item_id=int(iid),
                    score=round(float(score), 4),
                    predicted_rating=round(float(np.clip(pred_rating, 1.0, 5.0)), 3),
                    algorithm=self.name,
                    explanation=explanation,
                )
            )
            if len(results) >= top_n:
                break
        return results
