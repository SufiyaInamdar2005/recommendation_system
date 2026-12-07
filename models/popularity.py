"""Popularity-based recommendation using Bayesian weighted rating and recency."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from models.base import BaseRecommender
from utils.helpers import min_max_normalize, parse_tokens


class PopularityRecommender(BaseRecommender):
    """Weighted popularity & trending recommender resistant to low-sample high-rating outliers."""

    name = "popularity"

    def __init__(self, min_votes_quantile: float = 0.60, recency_weight: float = 0.15) -> None:
        super().__init__()
        self.min_votes_quantile = min_votes_quantile
        self.recency_weight = recency_weight
        self.item_stats: dict[int, dict[str, float]] = {}
        self.domain_means: dict[str, float] = {}
        self.domain_m: dict[str, float] = {}

    def fit(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> "PopularityRecommender":
        """Compute Bayesian weighted rating and recency-adjusted popularity per item."""
        self._register_items(items_df, ratings_df)
        self.item_stats = {}

        if ratings_df.empty:
            for iid in self.item_ids:
                self.item_stats[iid] = {
                    "count": 0.0,
                    "avg_rating": self.global_mean,
                    "weighted_rating": self.global_mean,
                    "trending_score": 0.5,
                    "norm_score": 0.5,
                }
            self.is_fitted = True
            return self

        agg = (
            ratings_df.groupby("item_id")
            .agg(
                count=("rating", "count"),
                avg_rating=("rating", "mean"),
                last_ts=("timestamp", "max"),
            )
            .reset_index()
        )
        merged = self.items_df[["item_id", "domain"]].merge(agg, on="item_id", how="left")
        merged["count"] = merged["count"].fillna(0.0)
        merged["avg_rating"] = merged["avg_rating"].fillna(self.global_mean)
        merged["last_ts"] = merged["last_ts"].fillna(ratings_df["timestamp"].min())

        # Compute domain-specific global mean C and threshold m
        for dom, grp in merged.groupby("domain"):
            dom_ratings = ratings_df[ratings_df["domain"] == dom]["rating"]
            self.domain_means[dom] = float(dom_ratings.mean()) if not dom_ratings.empty else self.global_mean
            pos_counts = grp[grp["count"] > 0]["count"]
            m_val = float(pos_counts.quantile(self.min_votes_quantile)) if not pos_counts.empty else 5.0
            self.domain_m[dom] = max(5.0, m_val)

        # Normalize log popularity and recency across catalog
        log_pop = np.log1p(merged["count"].to_numpy(dtype=float))
        log_pop_norm = min_max_normalize(log_pop, default=0.0)
        recency_norm = min_max_normalize(merged["last_ts"].to_numpy(dtype=float), default=0.5)

        weighted_ratings = np.zeros(len(merged), dtype=float)
        trending_scores = np.zeros(len(merged), dtype=float)

        for idx, row in merged.iterrows():
            dom = str(row["domain"])
            c_val = self.domain_means.get(dom, self.global_mean)
            m_val = self.domain_m.get(dom, 5.0)
            v = float(row["count"])
            r = float(row["avg_rating"])
            wr = ((v / (v + m_val)) * r) + ((m_val / (v + m_val)) * c_val) if (v + m_val) > 0 else c_val
            weighted_ratings[idx] = wr
            wr_norm = (wr - 1.0) / 4.0
            trending_scores[idx] = (
                (1.0 - self.recency_weight) * (0.65 * wr_norm + 0.35 * log_pop_norm[idx])
                + self.recency_weight * recency_norm[idx]
            )

        norm_scores = min_max_normalize(trending_scores, default=0.5)
        for idx, row in merged.iterrows():
            iid = int(row["item_id"])
            self.item_stats[iid] = {
                "count": float(row["count"]),
                "avg_rating": float(row["avg_rating"]),
                "weighted_rating": float(weighted_ratings[idx]),
                "trending_score": float(trending_scores[idx]),
                "norm_score": float(norm_scores[idx]),
            }

        self.is_fitted = True
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating using Bayesian weighted rating for the item."""
        stats = self.item_stats.get(int(item_id))
        if not stats:
            return self.global_mean
        return float(np.clip(stats["weighted_rating"], 1.0, 5.0))

    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Score candidates using Bayesian popularity + optional onboarding category boost."""
        preferred_cats = {
            c.lower() for c in (user_profile or {}).get("preferred_categories", [])
        }
        preferred_genres = {
            g.lower() for g in (user_profile or {}).get("preferred_genres", [])
        }
        pref_tokens = preferred_cats | preferred_genres

        meta_lookup = self.items_df.set_index("item_id")[["category", "genres"]].to_dict("index")
        scores: dict[int, tuple[float, float, str]] = {}

        for iid in candidate_item_ids:
            stats = self.item_stats.get(iid)
            if not stats:
                scores[iid] = (0.0, self.global_mean, "Default catalog exploration")
                continue

            base_score = stats["norm_score"]
            wr = stats["weighted_rating"]
            cnt = int(stats["count"])
            item_meta = meta_lookup.get(iid, {"category": "General", "genres": ""})
            item_tokens = {
                t.lower()
                for t in [item_meta.get("category", "")] + parse_tokens(item_meta.get("genres", ""))
                if t
            }
            matched = sorted(pref_tokens & item_tokens)
            if matched:
                score = min(1.0, base_score * 0.8 + 0.2)
                expl = (
                    f"Popular in your preferred topic ({matched[0].title()}) — "
                    f"weighted {wr:.2f}★ across {cnt} ratings"
                )
            else:
                score = base_score
                expl = f"Trending in {item_meta.get('category', 'Catalog')} — weighted {wr:.2f}★ ({cnt} ratings)"
            scores[iid] = (float(score), float(wr), expl)

        return scores
