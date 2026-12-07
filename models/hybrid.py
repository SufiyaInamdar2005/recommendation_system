"""Hybrid Recommendation Engine combining CF, SVD, Content-Based, Popularity, and User Preferences."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from models.base import BaseRecommender, RecommendationResult
from models.collaborative_filtering import ItemBasedCFRecommender, UserBasedCFRecommender
from models.content_based import ContentBasedRecommender
from models.matrix_factorization import SVDRecommender
from models.popularity import PopularityRecommender
from utils.helpers import clean_text, min_max_normalize, parse_tokens


DEFAULT_HYBRID_WEIGHTS: dict[str, float] = {
    "collaborative": 0.40,
    "content": 0.30,
    "popularity": 0.20,
    "preference": 0.10,
}


class HybridRecommender(BaseRecommender):
    """Configurable weighted hybrid recommender with cold-start adaptation and diversity re-ranking."""

    name = "hybrid"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        diversity_penalty: float = 0.08,
        popularity_model: PopularityRecommender | None = None,
        user_cf_model: UserBasedCFRecommender | None = None,
        item_cf_model: ItemBasedCFRecommender | None = None,
        svd_model: SVDRecommender | None = None,
        content_model: ContentBasedRecommender | None = None,
    ) -> None:
        super().__init__()
        self.weights = self._normalize_weights(weights or DEFAULT_HYBRID_WEIGHTS)
        self.diversity_penalty = diversity_penalty

        self.popularity = popularity_model or PopularityRecommender()
        self.user_cf = user_cf_model or UserBasedCFRecommender()
        self.item_cf = item_cf_model or ItemBasedCFRecommender()
        self.svd = svd_model or SVDRecommender()
        self.content = content_model or ContentBasedRecommender()

        self.item_meta: dict[int, dict[str, Any]] = {}
        self.user_known_counts: dict[int, int] = {}

    @staticmethod
    def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
        """Ensure hybrid weights are non-negative and sum to 1.0."""
        keys = ("collaborative", "content", "popularity", "preference")
        raw = {k: max(0.0, float(weights.get(k, DEFAULT_HYBRID_WEIGHTS[k]))) for k in keys}
        total = sum(raw.values())
        if total <= 1e-9:
            return dict(DEFAULT_HYBRID_WEIGHTS)
        return {k: v / total for k, v in raw.items()}

    def fit(
        self,
        items_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        fit_submodels: bool = True,
    ) -> "HybridRecommender":
        """Fit (or attach pre-fitted) component models and index item metadata."""
        self._register_items(items_df, ratings_df)

        if fit_submodels:
            self.popularity.fit(items_df, ratings_df)
            self.user_cf.fit(items_df, ratings_df)
            self.item_cf.fit(items_df, ratings_df)
            self.svd.fit(items_df, ratings_df)
            self.content.fit(items_df, ratings_df)

        self.item_meta = {}
        for row in self.items_df.itertuples(index=False):
            tokens = {
                t.lower()
                for t in [getattr(row, "category", "")] + parse_tokens(getattr(row, "genres", ""))
                if t
            }
            self.item_meta[int(row.item_id)] = {
                "title": str(getattr(row, "title", "")),
                "domain": str(getattr(row, "domain", "")),
                "category": str(getattr(row, "category", "General")),
                "tokens": tokens,
                "text": f"{getattr(row, 'title', '')} {getattr(row, 'category', '')} {getattr(row, 'genres', '')} {getattr(row, 'tags', '')}".lower(),
            }

        self.user_known_counts = (
            ratings_df.groupby("user_id")["item_id"].count().to_dict()
            if not ratings_df.empty
            else {}
        )
        self.is_fitted = True
        return self

    def _compute_preference_scores(
        self,
        candidate_item_ids: list[int],
        user_profile: dict[str, Any] | None,
    ) -> tuple[dict[int, float], dict[int, str]]:
        """Score items against explicit categories, favorite genres, liked categories, and search history."""
        if not user_profile:
            return {iid: 0.0 for iid in candidate_item_ids}, {}

        pref_cats = {clean_text(c).lower() for c in user_profile.get("preferred_categories", []) if clean_text(c)}
        pref_genres = {clean_text(g).lower() for g in user_profile.get("preferred_genres", []) if clean_text(g)}
        liked_cats = {clean_text(c).lower() for c in user_profile.get("liked_categories", []) if clean_text(c)}
        search_terms = [clean_text(q).lower() for q in user_profile.get("search_history", []) if clean_text(q)]

        pref_set = pref_cats | pref_genres | liked_cats
        raw_scores: list[float] = []
        notes: dict[int, str] = {}

        for iid in candidate_item_ids:
            meta = self.item_meta.get(iid, {"tokens": set(), "text": "", "category": "General"})
            tokens = meta["tokens"]
            overlap = sorted(pref_set & tokens)
            search_hits = [q for q in search_terms[:10] if q and q in meta["text"]]

            score = 0.0
            if overlap:
                score += min(0.75, 0.45 + 0.15 * len(overlap))
            if search_hits:
                score += min(0.35, 0.25 + 0.05 * len(search_hits))

            raw_scores.append(min(1.0, score))
            if overlap:
                notes[iid] = f"Matches your preferred category/genre ({overlap[0].title()})"
            elif search_hits:
                notes[iid] = f"Matches your recent search interest ('{search_hits[0]}')"

        normed = min_max_normalize(np.array(raw_scores, dtype=float), default=0.0)
        # Preserve 0.0 if no item matched any preference at all
        if max(raw_scores, default=0.0) == 0.0:
            return {iid: 0.0 for iid in candidate_item_ids}, notes
        return {iid: float(normed[idx]) for idx, iid in enumerate(candidate_item_ids)}, notes

    def _effective_weights(
        self,
        user_id: int,
        user_history: dict[int, float] | None,
        has_preferences: bool,
        override_weights: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Adapt weights gracefully when user has cold-start or sparse interaction history."""
        w = self._normalize_weights(override_weights or self.weights)
        hist_count = len(user_history) if user_history else self.user_known_counts.get(user_id, 0)

        if hist_count == 0:
            # Cold-start user: reallocate collaborative weight to content, preference, popularity
            cf_w = w["collaborative"]
            w["collaborative"] = 0.0
            if has_preferences:
                w["preference"] += cf_w * 0.45
                w["content"] += cf_w * 0.30
                w["popularity"] += cf_w * 0.25
            else:
                w["popularity"] += cf_w * 0.70
                w["content"] += cf_w * 0.30
            return self._normalize_weights(w)

        if hist_count < 3:
            # Light-history user: dampen CF slightly in favor of content + preference
            shift = w["collaborative"] * 0.4
            w["collaborative"] -= shift
            w["content"] += shift * 0.6
            w["popularity"] += shift * 0.4
            return self._normalize_weights(w)

        return w

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating on [1.0, 5.0] by blending collaborative, content, and popularity estimates."""
        if not self.is_fitted:
            return self.global_mean
        cf_pred = (
            0.30 * self.user_cf.predict(user_id, item_id)
            + 0.30 * self.item_cf.predict(user_id, item_id)
            + 0.40 * self.svd.predict(user_id, item_id)
        )
        content_pred = self.content.predict(user_id, item_id)
        pop_pred = self.popularity.predict(user_id, item_id)
        pred = 0.55 * cf_pred + 0.25 * content_pred + 0.20 * pop_pred
        return float(np.clip(pred, 1.0, 5.0))

    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
        weights_override: dict[str, float] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Score candidates with normalized hybrid blending (compat interface)."""
        detailed = self._score_detailed(
            user_id=user_id,
            candidate_item_ids=candidate_item_ids,
            user_history=user_history,
            user_profile=user_profile,
            weights_override=weights_override,
        )
        return {
            iid: (info["score"], info["predicted_rating"], info["explanation"])
            for iid, info in detailed.items()
        }

    def _score_detailed(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
        weights_override: dict[str, float] | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Compute full component signals, normalized blend, predicted ratings, and explanations."""
        if not candidate_item_ids:
            return {}

        ucf_scores = self.user_cf.score_items_for_user(user_id, candidate_item_ids, user_history, user_profile)
        icf_scores = self.item_cf.score_items_for_user(user_id, candidate_item_ids, user_history, user_profile)
        svd_scores = self.svd.score_items_for_user(user_id, candidate_item_ids, user_history, user_profile)
        cnt_scores = self.content.score_items_for_user(user_id, candidate_item_ids, user_history, user_profile)
        pop_scores = self.popularity.score_items_for_user(user_id, candidate_item_ids, user_history, user_profile)
        pref_scores, pref_notes = self._compute_preference_scores(candidate_item_ids, user_profile)

        has_prefs = any(v > 0 for v in pref_scores.values())
        eff_w = self._effective_weights(user_id, user_history, has_prefs, weights_override)

        # Normalize blended collaborative score across candidate set
        cf_raw = np.array(
            [
                0.30 * ucf_scores[iid][0] + 0.30 * icf_scores[iid][0] + 0.40 * svd_scores[iid][0]
                for iid in candidate_item_ids
            ],
            dtype=float,
        )
        cf_norm = min_max_normalize(cf_raw, default=0.5)

        detailed: dict[int, dict[str, Any]] = {}
        for idx, iid in enumerate(candidate_item_ids):
            s_cf = float(cf_norm[idx])
            s_cnt = float(cnt_scores[iid][0])
            s_pop = float(pop_scores[iid][0])
            s_pref = float(pref_scores[iid])

            final_score = (
                eff_w["collaborative"] * s_cf
                + eff_w["content"] * s_cnt
                + eff_w["popularity"] * s_pop
                + eff_w["preference"] * s_pref
            )

            # Predicted rating blends CF predicted ratings + content + popularity
            cf_pred = 0.30 * ucf_scores[iid][1] + 0.30 * icf_scores[iid][1] + 0.40 * svd_scores[iid][1]
            pred_rating = float(
                np.clip(
                    (eff_w["collaborative"] * cf_pred)
                    + (eff_w["content"] * cnt_scores[iid][1])
                    + ((eff_w["popularity"] + eff_w["preference"]) * pop_scores[iid][1]),
                    1.0,
                    5.0,
                )
            )

            # Pick grounded explanation from strongest weighted contributor
            contribs = {
                "collaborative": eff_w["collaborative"] * s_cf,
                "content": eff_w["content"] * s_cnt,
                "popularity": eff_w["popularity"] * s_pop,
                "preference": eff_w["preference"] * s_pref,
            }
            top_driver = max(contribs, key=contribs.get)  # type: ignore[arg-type]

            if top_driver == "preference" and iid in pref_notes:
                expl = pref_notes[iid]
            elif top_driver == "content":
                expl = cnt_scores[iid][2]
            elif top_driver == "collaborative":
                # Choose specific explanation from highest sub-CF signal
                sub = {
                    "ucf": ucf_scores[iid][0],
                    "icf": icf_scores[iid][0],
                    "svd": svd_scores[iid][0],
                }
                best_sub = max(sub, key=sub.get)  # type: ignore[arg-type]
                expl = (
                    icf_scores[iid][2]
                    if best_sub == "icf"
                    else ucf_scores[iid][2]
                    if best_sub == "ucf"
                    else svd_scores[iid][2]
                )
            else:
                expl = pop_scores[iid][2]

            if iid in pref_notes and top_driver != "preference":
                expl = f"{expl} • {pref_notes[iid]}"

            detailed[iid] = {
                "score": float(final_score),
                "predicted_rating": round(pred_rating, 3),
                "explanation": expl,
                "signals": {
                    "collaborative": round(s_cf, 4),
                    "content": round(s_cnt, 4),
                    "popularity": round(s_pop, 4),
                    "preference": round(s_pref, 4),
                },
            }

        return detailed

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        domain: str | None = None,
        exclude_item_ids: set[int] | None = None,
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
        weights_override: dict[str, float] | None = None,
        apply_diversity: bool = True,
    ) -> list[RecommendationResult]:
        """Return diverse, deduplicated top-N hybrid recommendations with component signals."""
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

        detailed = self._score_detailed(
            user_id=user_id,
            candidate_item_ids=candidate_ids,
            user_history=user_history,
            user_profile=user_profile,
            weights_override=weights_override,
        )

        if not apply_diversity or self.diversity_penalty <= 0:
            ranked = sorted(detailed.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_n]
            return [
                RecommendationResult(
                    item_id=iid,
                    score=round(info["score"], 4),
                    predicted_rating=info["predicted_rating"],
                    algorithm=self.name,
                    explanation=info["explanation"],
                    signals=info["signals"],
                )
                for iid, info in ranked
            ]

        # Greedy category-diversity re-ranking to prevent repetitive category saturation
        remaining = dict(detailed)
        cat_counts: dict[str, int] = {}
        selected: list[RecommendationResult] = []

        while remaining and len(selected) < top_n:
            best_iid = None
            best_adj = -1e9
            for iid, info in remaining.items():
                cat = self.item_meta.get(iid, {}).get("category", "General")
                adj_score = info["score"] - self.diversity_penalty * cat_counts.get(cat, 0)
                if adj_score > best_adj:
                    best_adj = adj_score
                    best_iid = iid
            if best_iid is None:
                break
            info = remaining.pop(best_iid)
            cat = self.item_meta.get(best_iid, {}).get("category", "General")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            selected.append(
                RecommendationResult(
                    item_id=best_iid,
                    score=round(info["score"], 4),
                    predicted_rating=info["predicted_rating"],
                    algorithm=self.name,
                    explanation=info["explanation"],
                    signals=info["signals"],
                )
            )
        return selected

    def similar_items(
        self,
        item_id: int,
        top_n: int = 10,
        same_domain_only: bool = True,
    ) -> list[RecommendationResult]:
        """Blend Item-CF and Content-Based similarity to recommend similar items (handles cold-start items)."""
        if not self.is_fitted or item_id not in self.item_id_to_idx:
            return []

        cf_sim = {iid: (sim, expl) for iid, sim, expl in self.item_cf.similar_items(item_id, top_n=50, same_domain_only=same_domain_only)}
        cnt_sim = {iid: (sim, expl) for iid, sim, expl in self.content.similar_items(item_id, top_n=50, same_domain_only=same_domain_only)}

        all_cands = set(cf_sim.keys()) | set(cnt_sim.keys())
        scored: list[RecommendationResult] = []
        for cid in all_cands:
            c_cf, expl_cf = cf_sim.get(cid, (0.0, ""))
            c_cnt, expl_cnt = cnt_sim.get(cid, (0.0, ""))
            # Blend 45% Item-CF + 55% Content similarity (content ensures cold-start items still match)
            blend = 0.45 * c_cf + 0.55 * c_cnt
            expl = expl_cnt if c_cnt >= c_cf and expl_cnt else (expl_cf or expl_cnt)
            pred_r = self.popularity.predict(0, cid)
            scored.append(
                RecommendationResult(
                    item_id=cid,
                    score=round(float(blend), 4),
                    predicted_rating=round(pred_r, 3),
                    algorithm="hybrid_similarity",
                    explanation=expl,
                    signals={"item_cf": round(c_cf, 4), "content": round(c_cnt, 4)},
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_n]
