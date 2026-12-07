"""Content-Based Filtering using TF-IDF item representations and cosine similarity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models.base import BaseRecommender
from utils.helpers import clean_text, min_max_normalize


class ContentBasedRecommender(BaseRecommender):
    """TF-IDF + metadata cosine similarity recommender for personalized and cold-start items."""

    name = "content_based"

    def __init__(self, max_features: int = 5000) -> None:
        super().__init__()
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
        )
        self.tfidf_matrix: Any = None
        self.feature_names: np.ndarray = np.empty((0,), dtype=str)
        self.item_titles: dict[int, str] = {}
        self.user_histories: dict[int, dict[int, float]] = {}
        self._user_profile_cache: dict[int, tuple[np.ndarray | None, float]] = {}

    @staticmethod
    def _build_item_document(row: pd.Series) -> str:
        """Assemble weighted text document from title, creator, category, genres, tags, description."""
        title = clean_text(row.get("title", ""))
        creator = clean_text(row.get("creator", ""))
        category = clean_text(row.get("category", ""))
        genres = clean_text(row.get("genres", "")).replace("|", " ")
        tags = clean_text(row.get("tags", ""))
        desc = clean_text(row.get("description", ""))
        domain = clean_text(row.get("domain", ""))
        # Repeat category & genres to give structured taxonomy higher TF weight
        return f"{domain} {title} {creator} {category} {category} {genres} {genres} {tags} {desc}"

    def fit(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> "ContentBasedRecommender":
        """Fit TF-IDF vectorizer over item catalog and cache user rating histories."""
        self._register_items(items_df, ratings_df)
        self.item_titles = dict(
            zip(self.items_df["item_id"].astype(int), self.items_df["title"].astype(str))
        )

        if self.items_df.empty:
            self.is_fitted = True
            return self

        docs = self.items_df.apply(self._build_item_document, axis=1).tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(docs)
        self.feature_names = self.vectorizer.get_feature_names_out()

        self.user_histories = {}
        self._user_profile_cache = {}
        if not ratings_df.empty:
            for row in ratings_df.itertuples(index=False):
                uid = int(row.user_id)
                iid = int(row.item_id)
                self.user_histories.setdefault(uid, {})[iid] = float(row.rating)

        self.is_fitted = True
        return self

    def _shared_terms(self, idx_a: int, idx_b: int, top_k: int = 3) -> list[str]:
        """Extract top shared TF-IDF keywords between two item vectors."""
        if self.tfidf_matrix is None or self.feature_names.size == 0:
            return []
        vec_a = self.tfidf_matrix[idx_a].toarray()[0]
        vec_b = self.tfidf_matrix[idx_b].toarray()[0]
        prod = vec_a * vec_b
        nz = np.where(prod > 0)[0]
        if nz.size == 0:
            return []
        top_idx = nz[np.argsort(prod[nz])[::-1][:top_k]]
        return [str(self.feature_names[k]) for k in top_idx]

    def similar_items(
        self,
        item_id: int,
        top_n: int = 10,
        same_domain_only: bool = True,
    ) -> list[tuple[int, float, str]]:
        """Find content-similar items via TF-IDF cosine similarity."""
        if not self.is_fitted or item_id not in self.item_id_to_idx or self.tfidf_matrix is None:
            return []
        idx = self.item_id_to_idx[item_id]
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix)[0]
        target_domain = self.item_domain_map.get(item_id, "")
        target_title = self.item_titles.get(item_id, f"Item {item_id}")

        order = np.argsort(sims)[::-1]
        results: list[tuple[int, float, str]] = []
        for cand_idx in order:
            if cand_idx == idx:
                continue
            cand_id = self.item_ids[cand_idx]
            if same_domain_only and self.item_domain_map.get(cand_id) != target_domain:
                continue
            sim_val = float(sims[cand_idx])
            if sim_val <= 0:
                continue
            terms = self._shared_terms(idx, cand_idx, top_k=3)
            term_note = f" (shared attributes: {', '.join(terms)})" if terms else ""
            results.append(
                (
                    cand_id,
                    round(sim_val, 4),
                    f"Content similarity {sim_val:.2f} to '{target_title}'{term_note}",
                )
            )
            if len(results) >= top_n:
                break
        return results

    def _build_user_profile_vector(
        self,
        user_id: int,
        user_history: dict[int, float] | None,
        user_profile: dict[str, Any] | None,
    ) -> tuple[np.ndarray | None, list[tuple[int, float]]]:
        """Build a weighted TF-IDF preference vector from rated items + explicit profile."""
        if self.tfidf_matrix is None:
            return None, []

        merged_hist = dict(self.user_histories.get(user_id, {}))
        if user_history:
            merged_hist.update({int(k): float(v) for k, v in user_history.items()})

        n_features = self.tfidf_matrix.shape[1]
        profile_vec = np.zeros(n_features, dtype=np.float64)
        positive_anchors: list[tuple[int, float]] = []

        valid_pairs = [
            (self.item_id_to_idx[iid], float(rating), iid)
            for iid, rating in merged_hist.items()
            if iid in self.item_id_to_idx and float(rating) > 2.5
        ]
        total_weight = 0.0
        if valid_pairs:
            indices = [p[0] for p in valid_pairs]
            weights = np.array([p[1] - 2.5 for p in valid_pairs], dtype=np.float64)
            total_weight = float(weights.sum())
            profile_vec = np.asarray(weights @ self.tfidf_matrix[indices]).ravel()
            positive_anchors = [(p[2], p[1]) for p in valid_pairs]

        # Incorporate onboarding categories, genres, and recent search queries
        if user_profile:
            pref_tokens = (
                list(user_profile.get("preferred_categories", []))
                + list(user_profile.get("preferred_genres", []))
                + list(user_profile.get("search_history", []))
            )
            pref_text = " ".join(clean_text(t) for t in pref_tokens if clean_text(t))
            if pref_text:
                pref_vec = self.vectorizer.transform([pref_text]).toarray()[0]
                pref_weight = 1.5 if total_weight == 0 else max(0.35 * total_weight, 0.5)
                profile_vec += pref_weight * pref_vec
                total_weight += pref_weight

        if total_weight <= 0 or np.linalg.norm(profile_vec) == 0:
            return None, positive_anchors

        profile_vec = profile_vec / np.linalg.norm(profile_vec)
        positive_anchors.sort(key=lambda x: x[1], reverse=True)
        return profile_vec, positive_anchors

    def predict(self, user_id: int, item_id: int) -> float:
        """Estimate rating from TF-IDF similarity to user's content profile."""
        if not self.is_fitted or item_id not in self.item_id_to_idx:
            return self.global_mean
        if user_id in self._user_profile_cache:
            vec, user_mean = self._user_profile_cache[user_id]
        else:
            vec, anchors = self._build_user_profile_vector(user_id, None, None)
            user_mean = float(np.mean([r for _, r in anchors])) if anchors else self.global_mean
            self._user_profile_cache[user_id] = (vec, user_mean)
        if vec is None:
            return self.global_mean
        idx = self.item_id_to_idx[item_id]
        sim = float(self.tfidf_matrix[idx].dot(vec)[0])
        pred = np.clip(user_mean - 0.6 + sim * 2.2, 1.0, 5.0)
        return float(pred)

    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Score candidates by cosine similarity to user's TF-IDF profile."""
        if not candidate_item_ids:
            return {}

        profile_vec, anchors = self._build_user_profile_vector(
            user_id, user_history, user_profile
        )
        if profile_vec is None or self.tfidf_matrix is None:
            return {
                iid: (0.5, self.global_mean, "Neutral content score (add preferences or ratings to personalize)")
                for iid in candidate_item_ids
            }

        cand_indices = [
            self.item_id_to_idx[iid]
            for iid in candidate_item_ids
            if iid in self.item_id_to_idx
        ]
        if not cand_indices:
            return {}

        sims = cosine_similarity(
            profile_vec.reshape(1, -1), self.tfidf_matrix[cand_indices]
        )[0]
        norm_scores = min_max_normalize(sims, default=0.5)
        user_mean = float(np.mean([r for _, r in anchors])) if anchors else self.global_mean

        # Find best matching anchor item for each candidate when anchors exist
        anchor_indices = [self.item_id_to_idx[iid] for iid, _ in anchors[:8] if iid in self.item_id_to_idx]
        anchor_titles = [self.item_titles.get(iid, "") for iid, _ in anchors[:8] if iid in self.item_id_to_idx]
        anchor_sims = (
            cosine_similarity(self.tfidf_matrix[cand_indices], self.tfidf_matrix[anchor_indices])
            if anchor_indices
            else None
        )

        results: dict[int, tuple[float, float, str]] = {}
        valid_ids = [iid for iid in candidate_item_ids if iid in self.item_id_to_idx]

        for pos, iid in enumerate(valid_ids):
            sim_val = float(sims[pos])
            pred = float(np.clip(user_mean - 0.5 + sim_val * 2.0, 1.0, 5.0))
            if anchor_sims is not None and anchor_sims.shape[1] > 0:
                best_col = int(np.argmax(anchor_sims[pos]))
                best_anchor_title = anchor_titles[best_col]
                terms = self._shared_terms(cand_indices[pos], anchor_indices[best_col], top_k=3)
                term_note = f" via topics: {', '.join(terms)}" if terms else ""
                expl = (
                    f"Similar to '{best_anchor_title}' you enjoyed "
                    f"(content match {sim_val:.2f}{term_note})"
                )
            else:
                expl = f"Matches your preferred categories & search interests (content score {sim_val:.2f})"
            results[iid] = (float(norm_scores[pos]), pred, expl)

        return results
