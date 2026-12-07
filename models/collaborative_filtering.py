"""User-Based and Item-Based Collaborative Filtering recommenders."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from models.base import BaseRecommender
from utils.helpers import min_max_normalize


class UserBasedCFRecommender(BaseRecommender):
    """User-Based Collaborative Filtering with mean-centered cosine similarity."""

    name = "user_cf"

    def __init__(self, n_neighbors: int = 30, min_overlap: int = 2) -> None:
        super().__init__()
        self.n_neighbors = n_neighbors
        self.min_overlap = min_overlap
        self.user_ids: list[int] = []
        self.user_id_to_idx: dict[int, int] = {}
        self.rating_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.centered_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.user_means: np.ndarray = np.empty((0,), dtype=np.float64)
        self.user_sim_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.item_means: dict[int, float] = {}

    def fit(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> "UserBasedCFRecommender":
        """Build user-item matrix, mean-center observed ratings, and compute user similarities."""
        self._register_items(items_df, ratings_df)
        if ratings_df.empty:
            self.rating_matrix = np.empty((0, len(self.item_ids)), dtype=np.float64)
            self.centered_matrix = self.rating_matrix.copy()
            self.user_sim_matrix = np.empty((0, 0), dtype=np.float64)
            self.is_fitted = True
            return self

        self.user_ids = sorted(ratings_df["user_id"].astype(int).unique().tolist())
        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(self.user_ids)}

        n_u = len(self.user_ids)
        n_i = len(self.item_ids)
        mat = np.zeros((n_u, n_i), dtype=np.float64)

        for row in ratings_df.itertuples(index=False):
            u_idx = self.user_id_to_idx.get(int(row.user_id))
            i_idx = self.item_id_to_idx.get(int(row.item_id))
            if u_idx is not None and i_idx is not None:
                mat[u_idx, i_idx] = float(row.rating)

        self.rating_matrix = mat
        observed = mat > 0
        counts = observed.sum(axis=1)
        sums = mat.sum(axis=1)
        self.user_means = np.where(counts > 0, sums / np.maximum(counts, 1), self.global_mean)

        centered = np.where(observed, mat - self.user_means[:, None], 0.0)
        self.centered_matrix = centered

        sim = cosine_similarity(centered)
        np.fill_diagonal(sim, 0.0)
        # Shrink similarity when co-rated item overlap is very small
        obs_float = observed.astype(np.float64)
        overlap = obs_float @ obs_float.T
        shrinkage = np.minimum(overlap / max(1, self.min_overlap * 2), 1.0)
        self.user_sim_matrix = sim * shrinkage

        item_obs = observed.sum(axis=0)
        item_sums = mat.sum(axis=0)
        for i_idx, iid in enumerate(self.item_ids):
            self.item_means[iid] = (
                float(item_sums[i_idx] / item_obs[i_idx])
                if item_obs[i_idx] > 0
                else self.global_mean
            )

        self.is_fitted = True
        return self

    def _compute_dynamic_similarities(
        self,
        user_id: int,
        user_history: dict[int, float] | None,
    ) -> tuple[np.ndarray, float]:
        """Return (similarity vector over training users, active user's mean rating)."""
        if user_id in self.user_id_to_idx and not user_history:
            u_idx = self.user_id_to_idx[user_id]
            return self.user_sim_matrix[u_idx], float(self.user_means[u_idx])

        # Build combined vector from existing training ratings + live user_history
        vec = np.zeros(len(self.item_ids), dtype=np.float64)
        if user_id in self.user_id_to_idx:
            vec = self.rating_matrix[self.user_id_to_idx[user_id]].copy()
        if user_history:
            for iid, r in user_history.items():
                i_idx = self.item_id_to_idx.get(int(iid))
                if i_idx is not None:
                    vec[i_idx] = float(r)

        obs = vec > 0
        if not np.any(obs) or self.centered_matrix.shape[0] == 0:
            return np.zeros(len(self.user_ids), dtype=np.float64), self.global_mean

        u_mean = float(vec[obs].mean())
        centered_vec = np.where(obs, vec - u_mean, 0.0).reshape(1, -1)
        sims = cosine_similarity(centered_vec, self.centered_matrix)[0]
        overlap = (self.rating_matrix > 0) @ obs.astype(np.float64)
        sims = sims * np.minimum(overlap / max(1, self.min_overlap * 2), 1.0)

        if user_id in self.user_id_to_idx:
            sims[self.user_id_to_idx[user_id]] = 0.0
        return sims, u_mean

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for (user_id, item_id) using top-K similar users."""
        if not self.is_fitted or item_id not in self.item_id_to_idx:
            return self.global_mean
        if user_id not in self.user_id_to_idx:
            return self.item_means.get(item_id, self.global_mean)

        u_idx = self.user_id_to_idx[user_id]
        i_idx = self.item_id_to_idx[item_id]
        sims = self.user_sim_matrix[u_idx]
        u_mean = float(self.user_means[u_idx])

        rated_mask = self.rating_matrix[:, i_idx] > 0
        if not np.any(rated_mask):
            return float(np.clip(u_mean, 1.0, 5.0))

        cand_indices = np.where(rated_mask)[0]
        cand_sims = sims[cand_indices]
        pos_mask = cand_sims > 0
        if not np.any(pos_mask):
            return float(np.clip(0.5 * u_mean + 0.5 * self.item_means.get(item_id, self.global_mean), 1.0, 5.0))

        cand_indices = cand_indices[pos_mask]
        cand_sims = cand_sims[pos_mask]
        if len(cand_sims) > self.n_neighbors:
            top_order = np.argsort(cand_sims)[-self.n_neighbors:]
            cand_indices = cand_indices[top_order]
            cand_sims = cand_sims[top_order]

        denom = np.abs(cand_sims).sum()
        if denom <= 1e-9:
            return float(np.clip(u_mean, 1.0, 5.0))

        pred = u_mean + float(np.dot(cand_sims, self.centered_matrix[cand_indices, i_idx]) / denom)
        return float(np.clip(pred, 1.0, 5.0))

    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Score candidate items via neighbor-weighted residual ratings."""
        if not candidate_item_ids:
            return {}

        sims, u_mean = self._compute_dynamic_similarities(user_id, user_history)
        has_neighbors = self.rating_matrix.shape[0] > 0 and np.any(sims > 0)

        raw_preds: list[float] = []
        valid_ids: list[int] = []
        explanations: dict[int, str] = {}

        for iid in candidate_item_ids:
            i_idx = self.item_id_to_idx.get(iid)
            if i_idx is None or not has_neighbors:
                fallback = self.item_means.get(iid, self.global_mean)
                raw_preds.append(fallback)
                valid_ids.append(iid)
                explanations[iid] = "Fallback rating estimate (awaiting more overlapping user history)"
                continue

            rated_mask = self.rating_matrix[:, i_idx] > 0
            cand_indices = np.where(rated_mask & (sims > 0))[0]
            if cand_indices.size == 0:
                fallback = 0.5 * u_mean + 0.5 * self.item_means.get(iid, self.global_mean)
                raw_preds.append(fallback)
                valid_ids.append(iid)
                explanations[iid] = f"Estimated from your average rating ({u_mean:.2f}★) and item baseline"
                continue

            cand_sims = sims[cand_indices]
            if cand_sims.size > self.n_neighbors:
                top_order = np.argsort(cand_sims)[-self.n_neighbors:]
                cand_indices = cand_indices[top_order]
                cand_sims = cand_sims[top_order]

            denom = np.abs(cand_sims).sum()
            pred = u_mean + float(np.dot(cand_sims, self.centered_matrix[cand_indices, i_idx]) / max(denom, 1e-9))
            pred = float(np.clip(pred, 1.0, 5.0))
            top_sim = float(cand_sims.max())
            raw_preds.append(pred)
            valid_ids.append(iid)
            explanations[iid] = (
                f"Liked by {len(cand_indices)} users with similar interests "
                f"(top user similarity {top_sim:.2f}, predicted {pred:.2f}★)"
            )

        norm_scores = min_max_normalize(np.array(raw_preds, dtype=float), default=0.5)
        return {
            iid: (float(norm_scores[idx]), float(np.clip(raw_preds[idx], 1.0, 5.0)), explanations[iid])
            for idx, iid in enumerate(valid_ids)
        }


class ItemBasedCFRecommender(BaseRecommender):
    """Item-Based Collaborative Filtering using mean-centered item cosine similarity."""

    name = "item_cf"

    def __init__(self, n_neighbors: int = 25, min_overlap: int = 2) -> None:
        super().__init__()
        self.n_neighbors = n_neighbors
        self.min_overlap = min_overlap
        self.user_ids: list[int] = []
        self.user_id_to_idx: dict[int, int] = {}
        self.rating_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.item_sim_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.item_means: np.ndarray = np.empty((0,), dtype=np.float64)
        self.item_titles: dict[int, str] = {}

    def fit(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> "ItemBasedCFRecommender":
        """Build item-item similarity matrix from user-mean-centered ratings."""
        self._register_items(items_df, ratings_df)
        self.item_titles = dict(
            zip(self.items_df["item_id"].astype(int), self.items_df["title"].astype(str))
        )

        n_i = len(self.item_ids)
        if ratings_df.empty or n_i == 0:
            self.rating_matrix = np.empty((0, n_i), dtype=np.float64)
            self.item_sim_matrix = np.zeros((n_i, n_i), dtype=np.float64)
            self.item_means = np.full(n_i, self.global_mean, dtype=np.float64)
            self.is_fitted = True
            return self

        self.user_ids = sorted(ratings_df["user_id"].astype(int).unique().tolist())
        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(self.user_ids)}

        mat = np.zeros((len(self.user_ids), n_i), dtype=np.float64)
        for row in ratings_df.itertuples(index=False):
            u_idx = self.user_id_to_idx.get(int(row.user_id))
            i_idx = self.item_id_to_idx.get(int(row.item_id))
            if u_idx is not None and i_idx is not None:
                mat[u_idx, i_idx] = float(row.rating)

        self.rating_matrix = mat
        obs = mat > 0
        u_counts = obs.sum(axis=1)
        u_means = np.where(u_counts > 0, mat.sum(axis=1) / np.maximum(u_counts, 1), self.global_mean)
        centered = np.where(obs, mat - u_means[:, None], 0.0)

        sim = cosine_similarity(centered.T)
        np.fill_diagonal(sim, 0.0)
        obs_float = obs.astype(np.float64)
        overlap = obs_float.T @ obs_float
        sim = sim * np.minimum(overlap / max(1, self.min_overlap * 2), 1.0)
        self.item_sim_matrix = sim

        i_counts = obs.sum(axis=0)
        self.item_means = np.where(
            i_counts > 0, mat.sum(axis=0) / np.maximum(i_counts, 1), self.global_mean
        )
        self.is_fitted = True
        return self

    def similar_items(
        self,
        item_id: int,
        top_n: int = 10,
        same_domain_only: bool = False,
    ) -> list[tuple[int, float, str]]:
        """Return top-N items most similar to `item_id` based on collaborative patterns."""
        if not self.is_fitted or item_id not in self.item_id_to_idx:
            return []
        i_idx = self.item_id_to_idx[item_id]
        sims = self.item_sim_matrix[i_idx]
        target_domain = self.item_domain_map.get(item_id, "")
        target_title = self.item_titles.get(item_id, f"Item {item_id}")

        order = np.argsort(sims)[::-1]
        out: list[tuple[int, float, str]] = []
        for idx in order:
            if idx == i_idx:
                continue
            sim_val = float(sims[idx])
            if sim_val <= 0:
                break
            cand_id = self.item_ids[idx]
            if same_domain_only and self.item_domain_map.get(cand_id) != target_domain:
                continue
            out.append(
                (
                    cand_id,
                    round(sim_val, 4),
                    f"Frequently enjoyed by the same users who liked '{target_title}' (CF similarity {sim_val:.2f})",
                )
            )
            if len(out) >= top_n:
                break
        return out

    def _resolve_user_history(
        self,
        user_id: int,
        user_history: dict[int, float] | None,
    ) -> dict[int, float]:
        """Combine stored matrix ratings with live user_history."""
        history: dict[int, float] = {}
        if user_id in self.user_id_to_idx:
            row = self.rating_matrix[self.user_id_to_idx[user_id]]
            for idx in np.where(row > 0)[0]:
                history[self.item_ids[idx]] = float(row[idx])
        if user_history:
            for iid, r in user_history.items():
                history[int(iid)] = float(r)
        return history

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for (user_id, item_id) using user's rated similar items."""
        if not self.is_fitted or item_id not in self.item_id_to_idx:
            return self.global_mean
        i_idx = self.item_id_to_idx[item_id]
        history = self._resolve_user_history(user_id, None)
        if not history:
            return float(np.clip(self.item_means[i_idx], 1.0, 5.0))

        pairs: list[tuple[float, float]] = []
        for rated_iid, r_val in history.items():
            if rated_iid == item_id or rated_iid not in self.item_id_to_idx:
                continue
            sim = float(self.item_sim_matrix[i_idx, self.item_id_to_idx[rated_iid]])
            if sim > 0:
                pairs.append((sim, r_val))

        if not pairs:
            return float(np.clip(self.item_means[i_idx], 1.0, 5.0))

        pairs.sort(key=lambda x: x[0], reverse=True)
        pairs = pairs[: self.n_neighbors]
        sims_arr = np.array([p[0] for p in pairs])
        rats_arr = np.array([p[1] for p in pairs])
        pred = float(np.dot(sims_arr, rats_arr) / max(sims_arr.sum(), 1e-9))
        return float(np.clip(pred, 1.0, 5.0))

    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Score candidates from similarity to items the user rated positively."""
        if not candidate_item_ids:
            return {}

        history = self._resolve_user_history(user_id, user_history)
        rated_indices = [
            (self.item_id_to_idx[iid], r_val, iid)
            for iid, r_val in history.items()
            if iid in self.item_id_to_idx
        ]

        raw_preds: list[float] = []
        valid_ids: list[int] = []
        explanations: dict[int, str] = {}

        for iid in candidate_item_ids:
            i_idx = self.item_id_to_idx.get(iid)
            if i_idx is None or not rated_indices:
                base = float(self.item_means[i_idx]) if i_idx is not None else self.global_mean
                raw_preds.append(base)
                valid_ids.append(iid)
                explanations[iid] = "Item baseline score (awaiting user item ratings)"
                continue

            best_sim = -1.0
            best_anchor_title = ""
            best_anchor_rating = 0.0
            sims_list: list[float] = []
            rats_list: list[float] = []

            for r_idx, r_val, r_iid in rated_indices:
                sim = float(self.item_sim_matrix[i_idx, r_idx])
                if sim > 0:
                    sims_list.append(sim)
                    rats_list.append(r_val)
                    if r_val >= 3.5 and sim > best_sim:
                        best_sim = sim
                        best_anchor_title = self.item_titles.get(r_iid, f"Item {r_iid}")
                        best_anchor_rating = r_val

            if not sims_list:
                base = float(self.item_means[i_idx])
                raw_preds.append(base)
                valid_ids.append(iid)
                explanations[iid] = "Estimated from community item average"
                continue

            order = np.argsort(sims_list)[::-1][: self.n_neighbors]
            top_sims = np.array([sims_list[k] for k in order])
            top_rats = np.array([rats_list[k] for k in order])
            pred = float(np.clip(np.dot(top_sims, top_rats) / max(top_sims.sum(), 1e-9), 1.0, 5.0))
            raw_preds.append(pred)
            valid_ids.append(iid)

            if best_anchor_title:
                explanations[iid] = (
                    f"Similar to '{best_anchor_title}' which you rated {best_anchor_rating:.1f}★ "
                    f"(item similarity {best_sim:.2f})"
                )
            else:
                explanations[iid] = f"Based on your interaction history (predicted {pred:.2f}★)"

        norm_scores = min_max_normalize(np.array(raw_preds, dtype=float), default=0.5)
        return {
            iid: (float(norm_scores[idx]), float(np.clip(raw_preds[idx], 1.0, 5.0)), explanations[iid])
            for idx, iid in enumerate(valid_ids)
        }
