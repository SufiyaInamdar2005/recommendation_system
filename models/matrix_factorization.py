"""Matrix Factorization recommender using Singular Value Decomposition (TruncatedSVD)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from models.base import BaseRecommender
from utils.helpers import min_max_normalize


class SVDRecommender(BaseRecommender):
    """Regularized bias + TruncatedSVD latent-factor matrix factorization recommender."""

    name = "svd"

    def __init__(self, n_factors: int = 32, reg_bias: float = 5.0, random_state: int = 42) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.reg_bias = reg_bias
        self.random_state = random_state

        self.user_ids: list[int] = []
        self.user_id_to_idx: dict[int, int] = {}
        self.user_biases: np.ndarray = np.empty((0,), dtype=np.float64)
        self.item_biases: np.ndarray = np.empty((0,), dtype=np.float64)
        self.user_factors: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.item_factors: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.effective_k: int = 0
        self.svd_model: TruncatedSVD | None = None

    def fit(self, items_df: pd.DataFrame, ratings_df: pd.DataFrame) -> "SVDRecommender":
        """Factorize residual user-item matrix into latent user and item factors."""
        self._register_items(items_df, ratings_df)
        n_i = len(self.item_ids)
        if ratings_df.empty or n_i == 0:
            self.item_biases = np.zeros(n_i, dtype=np.float64)
            self.item_factors = np.zeros((n_i, 1), dtype=np.float64)
            self.is_fitted = True
            return self

        self.user_ids = sorted(ratings_df["user_id"].astype(int).unique().tolist())
        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        n_u = len(self.user_ids)

        mat = np.zeros((n_u, n_i), dtype=np.float64)
        for row in ratings_df.itertuples(index=False):
            u_idx = self.user_id_to_idx.get(int(row.user_id))
            i_idx = self.item_id_to_idx.get(int(row.item_id))
            if u_idx is not None and i_idx is not None:
                mat[u_idx, i_idx] = float(row.rating)

        obs = mat > 0
        # Compute regularized item & user biases around global_mean
        i_counts = obs.sum(axis=0)
        i_sums = np.where(obs, mat - self.global_mean, 0.0).sum(axis=0)
        self.item_biases = i_sums / (i_counts + self.reg_bias)

        u_counts = obs.sum(axis=1)
        u_sums = np.where(obs, mat - self.global_mean - self.item_biases[None, :], 0.0).sum(axis=1)
        self.user_biases = u_sums / (u_counts + self.reg_bias)

        residual = np.where(
            obs,
            mat - self.global_mean - self.user_biases[:, None] - self.item_biases[None, :],
            0.0,
        )

        max_k = max(1, min(self.n_factors, n_u - 1, n_i - 1))
        self.effective_k = max_k
        svd = TruncatedSVD(n_components=max_k, random_state=self.random_state)
        self.user_factors = svd.fit_transform(residual)  # (n_u, k) = U * Sigma
        self.item_factors = svd.components_.T            # (n_i, k) = V
        self.svd_model = svd

        self.is_fitted = True
        return self

    def _fold_in_user(self, user_history: dict[int, float]) -> tuple[float, np.ndarray]:
        """Project a live user's ratings into the learned item latent space via Ridge."""
        valid = [
            (self.item_id_to_idx[iid], float(r))
            for iid, r in user_history.items()
            if iid in self.item_id_to_idx
        ]
        if not valid or self.item_factors.size == 0:
            return 0.0, np.zeros(self.effective_k or 1, dtype=np.float64)

        indices = np.array([p[0] for p in valid], dtype=int)
        ratings = np.array([p[1] for p in valid], dtype=float)
        u_bias = float(np.mean(ratings - self.global_mean - self.item_biases[indices]))
        residuals = ratings - self.global_mean - u_bias - self.item_biases[indices]

        v_sub = self.item_factors[indices]  # (m, k)
        # Closed-form ridge regression: (V^T V + lambda I)^-1 V^T r
        k = v_sub.shape[1]
        gram = v_sub.T @ v_sub + 2.0 * np.eye(k)
        u_vec = np.linalg.solve(gram, v_sub.T @ residuals)
        return u_bias, u_vec

    def predict(self, user_id: int, item_id: int) -> float:
        """Reconstruct predicted rating for (user_id, item_id)."""
        if not self.is_fitted or item_id not in self.item_id_to_idx:
            return self.global_mean
        i_idx = self.item_id_to_idx[item_id]
        if user_id not in self.user_id_to_idx:
            return float(np.clip(self.global_mean + self.item_biases[i_idx], 1.0, 5.0))

        u_idx = self.user_id_to_idx[user_id]
        raw = (
            self.global_mean
            + self.user_biases[u_idx]
            + self.item_biases[i_idx]
            + float(np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
        )
        return float(np.clip(raw, 1.0, 5.0))

    def score_items_for_user(
        self,
        user_id: int,
        candidate_item_ids: list[int],
        user_history: dict[int, float] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, tuple[float, float, str]]:
        """Score candidate items by reconstructing latent factor ratings."""
        if not candidate_item_ids:
            return {}

        if user_history:
            u_bias, u_vec = self._fold_in_user(user_history)
            used_live = True
        elif user_id in self.user_id_to_idx:
            u_idx = self.user_id_to_idx[user_id]
            u_bias = float(self.user_biases[u_idx])
            u_vec = self.user_factors[u_idx]
            used_live = False
        else:
            u_bias = 0.0
            u_vec = np.zeros(self.effective_k or 1, dtype=np.float64)
            used_live = False

        raw_preds: list[float] = []
        valid_ids: list[int] = []
        for iid in candidate_item_ids:
            i_idx = self.item_id_to_idx.get(iid)
            if i_idx is None:
                raw_preds.append(self.global_mean)
            else:
                pred = (
                    self.global_mean
                    + u_bias
                    + float(self.item_biases[i_idx])
                    + float(np.dot(u_vec, self.item_factors[i_idx]))
                )
                raw_preds.append(float(np.clip(pred, 1.0, 5.0)))
            valid_ids.append(iid)

        norm_scores = min_max_normalize(np.array(raw_preds, dtype=float), default=0.5)
        mode_note = "adaptive latent profile" if used_live else "learned user factors"
        return {
            iid: (
                float(norm_scores[idx]),
                float(raw_preds[idx]),
                f"Strong latent preference match ({self.effective_k}-factor SVD {mode_note}, predicted {raw_preds[idx]:.2f}★)",
            )
            for idx, iid in enumerate(valid_ids)
        }
