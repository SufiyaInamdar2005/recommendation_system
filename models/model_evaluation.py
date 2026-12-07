"""Objective offline evaluation suite for all six recommendation algorithms."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from config import EVAL_RESULTS_DIR
from models.base import BaseRecommender
from models.collaborative_filtering import ItemBasedCFRecommender, UserBasedCFRecommender
from models.content_based import ContentBasedRecommender
from models.hybrid import HybridRecommender
from models.matrix_factorization import SVDRecommender
from models.popularity import PopularityRecommender
from utils.helpers import get_logger

logger = get_logger("recsys.evaluation")


def compute_rmse_mae(
    model: BaseRecommender,
    test_df: pd.DataFrame,
) -> tuple[float, float]:
    """Compute RMSE and MAE on held-out test ratings."""
    if test_df.empty:
        return 0.0, 0.0
    preds = np.array(
        [model.predict(int(r.user_id), int(r.item_id)) for r in test_df.itertuples(index=False)],
        dtype=float,
    )
    actuals = test_df["rating"].to_numpy(dtype=float)
    err = preds - actuals
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return round(rmse, 4), round(mae, 4)


def precision_recall_f1_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> tuple[float, float, float]:
    """Compute Precision@K, Recall@K, and F1@K for a single user."""
    if k <= 0 or not relevant:
        return 0.0, 0.0, 0.0
    top_k = recommended[:k]
    hits = sum(1 for iid in top_k if iid in relevant)
    prec = hits / k
    rec = hits / len(relevant)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def average_precision_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Compute Average Precision at K (AP@K)."""
    if k <= 0 or not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = 0
    sum_prec = 0.0
    for idx, iid in enumerate(top_k, start=1):
        if iid in relevant:
            hits += 1
            sum_prec += hits / idx
    return sum_prec / min(len(relevant), k)


def ndcg_at_k(
    recommended: list[int],
    relevant_grades: dict[int, float],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at K using graded relevance."""
    if k <= 0 or not relevant_grades:
        return 0.0
    top_k = recommended[:k]
    dcg = 0.0
    for idx, iid in enumerate(top_k, start=1):
        rel = relevant_grades.get(iid, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(idx + 1)

    ideal_rels = sorted(relevant_grades.values(), reverse=True)[:k]
    idcg = sum(
        (2.0 ** rel - 1.0) / math.log2(idx + 1)
        for idx, rel in enumerate(ideal_rels, start=1)
        if rel > 0
    )
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_model(
    model: BaseRecommender,
    items_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    content_model: ContentBasedRecommender,
    k: int = 10,
    max_eval_users: int = 120,
    relevance_threshold: float = 3.5,
    n_negative_samples: int = 99,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a fitted recommender on rating accuracy, ranking quality, coverage, diversity, novelty, and popularity bias.

    Ranking evaluation uses leave-test-out candidate ranking against sampled
    unobserved negative items (standard evaluation that avoids assuming all
    unobserved catalog items are confirmed dislikes), while excluding all
    training items to prevent data leakage.
    """
    rmse, mae = compute_rmse_mae(model, test_df)

    train_user_items = (
        train_df.groupby("user_id")["item_id"].apply(set).to_dict()
        if not train_df.empty
        else {}
    )
    item_counts = train_df["item_id"].value_counts().to_dict()
    total_train_interactions = max(1, len(train_df))
    mean_pop = float(np.mean(list(item_counts.values()))) if item_counts else 1.0
    all_item_ids = items_df["item_id"].astype(int).tolist()
    all_item_set = set(all_item_ids)

    rng = np.random.default_rng(seed)

    # Group test interactions per user
    test_users = sorted(test_df["user_id"].astype(int).unique().tolist())
    if len(test_users) > max_eval_users:
        step = max(1, len(test_users) // max_eval_users)
        test_users = test_users[::step][:max_eval_users]

    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    aps: list[float] = []
    ndcgs: list[float] = []
    diversities: list[float] = []
    novelties: list[float] = []
    pop_ratios: list[float] = []
    recommended_catalog: set[int] = set()

    for uid in test_users:
        u_test = test_df[test_df["user_id"] == uid]
        rel_rows = u_test[u_test["rating"] >= relevance_threshold]
        if rel_rows.empty:
            continue

        relevant_set = set(rel_rows["item_id"].astype(int).tolist())
        # Binary/graded gain (rating - 2.5 clipped >= 0) for NDCG
        relevant_grades = {
            int(r.item_id): max(0.0, float(r.rating) - 2.5)
            for r in rel_rows.itertuples(index=False)
        }

        seen_in_train = train_user_items.get(uid, set())
        all_user_observed = seen_in_train | set(u_test["item_id"].astype(int).tolist())
        unobserved_pool = list(all_item_set - all_user_observed)

        # Sample negative candidates so we don't treat all unobserved items as negatives
        n_neg = min(len(unobserved_pool), n_negative_samples)
        neg_samples = (
            rng.choice(unobserved_pool, size=n_neg, replace=False).tolist()
            if n_neg > 0
            else []
        )
        candidate_pool = list(relevant_set | set(neg_samples))

        scored = model.score_items_for_user(
            user_id=uid,
            candidate_item_ids=candidate_pool,
            user_history=None,
            user_profile=None,
        )
        ranked_ids = [
            iid
            for iid, _ in sorted(scored.items(), key=lambda kv: kv[1][0], reverse=True)
        ]

        p, r, f1 = precision_recall_f1_at_k(ranked_ids, relevant_set, k)
        ap = average_precision_at_k(ranked_ids, relevant_set, k)
        ndcg = ndcg_at_k(ranked_ids, relevant_grades, k)
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        aps.append(ap)
        ndcgs.append(ndcg)

        # Full-catalog recommendation slice for coverage, diversity, novelty & popularity bias
        full_recs = model.recommend(
            user_id=uid,
            top_n=k,
            exclude_item_ids=seen_in_train,
        )
        rec_ids = [res.item_id for res in full_recs]
        recommended_catalog.update(rec_ids)

        # Novelty: -log2(p(item))
        if rec_ids:
            nov_vals = [
                -math.log2(max(item_counts.get(iid, 1), 1) / total_train_interactions)
                for iid in rec_ids
            ]
            novelties.append(float(np.mean(nov_vals)))

            pop_vals = [item_counts.get(iid, 0) / max(mean_pop, 1e-9) for iid in rec_ids]
            pop_ratios.append(float(np.mean(pop_vals)))

        # Intra-list diversity using TF-IDF cosine distance
        if len(rec_ids) >= 2 and content_model.tfidf_matrix is not None:
            idxs = [
                content_model.item_id_to_idx[iid]
                for iid in rec_ids
                if iid in content_model.item_id_to_idx
            ]
            if len(idxs) >= 2:
                sim_mat = cosine_similarity(content_model.tfidf_matrix[idxs])
                triu = sim_mat[np.triu_indices(len(idxs), k=1)]
                diversities.append(float(1.0 - np.mean(triu)))

    coverage = len(recommended_catalog) / max(1, len(all_item_ids))

    return {
        "model_name": model.name,
        "k": k,
        "rmse": rmse,
        "mae": mae,
        f"precision_at_{k}": round(float(np.mean(precs)) if precs else 0.0, 4),
        f"recall_at_{k}": round(float(np.mean(recs)) if recs else 0.0, 4),
        f"f1_at_{k}": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        f"map_at_{k}": round(float(np.mean(aps)) if aps else 0.0, 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "catalog_coverage": round(float(coverage), 4),
        "diversity": round(float(np.mean(diversities)) if diversities else 0.0, 4),
        "novelty": round(float(np.mean(novelties)) if novelties else 0.0, 4),
        "popularity_bias_ratio": round(float(np.mean(pop_ratios)) if pop_ratios else 1.0, 4),
        "evaluated_users": len(precs),
    }


def run_benchmark_comparison(
    items_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Train all six models on `train_df` only, evaluate on `test_df`, and identify best model."""
    pop = PopularityRecommender().fit(items_df, train_df)
    ucf = UserBasedCFRecommender().fit(items_df, train_df)
    icf = ItemBasedCFRecommender().fit(items_df, train_df)
    svd = SVDRecommender(n_factors=32).fit(items_df, train_df)
    cnt = ContentBasedRecommender().fit(items_df, train_df)
    hyb = HybridRecommender(
        popularity_model=pop,
        user_cf_model=ucf,
        item_cf_model=icf,
        svd_model=svd,
        content_model=cnt,
    ).fit(items_df, train_df, fit_submodels=False)

    models_list: list[BaseRecommender] = [pop, ucf, icf, svd, cnt, hyb]
    results: list[dict[str, Any]] = []

    for mdl in models_list:
        logger.info("Evaluating model: %s ...", mdl.name)
        metrics = evaluate_model(
            model=mdl,
            items_df=items_df,
            train_df=train_df,
            test_df=test_df,
            content_model=cnt,
            k=k,
        )
        results.append(metrics)

    # Objective composite ranking: lower RMSE, higher NDCG@K, higher Precision@K, higher Coverage
    df_res = pd.DataFrame(results)
    ndcg_col = f"ndcg_at_{k}"
    prec_col = f"precision_at_{k}"
    df_res["composite_rank_score"] = (
        (-df_res["rmse"].rank(ascending=True))
        + (df_res[ndcg_col].rank(ascending=True) * 1.5)
        + (df_res[prec_col].rank(ascending=True) * 1.2)
        + (df_res["catalog_coverage"].rank(ascending=True) * 0.8)
    )
    best_row = df_res.sort_values("composite_rank_score", ascending=False).iloc[0]

    payload = {
        "k": k,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "best_model": str(best_row["model_name"]),
        "results": results,
    }

    target_path = save_path or (EVAL_RESULTS_DIR / "model_comparison.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Evaluation complete. Best overall model: %s", payload["best_model"])
    return payload
