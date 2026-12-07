"""Unit tests for preprocessing, all standalone ML algorithms, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.collaborative_filtering import ItemBasedCFRecommender, UserBasedCFRecommender
from models.content_based import ContentBasedRecommender
from models.matrix_factorization import SVDRecommender
from models.model_evaluation import (
    average_precision_at_k,
    ndcg_at_k,
    precision_recall_f1_at_k,
)
from models.popularity import PopularityRecommender
from utils.preprocessing import (
    build_user_item_matrix,
    clean_and_encode_datasets,
    stratified_train_test_split,
)


def test_preprocessing_dedup_and_split(sample_frames):
    items_df, ratings_df = sample_frames
    # Inject a duplicate item and duplicate rating to verify removal
    dup_items = pd.concat([items_df.drop(columns=["item_id", "item_code", "rating_count", "avg_rating"]),
                           items_df.drop(columns=["item_id", "item_code", "rating_count", "avg_rating"]).iloc[[0]]],
                          ignore_index=True)
    dup_ratings = pd.concat([ratings_df[["source_user_id", "source_item_id", "rating", "timestamp", "domain", "is_synthetic"]],
                             ratings_df[["source_user_id", "source_item_id", "rating", "timestamp", "domain", "is_synthetic"]].iloc[[0]]],
                            ignore_index=True)

    cleaned_items, cleaned_ratings, report = clean_and_encode_datasets(dup_items, dup_ratings)
    assert report["duplicate_items_removed"] == 1
    assert report["duplicate_ratings_removed"] == 1
    assert len(cleaned_items) == len(items_df)

    train_df, test_df = stratified_train_test_split(cleaned_ratings, test_ratio=0.2, min_train_per_user=2)
    assert len(train_df) + len(test_df) == len(cleaned_ratings)
    mat = build_user_item_matrix(train_df)
    assert not mat.empty


def test_popularity_avoids_single_vote_outlier():
    items = pd.DataFrame(
        [
            {"item_id": 1, "domain": "movie", "title": "One Vote Wonder", "category": "Drama", "genres": "Drama"},
            {"item_id": 2, "domain": "movie", "title": "Broadly Acclaimed", "category": "Drama", "genres": "Drama"},
            {"item_id": 3, "domain": "movie", "title": "Average Baseline", "category": "Drama", "genres": "Drama"},
        ]
    )
    ratings_list = [{"user_id": 1, "item_id": 1, "domain": "movie", "rating": 5.0, "timestamp": 100}]
    for uid in range(2, 32):
        ratings_list.append({"user_id": uid, "item_id": 2, "domain": "movie", "rating": 4.6, "timestamp": 100})
    for uid in range(32, 62):
        ratings_list.append({"user_id": uid, "item_id": 3, "domain": "movie", "rating": 3.0, "timestamp": 100})
    ratings = pd.DataFrame(ratings_list)

    pop = PopularityRecommender(min_votes_quantile=0.5).fit(items, ratings)
    recs = pop.recommend(user_id=999, top_n=3)
    assert recs[0].item_id == 2
    assert pop.predict(999, 2) > pop.predict(999, 1)


def test_collaborative_and_svd_models_predict_and_recommend(sample_frames):
    items_df, ratings_df = sample_frames
    for model in [
        UserBasedCFRecommender(n_neighbors=10, min_overlap=1),
        ItemBasedCFRecommender(n_neighbors=10, min_overlap=1),
        SVDRecommender(n_factors=6),
    ]:
        model.fit(items_df, ratings_df)
        pred = model.predict(1, int(items_df["item_id"].iloc[0]))
        assert 1.0 <= pred <= 5.0

        seen = set(ratings_df[ratings_df["user_id"] == 1]["item_id"].tolist())
        recs = model.recommend(user_id=1, top_n=5, exclude_item_ids=seen)
        rec_ids = [r.item_id for r in recs]
        assert len(rec_ids) == len(set(rec_ids))
        assert not (set(rec_ids) & seen)


def test_content_based_similar_items_handles_cold_start_item(sample_frames):
    items_df, ratings_df = sample_frames
    # Add a brand-new item with zero ratings
    new_item = pd.DataFrame(
        [
            {
                "item_id": 999,
                "item_code": "MOV-0999",
                "domain": "movie",
                "title": "Deep Space Quantum Odyssey",
                "creator": "Dir Z",
                "category": "Sci-Fi",
                "genres": "Sci-Fi|Thriller",
                "tags": "space, quantum, ai",
                "description": "Astronauts explore a quantum space anomaly.",
                "release_year": 2026,
                "price": None,
                "image_url": "",
                "rating_count": 0,
                "avg_rating": 0.0,
                "is_synthetic": True,
            }
        ]
    )
    extended_items = pd.concat([items_df, new_item], ignore_index=True)
    cb = ContentBasedRecommender().fit(extended_items, ratings_df)
    sims = cb.similar_items(999, top_n=3, same_domain_only=True)
    assert len(sims) > 0
    top_sim_titles = {
        extended_items.loc[extended_items["item_id"] == iid, "title"].iloc[0]
        for iid, _, _ in sims[:2]
    }
    assert top_sim_titles & {"Solar Orbit", "Quantum Gate"}


def test_empty_dataset_safety():
    empty_items = pd.DataFrame(columns=["item_id", "domain", "title", "creator", "category", "genres", "tags", "description"])
    empty_ratings = pd.DataFrame(columns=["user_id", "item_id", "domain", "rating", "timestamp"])
    for model in [
        PopularityRecommender(),
        UserBasedCFRecommender(),
        ItemBasedCFRecommender(),
        SVDRecommender(),
        ContentBasedRecommender(),
    ]:
        model.fit(empty_items, empty_ratings)
        assert model.recommend(1, top_n=5) == []
        assert 1.0 <= model.predict(1, 1) <= 5.0


def test_ranking_metrics_math():
    recommended = [10, 20, 30, 40, 50]
    relevant = {10, 30, 99}
    p, r, f1 = precision_recall_f1_at_k(recommended, relevant, k=5)
    assert np.isclose(p, 2 / 5)
    assert np.isclose(r, 2 / 3)
    assert f1 > 0
    ap = average_precision_at_k(recommended, relevant, k=5)
    assert np.isclose(ap, (1.0 + 2 / 3) / 3)
    ndcg = ndcg_at_k(recommended, {10: 2.0, 30: 1.0}, k=5)
    assert 0.0 < ndcg <= 1.0
