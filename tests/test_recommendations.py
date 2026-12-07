"""Tests for Hybrid recommendation scoring, cold-start adaptation, diversity, and live updates."""

from __future__ import annotations

from models.hybrid import HybridRecommender


def test_hybrid_recommendations_no_duplicates_and_excludes_consumed(sample_frames):
    items_df, ratings_df = sample_frames
    hybrid = HybridRecommender().fit(items_df, ratings_df)

    user_hist = {
        int(r.item_id): float(r.rating)
        for r in ratings_df[ratings_df["user_id"] == 1].itertuples(index=False)
    }
    recs = hybrid.recommend(user_id=1, top_n=5, user_history=user_hist)
    assert len(recs) > 0
    rec_ids = [r.item_id for r in recs]
    assert len(rec_ids) == len(set(rec_ids))
    assert not (set(rec_ids) & set(user_hist.keys()))
    for r in recs:
        assert 1.0 <= r.predicted_rating <= 5.0
        assert r.explanation


def test_cold_start_user_receives_preference_matched_recommendations(sample_frames):
    items_df, ratings_df = sample_frames
    hybrid = HybridRecommender().fit(items_df, ratings_df)

    # Unknown brand-new user 9999 with Audio & Headphones preference
    recs = hybrid.recommend(
        user_id=9999,
        top_n=5,
        domain="product",
        user_history={},
        user_profile={
            "preferred_categories": ["Audio & Headphones"],
            "preferred_genres": ["Audio & Headphones"],
            "search_history": ["noise cancelling wireless"],
        },
    )
    assert len(recs) > 0
    top_item = items_df[items_df["item_id"] == recs[0].item_id].iloc[0]
    assert top_item["category"] == "Audio & Headphones"


def test_recommendations_adapt_when_user_interactions_change(sample_frames):
    items_df, ratings_df = sample_frames
    hybrid = HybridRecommender().fit(items_df, ratings_df)

    # Initially likes Sci-Fi movie
    solar_id = int(items_df[items_df["title"] == "Solar Orbit"]["item_id"].iloc[0])
    recs_sci_fi = hybrid.recommend(
        user_id=8888,
        top_n=3,
        domain="movie",
        user_history={solar_id: 5.0},
    )
    # Now likes Romance / Drama
    waltz_id = int(items_df[items_df["title"] == "Autumn Waltz"]["item_id"].iloc[0])
    recs_romance = hybrid.recommend(
        user_id=8888,
        top_n=3,
        domain="movie",
        user_history={waltz_id: 5.0},
    )
    assert [r.item_id for r in recs_sci_fi] != [r.item_id for r in recs_romance]


def test_configurable_weights_normalization():
    normalized = HybridRecommender._normalize_weights(
        {"collaborative": 2.0, "content": 1.0, "popularity": 1.0, "preference": 0.0}
    )
    assert abs(sum(normalized.values()) - 1.0) < 1e-6
    assert abs(normalized["collaborative"] - 0.5) < 1e-6
