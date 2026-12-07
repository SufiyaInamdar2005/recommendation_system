"""Pytest fixtures providing deterministic sample data, isolated SQLite DB, and FastAPI client."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base, get_db, seed_database
from backend.services.recommender_service import recommender_manager
from main import app
from utils.data_loader import _generate_clustered_ratings
from utils.preprocessing import clean_and_encode_datasets


@pytest.fixture(scope="session")
def sample_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a small deterministic multi-domain dataset for fast unit & integration tests."""
    items_raw = pd.DataFrame(
        [
            {"source_item_id": 1, "domain": "movie", "title": "Solar Orbit", "creator": "Dir A", "category": "Sci-Fi", "genres": "Sci-Fi|Thriller", "tags": "space, ai", "description": "Deep space AI thriller.", "release_year": 2022, "price": None, "image_url": "", "is_synthetic": True},
            {"source_item_id": 2, "domain": "movie", "title": "Quantum Gate", "creator": "Dir B", "category": "Sci-Fi", "genres": "Sci-Fi|Action", "tags": "space, quantum", "description": "Quantum time travel action film.", "release_year": 2021, "price": None, "image_url": "", "is_synthetic": True},
            {"source_item_id": 3, "domain": "movie", "title": "Autumn Waltz", "creator": "Dir C", "category": "Romance", "genres": "Drama|Romance", "tags": "love, music", "description": "Romantic drama in Vienna.", "release_year": 2019, "price": None, "image_url": "", "is_synthetic": True},
            {"source_item_id": 4, "domain": "movie", "title": "Silent Harbor", "creator": "Dir D", "category": "Drama", "genres": "Drama|Mystery", "tags": "coastal, mystery", "description": "Small town harbor mystery.", "release_year": 2020, "price": None, "image_url": "", "is_synthetic": True},
            {"source_item_id": 5, "domain": "movie", "title": "Cyber Heist", "creator": "Dir E", "category": "Action", "genres": "Action|Thriller", "tags": "cyber, heist", "description": "High-stakes cyber espionage.", "release_year": 2023, "price": None, "image_url": "", "is_synthetic": True},
            {"source_item_id": 1, "domain": "book", "title": "Dune Chronicles", "creator": "Frank H", "category": "Science Fiction", "genres": "Science Fiction|Classics", "tags": "desert, politics, space", "description": "Epic desert planet sci-fi saga.", "release_year": 1965, "price": 16.99, "image_url": "", "is_synthetic": True},
            {"source_item_id": 2, "domain": "book", "title": "Foundation Prime", "creator": "Isaac A", "category": "Science Fiction", "genres": "Science Fiction", "tags": "galaxy, empire, science", "description": "Galactic psychohistory sci-fi novel.", "release_year": 1951, "price": 14.99, "image_url": "", "is_synthetic": True},
            {"source_item_id": 3, "domain": "book", "title": "Vienna Letters", "creator": "Clara M", "category": "Romance", "genres": "Romance|Historical Fiction", "tags": "letters, love", "description": "Epistolary historical romance.", "release_year": 2018, "price": 13.50, "image_url": "", "is_synthetic": True},
            {"source_item_id": 1, "domain": "product", "title": "Sony ANC Headphones", "creator": "Sony", "category": "Audio & Headphones", "genres": "Audio & Headphones|Sony", "tags": "wireless, anc, bluetooth", "description": "Wireless noise cancelling studio headphones.", "release_year": 2024, "price": 299.0, "image_url": "", "is_synthetic": True},
            {"source_item_id": 2, "domain": "product", "title": "Bose Spatial Earbuds", "creator": "Bose", "category": "Audio & Headphones", "genres": "Audio & Headphones|Bose", "tags": "wireless, anc, earbuds", "description": "Compact active noise cancelling earbuds.", "release_year": 2025, "price": 249.0, "image_url": "", "is_synthetic": True},
            {"source_item_id": 3, "domain": "product", "title": "Keychron Mechanical Keyboard", "creator": "Keychron", "category": "Computing & Peripherals", "genres": "Computing & Peripherals|Keychron", "tags": "mechanical, usb-c, tactile", "description": "Wireless mechanical tactile keyboard.", "release_year": 2024, "price": 119.0, "image_url": "", "is_synthetic": True},
            {"source_item_id": 4, "domain": "product", "title": "Garmin GPS Watch", "creator": "Garmin", "category": "Wearables & Fitness", "genres": "Wearables & Fitness|Garmin", "tags": "gps, running, heart rate", "description": "AMOLED GPS sports watch.", "release_year": 2025, "price": 349.0, "image_url": "", "is_synthetic": True},
        ]
    )

    user_ids = list(range(1, 26))
    ratings_parts = []
    for dom in ("movie", "book", "product"):
        sub = items_raw[items_raw["domain"] == dom]
        ratings_parts.append(
            _generate_clustered_ratings(
                item_ids=sub["source_item_id"].tolist(),
                item_categories=sub["category"].tolist(),
                item_base_quality=[4.2] * len(sub),
                user_ids=user_ids,
                domain=dom,
                min_ratings_per_user=min(3, len(sub)),
                max_ratings_per_user=len(sub),
                seed=100 + len(dom),
            )
        )
    ratings_raw = pd.concat(ratings_parts, ignore_index=True)
    items_df, ratings_df, _ = clean_and_encode_datasets(items_raw, ratings_raw)
    return items_df, ratings_df


@pytest.fixture()
def api_client(tmp_path, sample_frames):
    """Create an isolated SQLite DB + FastAPI TestClient for API and DB integration tests."""
    items_df, ratings_df = sample_frames
    db_path = tmp_path / "test_recsys.db"
    test_engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    # Seed DB & initialize recommender_manager on isolated test state
    db = TestingSessionLocal()
    seed_database(db, items_df, ratings_df, evaluation_payload={
        "k": 5,
        "best_model": "hybrid",
        "results": [
            {
                "model_name": "hybrid",
                "k": 5,
                "rmse": 0.75,
                "mae": 0.58,
                "precision_at_5": 0.4,
                "recall_at_5": 0.3,
                "f1_at_5": 0.34,
                "map_at_5": 0.32,
                "ndcg_at_5": 0.41,
                "catalog_coverage": 0.85,
                "diversity": 0.72,
                "novelty": 3.5,
                "popularity_bias_ratio": 1.05,
            }
        ],
    })
    recommender_manager._fit_from_frames(items_df, ratings_df)
    recommender_manager.initialized = True
    db.close()

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()
    test_engine.dispose()
