"""Data cleaning, validation, ID encoding, matrix construction, and train/test splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SAMPLE_DATA_DIR, settings
from utils.data_loader import load_raw_datasets
from utils.helpers import clean_text, get_logger

logger = get_logger("recsys.preprocessing")


def clean_and_encode_datasets(
    items_raw: pd.DataFrame,
    ratings_raw: pd.DataFrame,
    manifest: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean, deduplicate, type-normalize, and encode unified items and ratings tables."""
    quality: dict[str, Any] = {
        "raw_items_shape": list(items_raw.shape),
        "raw_ratings_shape": list(ratings_raw.shape),
        "raw_missing_items": {k: int(v) for k, v in items_raw.isna().sum().to_dict().items()},
        "raw_missing_ratings": {k: int(v) for k, v in ratings_raw.isna().sum().to_dict().items()},
    }

    items = items_raw.copy()
    ratings = ratings_raw.copy()

    # 1. Clean text fields and handle missing values
    for col in ("domain", "title", "creator", "category", "genres", "tags", "description", "image_url"):
        if col not in items.columns:
            items[col] = ""
        items[col] = items[col].apply(clean_text)

    items["domain"] = items["domain"].str.lower()
    items = items[items["title"].str.len() > 0].copy()
    items["category"] = items["category"].replace("", "General")
    items["genres"] = items["genres"].replace("", "General")

    # Handle numeric columns safely
    items["release_year"] = pd.to_numeric(items["release_year"], errors="coerce")
    items["price"] = pd.to_numeric(items["price"], errors="coerce")
    items["is_synthetic"] = items["is_synthetic"].fillna(False).astype(bool)

    # 2. Remove duplicate items per (domain, source_item_id) and (domain, title)
    before_item_dedup = len(items)
    items = items.drop_duplicates(subset=["domain", "source_item_id"], keep="first")
    items = items.drop_duplicates(subset=["domain", "title"], keep="first")
    items = items.sort_values(["domain", "source_item_id"]).reset_index(drop=True)
    quality["duplicate_items_removed"] = int(before_item_dedup - len(items))

    # Assign contiguous global integer item_id (1..N) and human-readable item_code
    items["item_id"] = np.arange(1, len(items) + 1, dtype=int)
    prefix_map = {"movie": "MOV", "book": "BOK", "product": "PRD"}
    items["item_code"] = items.apply(
        lambda r: f"{prefix_map.get(r['domain'], 'ITM')}-{int(r['item_id']):04d}",
        axis=1,
    )

    # 3. Clean ratings & remove orphans/duplicates
    ratings["domain"] = ratings["domain"].astype(str).str.lower().str.strip()
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings["timestamp"] = pd.to_numeric(ratings["timestamp"], errors="coerce").fillna(0).astype(np.int64)
    ratings = ratings.dropna(subset=["source_user_id", "source_item_id", "rating"]).copy()

    # Clamp ratings cleanly into [1.0, 5.0]
    ratings["rating"] = ratings["rating"].clip(lower=1.0, upper=5.0).astype(float)

    # Map (domain, source_item_id) -> item_id
    item_key_map = items.set_index(["domain", "source_item_id"])["item_id"]
    ratings["item_id"] = ratings.set_index(["domain", "source_item_id"]).index.map(item_key_map)
    orphan_count = int(ratings["item_id"].isna().sum())
    ratings = ratings.dropna(subset=["item_id"]).copy()
    ratings["item_id"] = ratings["item_id"].astype(int)

    # Keep latest rating if duplicate (source_user_id, item_id) exists
    before_rating_dedup = len(ratings)
    ratings = ratings.sort_values("timestamp").drop_duplicates(
        subset=["source_user_id", "item_id"], keep="last"
    )
    quality["duplicate_ratings_removed"] = int(before_rating_dedup - len(ratings))
    quality["orphan_ratings_dropped"] = orphan_count

    # Encode user_id (1..M) deterministically
    unique_users = sorted(ratings["source_user_id"].unique().tolist())
    user_map = {uid: idx + 1 for idx, uid in enumerate(unique_users)}
    ratings["user_id"] = ratings["source_user_id"].map(user_map).astype(int)

    # Normalized rating in [0, 1] and user-centered rating
    ratings["rating_norm"] = (ratings["rating"] - 1.0) / 4.0
    user_means = ratings.groupby("user_id")["rating"].transform("mean")
    ratings["rating_centered"] = ratings["rating"] - user_means
    ratings["is_synthetic"] = ratings["is_synthetic"].fillna(False).astype(bool)

    ratings = ratings.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)

    # Enrich items with aggregate stats
    stats = (
        ratings.groupby("item_id")
        .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
        .reset_index()
    )
    items = items.merge(stats, on="item_id", how="left")
    items["rating_count"] = items["rating_count"].fillna(0).astype(int)
    items["avg_rating"] = items["avg_rating"].fillna(0.0).round(3)

    quality["clean_items_shape"] = list(items.shape)
    quality["clean_ratings_shape"] = list(ratings.shape)
    quality["unique_users"] = int(ratings["user_id"].nunique())
    quality["unique_items"] = int(len(items))
    quality["sparsity"] = round(
        1.0 - (len(ratings) / max(1, ratings["user_id"].nunique() * len(items))), 4
    )
    if manifest:
        quality["manifest"] = manifest

    return items, ratings, quality


def stratified_train_test_split(
    ratings: pd.DataFrame,
    test_ratio: float = 0.2,
    min_train_per_user: int = 3,
    seed: int = 42,
    chronological: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings per (user_id, domain) without leaking future test ratings into training."""
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for (_, _), group in ratings.groupby(["user_id", "domain"], sort=False):
        n = len(group)
        if n <= min_train_per_user:
            train_parts.append(group)
            continue

        n_test = max(1, int(np.floor(n * test_ratio)))
        if n - n_test < min_train_per_user:
            n_test = n - min_train_per_user

        if n_test <= 0:
            train_parts.append(group)
            continue

        if chronological and "timestamp" in group.columns and group["timestamp"].nunique() > 1:
            ordered = group.sort_values("timestamp")
            train_parts.append(ordered.iloc[:-n_test])
            test_parts.append(ordered.iloc[-n_test:])
        else:
            perm = rng.permutation(n)
            test_idx = perm[:n_test]
            train_idx = perm[n_test:]
            train_parts.append(group.iloc[train_idx])
            test_parts.append(group.iloc[test_idx])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else ratings.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else ratings.iloc[0:0].copy()
    return train_df, test_df


def build_user_item_matrix(
    ratings: pd.DataFrame,
    value_col: str = "rating",
) -> pd.DataFrame:
    """Create a user x item interaction matrix (0.0 for unobserved entries)."""
    if ratings.empty:
        return pd.DataFrame()
    matrix = ratings.pivot_table(
        index="user_id",
        columns="item_id",
        values=value_col,
        aggfunc="mean",
        fill_value=0.0,
    )
    return matrix


def run_data_pipeline(
    force_refresh: bool = False,
    allow_download: bool | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    sample_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full automatic dataset setup, cleaning, splitting, and persistence."""
    raw_dir = raw_dir or RAW_DATA_DIR
    processed_dir = processed_dir or PROCESSED_DATA_DIR
    sample_dir = sample_dir or SAMPLE_DATA_DIR

    processed_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    items_path = processed_dir / "items_clean.csv"
    ratings_path = processed_dir / "ratings_clean.csv"
    train_path = processed_dir / "train_ratings.csv"
    test_path = processed_dir / "test_ratings.csv"
    report_path = processed_dir / "data_quality_report.json"

    if (
        not force_refresh
        and items_path.exists()
        and ratings_path.exists()
        and train_path.exists()
        and test_path.exists()
        and report_path.exists()
    ):
        logger.info("Loading cached processed datasets from %s", processed_dir)
        items = pd.read_csv(items_path)
        ratings = pd.read_csv(ratings_path)
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return items, ratings, train_df, test_df, report

    logger.info("Running dataset acquisition and preprocessing pipeline...")
    items_raw, ratings_raw, manifest = load_raw_datasets(
        raw_dir=raw_dir,
        allow_download=allow_download,
        seed=settings.random_seed,
    )
    items, ratings, report = clean_and_encode_datasets(items_raw, ratings_raw, manifest=manifest)
    train_df, test_df = stratified_train_test_split(
        ratings, test_ratio=0.2, seed=settings.random_seed
    )

    items.to_csv(items_path, index=False)
    ratings.to_csv(ratings_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save compact sample files for quick inspection
    items.groupby("domain").head(15).to_csv(sample_dir / "sample_items.csv", index=False)
    ratings.head(200).to_csv(sample_dir / "sample_ratings.csv", index=False)

    logger.info(
        "Dataset pipeline ready: %d items, %d ratings (%d train, %d test), %d users",
        len(items),
        len(ratings),
        len(train_df),
        len(test_df),
        ratings["user_id"].nunique(),
    )
    return items, ratings, train_df, test_df, report
