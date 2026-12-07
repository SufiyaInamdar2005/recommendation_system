"""Normalized SQLAlchemy ORM schema, engine management, and initial dataset seeding."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Generator

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from backend.security import hash_password
from config import settings
from utils.helpers import get_logger

logger = get_logger("recsys.database")

Base = declarative_base()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(80), unique=True, nullable=False, index=True)
    email = Column(String(160), unique=True, nullable=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(20), nullable=False, default="user")
    is_demo = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    preferences = relationship("UserPreference", back_populates="user", uselist=False, cascade="all, delete-orphan")
    ratings = relationship("Rating", back_populates="user", cascade="all, delete-orphan")
    interactions = relationship("UserInteraction", back_populates="user", cascade="all, delete-orphan")
    favorites = relationship("Favorite", back_populates="user", cascade="all, delete-orphan")
    searches = relationship("SearchHistory", back_populates="user", cascade="all, delete-orphan")


class Item(Base):
    __tablename__ = "items"

    item_id = Column(Integer, primary_key=True, autoincrement=True)
    item_code = Column(String(32), unique=True, nullable=False, index=True)
    domain = Column(String(24), nullable=False, index=True)
    title = Column(String(255), nullable=False, index=True)
    creator = Column(String(255), nullable=False, default="")
    category = Column(String(100), nullable=False, index=True)
    genres = Column(String(255), nullable=False, default="")
    tags = Column(Text, nullable=False, default="")
    description = Column(Text, nullable=False, default="")
    release_year = Column(Integer, nullable=True)
    price = Column(Float, nullable=True)
    image_url = Column(String(500), nullable=False, default="")
    rating_count = Column(Integer, nullable=False, default=0)
    avg_rating = Column(Float, nullable=False, default=0.0)
    is_synthetic = Column(Boolean, nullable=False, default=False)


class Rating(Base):
    __tablename__ = "ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "item_id", name="uq_ratings_user_item"),
        Index("ix_ratings_user_domain", "user_id", "domain"),
    )

    rating_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    item_id = Column(Integer, ForeignKey("items.item_id", ondelete="CASCADE"), nullable=False, index=True)
    domain = Column(String(24), nullable=False, index=True)
    rating = Column(Float, nullable=False)
    is_synthetic = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    user = relationship("User", back_populates="ratings")


class UserInteraction(Base):
    __tablename__ = "user_interactions"
    __table_args__ = (
        Index("ix_interactions_user_type_time", "user_id", "interaction_type", "created_at"),
    )

    interaction_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    item_id = Column(Integer, ForeignKey("items.item_id", ondelete="CASCADE"), nullable=False, index=True)
    interaction_type = Column(String(32), nullable=False, index=True)
    value = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    user = relationship("User", back_populates="interactions")


class UserPreference(Base):
    __tablename__ = "user_preferences"

    preference_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), unique=True, nullable=False, index=True)
    preferred_categories_json = Column(Text, nullable=False, default="[]")
    preferred_genres_json = Column(Text, nullable=False, default="[]")
    preferred_domains_json = Column(Text, nullable=False, default='["movie", "book", "product"]')
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    user = relationship("User", back_populates="preferences")

    @property
    def preferred_categories(self) -> list[str]:
        return json.loads(self.preferred_categories_json or "[]")

    @preferred_categories.setter
    def preferred_categories(self, value: list[str]) -> None:
        self.preferred_categories_json = json.dumps(list(dict.fromkeys(value)))

    @property
    def preferred_genres(self) -> list[str]:
        return json.loads(self.preferred_genres_json or "[]")

    @preferred_genres.setter
    def preferred_genres(self, value: list[str]) -> None:
        self.preferred_genres_json = json.dumps(list(dict.fromkeys(value)))

    @property
    def preferred_domains(self) -> list[str]:
        return json.loads(self.preferred_domains_json or '["movie", "book", "product"]')

    @preferred_domains.setter
    def preferred_domains(self, value: list[str]) -> None:
        self.preferred_domains_json = json.dumps(list(dict.fromkeys(value)))


class Favorite(Base):
    __tablename__ = "favorites"
    __table_args__ = (
        UniqueConstraint("user_id", "item_id", name="uq_favorites_user_item"),
    )

    favorite_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    item_id = Column(Integer, ForeignKey("items.item_id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    user = relationship("User", back_populates="favorites")


class SearchHistory(Base):
    __tablename__ = "search_history"

    search_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    query = Column(String(200), nullable=False)
    domain = Column(String(24), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    user = relationship("User", back_populates="searches")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    metric_id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(64), nullable=False, index=True)
    k = Column(Integer, nullable=False, default=10)
    rmse = Column(Float, nullable=False)
    mae = Column(Float, nullable=False)
    precision_at_k = Column(Float, nullable=False)
    recall_at_k = Column(Float, nullable=False)
    f1_at_k = Column(Float, nullable=False)
    map_at_k = Column(Float, nullable=False)
    ndcg_at_k = Column(Float, nullable=False)
    catalog_coverage = Column(Float, nullable=False)
    diversity = Column(Float, nullable=False)
    novelty = Column(Float, nullable=False)
    popularity_bias_ratio = Column(Float, nullable=False)
    is_best = Column(Boolean, nullable=False, default=False)
    evaluated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


def create_db_engine(database_url: str | None = None):
    """Create a SQLAlchemy engine with SQLite concurrency pragmas when applicable."""
    url = database_url or settings.database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(custom_engine=None) -> None:
    """Create all database tables if they do not exist."""
    target = custom_engine or engine
    Base.metadata.create_all(bind=target)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def seed_database(
    db: Session,
    items_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    evaluation_payload: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Populate database with cleaned catalog items, historical users/ratings, demo accounts, and model metrics."""
    existing_items = db.query(func.count(Item.item_id)).scalar() or 0
    if existing_items > 0:
        return {
            "items": int(existing_items),
            "users": int(db.query(func.count(User.user_id)).scalar() or 0),
            "ratings": int(db.query(func.count(Rating.rating_id)).scalar() or 0),
        }

    logger.info("Seeding SQLite database with %d items and %d ratings...", len(items_df), len(ratings_df))

    # 1. Insert Items
    item_objs = [
        Item(
            item_id=int(r.item_id),
            item_code=str(r.item_code),
            domain=str(r.domain),
            title=str(r.title),
            creator=str(r.creator),
            category=str(r.category),
            genres=str(r.genres),
            tags=str(r.tags),
            description=str(r.description),
            release_year=int(r.release_year) if pd.notna(r.release_year) else None,
            price=float(r.price) if pd.notna(r.price) else None,
            image_url=str(r.image_url or ""),
            rating_count=int(r.rating_count),
            avg_rating=float(r.avg_rating),
            is_synthetic=bool(r.is_synthetic),
        )
        for r in items_df.itertuples(index=False)
    ]
    db.bulk_save_objects(item_objs)

    # 2. Insert Historical Users (with shared demo password hash for speed)
    shared_hist_hash = hash_password("HistoricalUser123!")
    unique_uids = sorted(ratings_df["user_id"].astype(int).unique().tolist())
    user_objs = [
        User(
            user_id=uid,
            username=f"user_{uid:03d}",
            email=f"user_{uid:03d}@demo.recsys.local",
            password_hash=shared_hist_hash,
            role="user",
            is_demo=True,
        )
        for uid in unique_uids
    ]
    db.bulk_save_objects(user_objs)
    db.flush()

    # 3. Insert Demo Interactive Account + Admin Account
    max_uid = max(unique_uids) if unique_uids else 0
    demo_uid = max_uid + 1
    admin_uid = max_uid + 2

    demo_user = User(
        user_id=demo_uid,
        username="demo_user",
        email="demo@recsys.ai",
        password_hash=hash_password("DemoPass123!"),
        role="user",
        is_demo=True,
    )
    admin_user = User(
        user_id=admin_uid,
        username="admin",
        email="admin@recsys.ai",
        password_hash=hash_password("AdminPass123!"),
        role="admin",
        is_demo=True,
    )
    db.add_all([demo_user, admin_user])
    db.flush()

    demo_pref = UserPreference(user_id=demo_uid)
    demo_pref.preferred_categories = ["Sci-Fi", "Science Fiction", "Audio & Headphones", "Computing & Peripherals"]
    demo_pref.preferred_genres = ["Sci-Fi", "Thriller", "Fantasy", "Action"]
    demo_pref.preferred_domains = ["movie", "book", "product"]
    db.add(demo_pref)

    admin_pref = UserPreference(user_id=admin_uid)
    admin_pref.preferred_categories = ["Drama", "Non-Fiction & Biography", "Smart Home"]
    admin_pref.preferred_genres = ["Drama", "Documentary", "Mystery"]
    admin_pref.preferred_domains = ["movie", "book", "product"]
    db.add(admin_pref)

    # Give demo_user a realistic starter interaction set across domains
    starter_items = (
        items_df.groupby("domain").head(2)["item_id"].astype(int).tolist()
    )
    for iid in starter_items[:4]:
        dom = str(items_df.loc[items_df["item_id"] == iid, "domain"].iloc[0])
        db.add(Rating(user_id=demo_uid, item_id=iid, domain=dom, rating=4.5, is_synthetic=True))
        db.add(UserInteraction(user_id=demo_uid, item_id=iid, interaction_type="rate", value=4.5))

    # 4. Bulk Insert Historical Ratings
    rating_mappings = [
        {
            "user_id": int(r.user_id),
            "item_id": int(r.item_id),
            "domain": str(r.domain),
            "rating": float(r.rating),
            "is_synthetic": bool(r.is_synthetic),
            "created_at": datetime.fromtimestamp(int(r.timestamp), tz=timezone.utc)
            if int(r.timestamp) > 0
            else _utcnow(),
            "updated_at": _utcnow(),
        }
        for r in ratings_df.itertuples(index=False)
    ]
    db.bulk_insert_mappings(Rating, rating_mappings)

    # 5. Seed Model Metrics if available
    if evaluation_payload:
        save_evaluation_metrics(db, evaluation_payload)

    db.commit()
    return {
        "items": len(item_objs),
        "users": len(unique_uids) + 2,
        "ratings": len(rating_mappings) + min(4, len(starter_items)),
    }


def save_evaluation_metrics(db: Session, evaluation_payload: dict[str, Any]) -> None:
    """Persist benchmark model comparison metrics into ModelMetrics table."""
    k = int(evaluation_payload.get("k", 10))
    best_model = evaluation_payload.get("best_model", "")
    db.query(ModelMetric).delete()
    for row in evaluation_payload.get("results", []):
        db.add(
            ModelMetric(
                model_name=str(row["model_name"]),
                k=k,
                rmse=float(row["rmse"]),
                mae=float(row["mae"]),
                precision_at_k=float(row[f"precision_at_{k}"]),
                recall_at_k=float(row[f"recall_at_{k}"]),
                f1_at_k=float(row[f"f1_at_{k}"]),
                map_at_k=float(row[f"map_at_{k}"]),
                ndcg_at_k=float(row[f"ndcg_at_{k}"]),
                catalog_coverage=float(row["catalog_coverage"]),
                diversity=float(row["diversity"]),
                novelty=float(row["novelty"]),
                popularity_bias_ratio=float(row["popularity_bias_ratio"]),
                is_best=(row["model_name"] == best_model),
            )
        )
    db.flush()
