"""Model lifecycle, persistence, caching, and recommendation serving service."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.database import Item, ModelMetric, Rating, save_evaluation_metrics, seed_database
from backend.services.user_service import _item_to_dict, get_live_user_signals
from config import EVAL_RESULTS_DIR, PROCESSED_DATA_DIR, SAVED_MODELS_DIR, settings
from models.base import BaseRecommender, RecommendationResult
from models.collaborative_filtering import ItemBasedCFRecommender, UserBasedCFRecommender
from models.content_based import ContentBasedRecommender
from models.hybrid import HybridRecommender
from models.matrix_factorization import SVDRecommender
from models.model_evaluation import run_benchmark_comparison
from models.popularity import PopularityRecommender
from utils.helpers import get_logger
from utils.preprocessing import run_data_pipeline, stratified_train_test_split

logger = get_logger("recsys.service")


class RecommenderManager:
    """Thread-safe coordinator managing fitted ML models, joblib persistence, and rec caching."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.initialized: bool = False
        self.last_trained_at: str | None = None
        self.models: dict[str, BaseRecommender] = {}
        self.hybrid: HybridRecommender | None = None
        self.cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self.bundle_path: Path = SAVED_MODELS_DIR / "recsys_models.joblib"

    def invalidate_user_cache(self, user_id: int) -> None:
        """Drop cached recommendations for a single user after a new interaction."""
        with self._lock:
            keys = [k for k in self.cache if k[0] == user_id]
            for k in keys:
                self.cache.pop(k, None)

    def clear_cache(self) -> None:
        """Clear entire recommendation cache (e.g. after retraining)."""
        with self._lock:
            self.cache.clear()

    def _fit_from_frames(
        self,
        items_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        weights: dict[str, float] | None = None,
    ) -> None:
        pop = PopularityRecommender().fit(items_df, ratings_df)
        ucf = UserBasedCFRecommender().fit(items_df, ratings_df)
        icf = ItemBasedCFRecommender().fit(items_df, ratings_df)
        svd = SVDRecommender(n_factors=32, random_state=settings.random_seed).fit(items_df, ratings_df)
        cnt = ContentBasedRecommender().fit(items_df, ratings_df)
        hyb = HybridRecommender(
            weights=weights or settings.default_hybrid_weights,
            popularity_model=pop,
            user_cf_model=ucf,
            item_cf_model=icf,
            svd_model=svd,
            content_model=cnt,
        ).fit(items_df, ratings_df, fit_submodels=False)

        self.models = {
            "popularity": pop,
            "user_cf": ucf,
            "item_cf": icf,
            "svd": svd,
            "content_based": cnt,
            "hybrid": hyb,
        }
        self.hybrid = hyb
        self.last_trained_at = datetime.now(timezone.utc).isoformat()
        self.clear_cache()

    def save_bundle(self) -> None:
        """Persist fitted models to disk via joblib."""
        self.bundle_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": self.models,
                "last_trained_at": self.last_trained_at,
            },
            self.bundle_path,
            compress=3,
        )
        logger.info("Saved model bundle to %s", self.bundle_path)

    def load_bundle(self) -> bool:
        """Load persisted model bundle from disk if present."""
        if not self.bundle_path.exists():
            return False
        try:
            payload = joblib.load(self.bundle_path)
            self.models = payload["models"]
            self.hybrid = self.models.get("hybrid")  # type: ignore[assignment]
            self.last_trained_at = payload.get("last_trained_at")
            logger.info("Loaded model bundle from %s (trained %s)", self.bundle_path, self.last_trained_at)
            return bool(self.models and self.hybrid)
        except Exception as exc:
            logger.warning("Failed to load model bundle (%s); retraining.", exc)
            return False

    def initialize(self, db: Session, force_retrain: bool = False) -> None:
        """Ensure dataset pipeline, DB seeding, model bundle, and evaluation metrics are ready."""
        with self._lock:
            if self.initialized and not force_retrain:
                return

            items_df, ratings_df, train_df, test_df, _ = run_data_pipeline()

            eval_path = EVAL_RESULTS_DIR / "model_comparison.json"
            eval_payload: dict[str, Any] | None = None
            if eval_path.exists():
                eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))

            # Seed database if empty
            seed_database(db, items_df, ratings_df, evaluation_payload=eval_payload)

            if force_retrain or not self.load_bundle():
                # Train on full DB state (all ratings currently stored)
                db_items, db_ratings = self._frames_from_db(db)
                self._fit_from_frames(db_items, db_ratings)
                self.save_bundle()

            if not eval_path.exists():
                eval_payload = run_benchmark_comparison(items_df, train_df, test_df, k=10, save_path=eval_path)
                save_evaluation_metrics(db, eval_payload)
                db.commit()
            elif db.query(ModelMetric).count() == 0 and eval_payload:
                save_evaluation_metrics(db, eval_payload)
                db.commit()

            self.initialized = True

    @staticmethod
    def _frames_from_db(db: Session) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Extract current items and ratings from SQLite into clean DataFrames for training."""
        items_rows = db.query(Item).all()
        items_df = pd.DataFrame(
            [
                {
                    "item_id": int(i.item_id),
                    "item_code": i.item_code,
                    "domain": i.domain,
                    "title": i.title,
                    "creator": i.creator,
                    "category": i.category,
                    "genres": i.genres,
                    "tags": i.tags,
                    "description": i.description,
                    "release_year": i.release_year,
                    "price": i.price,
                    "image_url": i.image_url,
                    "rating_count": i.rating_count,
                    "avg_rating": i.avg_rating,
                    "is_synthetic": i.is_synthetic,
                }
                for i in items_rows
            ]
        )
        ratings_rows = db.query(Rating).all()
        ratings_df = pd.DataFrame(
            [
                {
                    "user_id": int(r.user_id),
                    "item_id": int(r.item_id),
                    "domain": r.domain,
                    "rating": float(r.rating),
                    "timestamp": int(r.updated_at.timestamp()) if r.updated_at else 0,
                    "is_synthetic": bool(r.is_synthetic),
                }
                for r in ratings_rows
            ]
        )
        return items_df, ratings_df

    def get_recommendations(
        self,
        db: Session,
        user_id: int,
        algorithm: str = "hybrid",
        domain: str = "all",
        top_n: int = 10,
        weights_override: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Generate personalized ranked recommendations with real-time user signals and caching."""
        self.initialize(db)

        algo_key = algorithm.lower().strip()
        if algo_key not in self.models:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported algorithm '{algorithm}'. Choose from: {list(self.models.keys())}",
            )
        domain_key = domain.lower().strip() if domain else "all"
        if domain_key not in {"all", "movie", "book", "product"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported domain '{domain}'. Choose from: all, movie, book, product",
            )

        user_history, user_profile = get_live_user_signals(db, user_id)
        is_cold_start = len(user_history) == 0

        weights_key = (
            tuple(sorted((k, round(float(v), 4)) for k, v in weights_override.items()))
            if weights_override
            else None
        )
        cache_key = (user_id, algo_key, domain_key, top_n, weights_key)

        with self._lock:
            cached = self.cache.get(cache_key)
        if cached is not None:
            return {
                "user_id": user_id,
                "algorithm": algo_key,
                "domain": domain_key,
                "top_n": top_n,
                "is_cold_start": is_cold_start,
                "recommendations": cached,
            }

        model = self.models[algo_key]
        if algo_key == "hybrid" and isinstance(model, HybridRecommender):
            results = model.recommend(
                user_id=user_id,
                top_n=top_n,
                domain=domain_key,
                user_history=user_history,
                user_profile=user_profile,
                weights_override=weights_override,
            )
        else:
            results = model.recommend(
                user_id=user_id,
                top_n=top_n,
                domain=domain_key,
                user_history=user_history,
                user_profile=user_profile,
            )

        rec_ids = [r.item_id for r in results]
        items_map = {
            int(i.item_id): _item_to_dict(i)
            for i in db.query(Item).filter(Item.item_id.in_(rec_ids)).all()
        } if rec_ids else {}

        entries = [
            {
                "item": items_map[r.item_id],
                "score": r.score,
                "predicted_rating": r.predicted_rating,
                "algorithm": r.algorithm,
                "explanation": r.explanation,
                "signals": r.signals,
            }
            for r in results
            if r.item_id in items_map
        ]

        with self._lock:
            if len(self.cache) > 500:
                self.cache.clear()
            self.cache[cache_key] = entries

        return {
            "user_id": user_id,
            "algorithm": algo_key,
            "domain": domain_key,
            "top_n": top_n,
            "is_cold_start": is_cold_start,
            "recommendations": entries,
        }

    def get_similar_items(
        self,
        db: Session,
        item_id: int,
        top_n: int = 10,
        algorithm: str = "hybrid",
        same_domain_only: bool = True,
    ) -> dict[str, Any]:
        """Retrieve similar items using Hybrid, Content-Based, or Item-CF similarity."""
        self.initialize(db)
        src_item = db.query(Item).filter(Item.item_id == item_id).first()
        if not src_item:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Item {item_id} not found.")

        algo_key = algorithm.lower().strip()
        if algo_key == "content_based":
            raw = [
                RecommendationResult(
                    item_id=iid,
                    score=sim,
                    predicted_rating=self.models["popularity"].predict(0, iid),
                    algorithm="content_based",
                    explanation=expl,
                    signals={"content": sim},
                )
                for iid, sim, expl in self.models["content_based"].similar_items(  # type: ignore[attr-defined]
                    item_id, top_n=top_n, same_domain_only=same_domain_only
                )
            ]
        elif algo_key == "item_cf":
            raw = [
                RecommendationResult(
                    item_id=iid,
                    score=sim,
                    predicted_rating=self.models["popularity"].predict(0, iid),
                    algorithm="item_cf",
                    explanation=expl,
                    signals={"item_cf": sim},
                )
                for iid, sim, expl in self.models["item_cf"].similar_items(  # type: ignore[attr-defined]
                    item_id, top_n=top_n, same_domain_only=same_domain_only
                )
            ]
        else:
            assert self.hybrid is not None
            raw = self.hybrid.similar_items(item_id, top_n=top_n, same_domain_only=same_domain_only)

        sim_ids = [r.item_id for r in raw]
        items_map = {
            int(i.item_id): _item_to_dict(i)
            for i in db.query(Item).filter(Item.item_id.in_(sim_ids)).all()
        } if sim_ids else {}

        entries = [
            {
                "item": items_map[r.item_id],
                "score": r.score,
                "predicted_rating": r.predicted_rating,
                "algorithm": r.algorithm,
                "explanation": r.explanation,
                "signals": r.signals,
            }
            for r in raw
            if r.item_id in items_map
        ]

        return {
            "source_item": _item_to_dict(src_item),
            "algorithm": algo_key,
            "top_n": top_n,
            "similar_items": entries,
        }

    def retrain_models(
        self,
        db: Session,
        weights: dict[str, float] | None = None,
        run_evaluation: bool = True,
    ) -> dict[str, Any]:
        """Retrain all recommendation models on live database ratings and refresh evaluation metrics."""
        with self._lock:
            items_df, ratings_df = self._frames_from_db(db)
            if items_df.empty:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Cannot train models on an empty item catalog.",
                )
            self._fit_from_frames(items_df, ratings_df, weights=weights)
            self.save_bundle()
            self.initialized = True

            best_model: str | None = None
            if run_evaluation and not ratings_df.empty:
                train_df, test_df = stratified_train_test_split(
                    ratings_df, test_ratio=0.2, seed=settings.random_seed
                )
                if not test_df.empty:
                    eval_payload = run_benchmark_comparison(
                        items_df,
                        train_df,
                        test_df,
                        k=10,
                        save_path=EVAL_RESULTS_DIR / "model_comparison.json",
                    )
                    save_evaluation_metrics(db, eval_payload)
                    db.commit()
                    best_model = eval_payload.get("best_model")

            return {
                "status": "ok",
                "message": "Retrained all 6 recommendation models and refreshed cache.",
                "trained_items": int(len(items_df)),
                "trained_ratings": int(len(ratings_df)),
                "best_model": best_model,
            }


recommender_manager = RecommenderManager()
