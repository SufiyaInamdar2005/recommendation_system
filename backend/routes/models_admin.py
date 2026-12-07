"""Model performance analytics, dataset health, and retraining endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import Item, ModelMetric, Rating, User, UserInteraction, get_db
from backend.routes.deps import require_admin
from backend.schemas.api_schemas import (
    ModelMetricRow,
    ModelPerformanceResponse,
    RetrainRequest,
    RetrainResponse,
)
from backend.services.recommender_service import recommender_manager
from config import PROCESSED_DATA_DIR

router = APIRouter(tags=["Models & Admin"])


@router.get("/models/performance", response_model=ModelPerformanceResponse)
def get_model_performance(db: Session = Depends(get_db)):
    """Return offline evaluation metrics comparing all six recommendation models."""
    recommender_manager.initialize(db)
    rows = db.query(ModelMetric).order_by(ModelMetric.ndcg_at_k.desc()).all()
    best = next((r.model_name for r in rows if r.is_best), rows[0].model_name if rows else "hybrid")
    k_val = rows[0].k if rows else 10
    metrics = [
        ModelMetricRow(
            model_name=r.model_name,
            k=r.k,
            rmse=r.rmse,
            mae=r.mae,
            precision_at_k=r.precision_at_k,
            recall_at_k=r.recall_at_k,
            f1_at_k=r.f1_at_k,
            map_at_k=r.map_at_k,
            ndcg_at_k=r.ndcg_at_k,
            catalog_coverage=r.catalog_coverage,
            diversity=r.diversity,
            novelty=r.novelty,
            popularity_bias_ratio=r.popularity_bias_ratio,
            is_best=bool(r.is_best),
            evaluated_at=r.evaluated_at,
        )
        for r in rows
    ]
    return ModelPerformanceResponse(best_model=best, k=k_val, metrics=metrics)


@router.post("/models/retrain", response_model=RetrainResponse)
def retrain_models(
    payload: RetrainRequest | None = None,
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Retrain all recommendation algorithms on live database ratings (Admin only)."""
    req = payload or RetrainRequest()
    return recommender_manager.retrain_models(
        db=db,
        weights=req.weights,
        run_evaluation=req.run_evaluation,
    )


@router.get("/admin/stats")
def get_system_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return live database counts, data provenance manifest, and model training status."""
    recommender_manager.initialize(db)
    report_path = Path(PROCESSED_DATA_DIR) / "data_quality_report.json"
    quality_report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.exists()
        else {}
    )
    domain_counts = dict(
        db.query(Item.domain, func.count(Item.item_id)).group_by(Item.domain).all()
    )
    return {
        "total_users": int(db.query(func.count(User.user_id)).scalar() or 0),
        "total_items": int(db.query(func.count(Item.item_id)).scalar() or 0),
        "total_ratings": int(db.query(func.count(Rating.rating_id)).scalar() or 0),
        "total_interactions": int(db.query(func.count(UserInteraction.interaction_id)).scalar() or 0),
        "domain_item_counts": domain_counts,
        "last_trained_at": recommender_manager.last_trained_at,
        "models_loaded": list(recommender_manager.models.keys()),
        "data_quality": quality_report,
    }
