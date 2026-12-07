"""FastAPI application entry point for the AI-Powered Personalized Recommendation System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.database import SessionLocal, init_db
from backend.routes import interactions, items, models_admin, recommendations, users
from backend.services.recommender_service import recommender_manager
from config import settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema, seed datasets, and load/fit ML models on startup."""
    init_db()
    db = SessionLocal()
    try:
        recommender_manager.initialize(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="RecSysAI — Multi-Domain Personalized Recommendation API",
    description=(
        "Production REST API powering personalized recommendations across Movies, Books, "
        "and Products using Popularity, User-CF, Item-CF, SVD, TF-IDF Content-Based, and Hybrid engines."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(items.router)
app.include_router(recommendations.router)
app.include_router(users.router)
app.include_router(interactions.router)
app.include_router(models_admin.router)


@app.get("/health", tags=["Health"])
def health_check():
    """Verify API readiness and loaded recommendation models."""
    return {
        "status": "healthy",
        "app": settings.app_name,
        "initialized": recommender_manager.initialized,
        "models": list(recommender_manager.models.keys()),
        "last_trained_at": recommender_manager.last_trained_at,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )
