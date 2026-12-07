"""Item catalog discovery, filtering, and detail endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import asc, desc, or_
from sqlalchemy.orm import Session

from backend.database import Item, User
from backend.routes.deps import get_optional_user
from backend.schemas.api_schemas import ItemListResponse, ItemResponse
from backend.services.user_service import _item_to_dict, record_search

router = APIRouter(prefix="/items", tags=["Items"])


@router.get("", response_model=ItemListResponse)
def list_items(
    domain: str | None = Query(default=None, description="Filter by domain: movie, book, or product"),
    category: str | None = Query(default=None, description="Filter by primary category"),
    genre: str | None = Query(default=None, description="Filter by genre substring"),
    q: str | None = Query(default=None, description="Search query across title, creator, tags, description"),
    sort_by: str = Query(default="rating_count", description="Sort field: rating_count, avg_rating, release_year, title"),
    order: str = Query(default="desc", description="Sort order: asc or desc"),
    limit: int = Query(default=24, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_optional_user.__wrapped__ if False else __import__("backend.database", fromlist=["get_db"]).get_db),
):
    """Browse, search, filter, and sort items across all three recommendation domains."""
    query = db.query(Item)

    if domain and domain.lower() != "all":
        query = query.filter(Item.domain == domain.lower())
    if category and category.lower() != "all":
        query = query.filter(Item.category.ilike(f"%{category.strip()}%"))
    if genre and genre.lower() != "all":
        query = query.filter(Item.genres.ilike(f"%{genre.strip()}%"))
    if q and q.strip():
        term = f"%{q.strip()}%"
        query = query.filter(
            or_(
                Item.title.ilike(term),
                Item.creator.ilike(term),
                Item.category.ilike(term),
                Item.genres.ilike(term),
                Item.tags.ilike(term),
                Item.description.ilike(term),
            )
        )
        if current_user is not None:
            record_search(db, int(current_user.user_id), q.strip(), domain=domain)

    total = query.count()

    sort_col_map = {
        "rating_count": Item.rating_count,
        "avg_rating": Item.avg_rating,
        "release_year": Item.release_year,
        "title": Item.title,
        "price": Item.price,
    }
    sort_col = sort_col_map.get(sort_by, Item.rating_count)
    query = query.order_by(asc(sort_col) if order.lower() == "asc" else desc(sort_col))

    rows = query.offset(offset).limit(limit).all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [_item_to_dict(r) for r in rows],
    }


@router.get("/{item_id}", response_model=ItemResponse)
def get_item(item_id: int, db: Session = Depends(__import__("backend.database", fromlist=["get_db"]).get_db)):
    """Retrieve detailed metadata for a single item by ID."""
    item = db.query(Item).filter(Item.item_id == item_id).first()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Item {item_id} not found.",
        )
    return _item_to_dict(item)
