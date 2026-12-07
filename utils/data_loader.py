"""Automatic multi-domain dataset downloader and realistic synthetic fallback generator.

Domains supported:
1. Movies: MovieLens latest-small (GroupLens Research) with synthetic fallback.
2. Books: Goodbooks-10k book metadata + preference-structured synthetic ratings (with full synthetic fallback).
3. Products: Curated e-commerce catalog with preference-structured synthetic interactions.

Every dataset records explicit provenance flags (`is_synthetic_catalog`,
`is_synthetic_interactions`, `data_source`, `license`) so synthetic data is never
silently presented as real-world interaction data.
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import RAW_DATA_DIR, settings
from utils.helpers import clean_text, get_logger

logger = get_logger("recsys.data_loader")

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
GOODBOOKS_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv"


def _download_file(url: str, destination: Path, timeout: int = 20) -> bool:
    """Download a file to `destination` if possible; return True on success."""
    try:
        logger.info("Downloading dataset from %s ...", url)
        resp = requests.get(url, timeout=timeout, stream=True)
        resp.raise_for_status()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open(destination, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
        logger.info("Saved %s (%d bytes)", destination.name, destination.stat().st_size)
        return True
    except Exception as exc:
        logger.warning("Download failed for %s: %s", url, exc)
        return False


def _infer_book_categories(title: str, authors: str) -> str:
    """Assign meaningful literary categories to Goodbooks metadata via keyword rules."""
    text = f"{title} {authors}".lower()
    categories: list[str] = []
    rules = [
        ("Science Fiction", ["dune", "ender", "foundation", "martian", "1984", "brave new world", "hitchhiker", "neuromancer", "snow crash", "hunger games", "divergent", "ready player", "maze runner", "fahrenheit", "asimov", "orwell", "clarke", "verne", "wells"]),
        ("Fantasy", ["harry potter", "hobbit", "lord of the rings", "game of thrones", "thrones", "chronicles of narnia", "name of the wind", "mistborn", "percy jackson", "twilight", "witcher", "tolkien", "rowling", "sanderson", "rothfuss", "gaiman", "dragon", "magic", "wizard"]),
        ("Mystery & Thriller", ["girl with the dragon", "gone girl", "da vinci", "angels & demons", "sherlock", "murder", "silent patient", "thriller", "detective", "agatha christie", "gillian flynn", "dan brown", "stephen king", "shining", "it ", "dracula", "frankenstein"]),
        ("Romance", ["pride and prejudice", "jane eyre", "outlander", "fault in our stars", "me before you", "notebook", "love", "romance", "bridgerton", "austen", "bronte", "sparks"]),
        ("Classics", ["gatsby", "mockingbird", "catcher in the rye", "of mice and men", "1984", "crime and punishment", "brothers karamazov", "odyssey", "iliad", "moby", "wuthering heights", "les miserables", "count of monte cristo", "fahrenheit", "animal farm", "picture of dorian", "little women", "shakespeare", "fitzgerald", "steinbeck", "dostoevsky", "dickens", "hemingway"]),
        ("Young Adult", ["harry potter", "hunger games", "percy jackson", "fault in our stars", "twilight", "divergent", "maze runner", "giver", "looking for alaska", "john green", "rick riordan", "suzanne collins"]),
        ("Non-Fiction & Biography", ["sapiens", "educated", "becoming", "steve jobs", "anne frank", "unbroken", "freakonomics", "outliers", "thinking, fast", "atomic habits", "quiet", "power of habit", "brief history", "cosmos", "immortal life", "gladwell", "harari", "kahneman"]),
        ("Historical Fiction", ["book thief", "all the light we cannot see", "kite runner", "thousand splendid", "nightingale", "pillar", "help", "memoirs of a geisha", "doerr", "hosseini", "zusak"]),
    ]
    for cat, kws in rules:
        if any(kw in text for kw in kws):
            categories.append(cat)
    if not categories:
        categories.append("Contemporary Fiction")
    return "|".join(categories[:3])


def _load_or_build_movies(
    raw_dir: Path,
    allow_download: bool,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load MovieLens latest-small or fall back to synthetic movie data."""
    ml_dir = raw_dir / "ml-latest-small"
    zip_path = raw_dir / "ml-latest-small.zip"

    if not (ml_dir / "movies.csv").exists() and allow_download:
        if not zip_path.exists():
            _download_file(MOVIELENS_URL, zip_path)
        if zip_path.exists():
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(raw_dir)
            except Exception as exc:
                logger.warning("Failed extracting MovieLens zip: %s", exc)

    movies_csv = ml_dir / "movies.csv"
    ratings_csv = ml_dir / "ratings.csv"
    tags_csv = ml_dir / "tags.csv"

    if movies_csv.exists() and ratings_csv.exists():
        movies_raw = pd.read_csv(movies_csv)
        ratings_raw = pd.read_csv(ratings_csv)
        tags_raw = pd.read_csv(tags_csv) if tags_csv.exists() else pd.DataFrame(columns=["movieId", "tag"])

        # Keep top 450 most-rated movies for fast local training + rich overlap
        movie_counts = ratings_raw["movieId"].value_counts()
        top_movie_ids = movie_counts[movie_counts >= 20].head(450).index
        ratings_sub = ratings_raw[ratings_raw["movieId"].isin(top_movie_ids)].copy()

        # Keep active users (>= 15 ratings on these movies)
        user_counts = ratings_sub["userId"].value_counts()
        active_users = user_counts[user_counts >= 15].head(350).index
        ratings_sub = ratings_sub[ratings_sub["userId"].isin(active_users)].copy()

        # Aggregate user tags per movie for richer content descriptions
        if not tags_raw.empty:
            tag_agg = (
                tags_raw[tags_raw["movieId"].isin(top_movie_ids)]
                .dropna(subset=["tag"])
                .groupby("movieId")["tag"]
                .apply(lambda s: ", ".join(dict.fromkeys(clean_text(t).lower() for t in s.head(8))))
                .to_dict()
            )
        else:
            tag_agg = {}

        movies_sub = movies_raw[movies_raw["movieId"].isin(top_movie_ids)].copy()
        records = []
        for _, row in movies_sub.iterrows():
            raw_title = clean_text(row["title"])
            year_match = re.search(r"\((\d{4})\)\s*$", raw_title)
            year = int(year_match.group(1)) if year_match else None
            title = re.sub(r"\s*\(\d{4}\)\s*$", "", raw_title).strip()
            genres = clean_text(row["genres"]).replace("(no genres listed)", "Drama")
            primary_cat = genres.split("|")[0] if genres else "Drama"
            tags_str = tag_agg.get(row["movieId"], "")
            desc = (
                f"{title} ({year or 'Classic'}) is a {genres.replace('|', ', ')} motion picture."
                + (f" Featured themes and tags: {tags_str}." if tags_str else "")
            )
            records.append(
                {
                    "source_item_id": int(row["movieId"]),
                    "domain": "movie",
                    "title": title,
                    "creator": f"MovieLens Studio ({year or 'N/A'})",
                    "category": primary_cat,
                    "genres": genres,
                    "tags": tags_str,
                    "description": desc,
                    "release_year": year,
                    "price": None,
                    "image_url": "",
                    "is_synthetic": False,
                }
            )

        items_df = pd.DataFrame(records)
        ratings_df = ratings_sub.rename(
            columns={"userId": "source_user_id", "movieId": "source_item_id"}
        )[["source_user_id", "source_item_id", "rating", "timestamp"]].copy()
        ratings_df["domain"] = "movie"
        ratings_df["is_synthetic"] = False

        meta = {
            "domain": "movie",
            "data_source": "MovieLens latest-small (GroupLens Research)",
            "license": "GroupLens Research (non-commercial research & education)",
            "is_synthetic_catalog": False,
            "is_synthetic_interactions": False,
            "raw_items": int(len(movies_raw)),
            "raw_ratings": int(len(ratings_raw)),
            "selected_items": int(len(items_df)),
            "selected_ratings": int(len(ratings_df)),
        }
        return items_df, ratings_df, meta

    # Synthetic fallback if offline
    return _build_synthetic_movies(seed)


def _build_synthetic_movies(seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a realistic synthetic movies dataset when MovieLens cannot be fetched."""
    rng = np.random.default_rng(seed)
    movie_templates = [
        ("Quantum Horizon", "Sci-Fi|Adventure|Thriller", 2022, "space, time dilation, ai"),
        ("Midnight in Kyoto", "Drama|Romance", 2019, "cinematography, character study"),
        ("The Glass Cipher", "Mystery|Crime|Thriller", 2021, "detective, twist ending"),
        ("Echoes of Solaris", "Sci-Fi|Drama", 2018, "astronaut, philosophy, space"),
        ("Velvet Symphony", "Drama|Musical", 2020, "jazz, ambition, orchestra"),
        ("Crimson Protocol", "Action|Thriller|Sci-Fi", 2023, "espionage, cyber, heist"),
        ("Paper Lanterns", "Animation|Family|Fantasy", 2017, "magic, coming of age"),
        ("Iron & Ember", "Action|Adventure|History", 2016, "medieval, battle, honor"),
        ("Suburban Ghosts", "Comedy|Drama", 2021, "dark comedy, family, indie"),
        ("The Last Cartographer", "Adventure|Documentary|Drama", 2020, "expedition, nature"),
    ]
    adjectives = ["Silent", "Broken", "Golden", "Shadow", "Infinite", "Electric", "Lost", "Emerald", "Obsidian", "Silver"]
    nouns = ["Orbit", "Harbor", "Labyrinth", "Signal", "Legacy", "Horizon", "Paradox", "Winter", "Protocol", "Canvas"]
    genres_pool = [
        "Action|Adventure", "Sci-Fi|Thriller", "Drama|Romance", "Comedy|Drama",
        "Mystery|Crime", "Animation|Fantasy", "Horror|Thriller", "Documentary",
    ]
    items = []
    for idx in range(1, 121):
        if idx <= len(movie_templates):
            title, genres, year, tags = movie_templates[idx - 1]
        else:
            title = f"{adjectives[(idx * 3) % len(adjectives)]} {nouns[(idx * 7) % len(nouns)]} {idx}"
            genres = genres_pool[idx % len(genres_pool)]
            year = int(rng.integers(1995, 2025))
            tags = genres.lower().replace("|", ", ")
        items.append(
            {
                "source_item_id": idx,
                "domain": "movie",
                "title": title,
                "creator": f"Synthetic Pictures ({year})",
                "category": genres.split("|")[0],
                "genres": genres,
                "tags": tags,
                "description": f"{title} ({year}) is a {genres.replace('|', ', ')} feature film featuring {tags}.",
                "release_year": year,
                "price": None,
                "image_url": "",
                "is_synthetic": True,
            }
        )
    items_df = pd.DataFrame(items)
    ratings_df = _generate_clustered_ratings(
        item_ids=items_df["source_item_id"].tolist(),
        item_categories=items_df["category"].tolist(),
        item_base_quality=rng.uniform(3.1, 4.6, size=len(items_df)),
        user_ids=list(range(1, 181)),
        domain="movie",
        min_ratings_per_user=16,
        max_ratings_per_user=34,
        seed=seed + 1,
    )
    meta = {
        "domain": "movie",
        "data_source": "Synthetic Movies Fallback (MovieLens unavailable)",
        "license": "Synthetic / Generated",
        "is_synthetic_catalog": True,
        "is_synthetic_interactions": True,
        "raw_items": len(items_df),
        "raw_ratings": len(ratings_df),
        "selected_items": len(items_df),
        "selected_ratings": len(ratings_df),
    }
    return items_df, ratings_df, meta


def _generate_clustered_ratings(
    item_ids: list[int],
    item_categories: list[str],
    item_base_quality: np.ndarray,
    user_ids: list[int],
    domain: str,
    min_ratings_per_user: int,
    max_ratings_per_user: int,
    seed: int,
) -> pd.DataFrame:
    """Generate preference-structured synthetic ratings (never uniform random noise).

    Each user receives 2-3 affinity categories and a personal rating bias so
    collaborative filtering, SVD, and content-based recommenders learn genuine
    latent preference structure.
    """
    rng = np.random.default_rng(seed)
    unique_cats = sorted(set(item_categories))
    cat_to_indices: dict[str, list[int]] = {c: [] for c in unique_cats}
    for i, cat in enumerate(item_categories):
        cat_to_indices[cat].append(i)

    base_ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
    rows: list[dict[str, Any]] = []
    n_items = len(item_ids)

    for uid in user_ids:
        fav_cats = set(rng.choice(unique_cats, size=min(3, len(unique_cats)), replace=False))
        user_bias = float(rng.normal(0.0, 0.35))
        n_rate = int(rng.integers(min_ratings_per_user, min(max_ratings_per_user, n_items) + 1))

        # 70% from favorite categories, 30% exploratory across catalog
        fav_pool = [i for c in fav_cats for i in cat_to_indices[c]]
        other_pool = [i for i in range(n_items) if i not in set(fav_pool)]

        n_fav = min(len(fav_pool), int(n_rate * 0.7))
        n_other = min(len(other_pool), n_rate - n_fav)

        chosen_indices = []
        if n_fav > 0:
            chosen_indices.extend(rng.choice(fav_pool, size=n_fav, replace=False).tolist())
        if n_other > 0:
            chosen_indices.extend(rng.choice(other_pool, size=n_other, replace=False).tolist())

        for idx in chosen_indices:
            cat_bonus = 0.75 if item_categories[idx] in fav_cats else -0.35
            raw_score = item_base_quality[idx] + user_bias + cat_bonus + rng.normal(0.0, 0.45)
            # Snap to 0.5 rating increments in [1.0, 5.0]
            rating = float(np.clip(np.round(raw_score * 2) / 2, 1.0, 5.0))
            ts = base_ts + int(rng.integers(0, 60 * 60 * 24 * 365))
            rows.append(
                {
                    "source_user_id": int(uid),
                    "source_item_id": int(item_ids[idx]),
                    "rating": rating,
                    "timestamp": ts,
                    "domain": domain,
                    "is_synthetic": True,
                }
            )
    return pd.DataFrame(rows)


def _load_or_build_books(
    raw_dir: Path,
    user_ids: list[int],
    allow_download: bool,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load Goodbooks-10k real metadata + preference-structured synthetic ratings."""
    books_csv = raw_dir / "goodbooks_books.csv"
    if not books_csv.exists() and allow_download:
        _download_file(GOODBOOKS_URL, books_csv)

    if books_csv.exists():
        books_raw = pd.read_csv(books_csv)
        books_clean = books_raw.dropna(subset=["title", "authors"]).copy()
        books_clean = books_clean[books_clean["language_code"].fillna("eng").str.startswith("en")].copy()
        books_top = books_clean.sort_values("ratings_count", ascending=False).head(240).copy()

        records = []
        base_qualities = []
        for _, row in books_top.iterrows():
            title = clean_text(row.get("title"))
            authors = clean_text(row.get("authors"))
            year_val = row.get("original_publication_year")
            year = int(year_val) if pd.notna(year_val) and float(year_val) > 0 else None
            genres = _infer_book_categories(title, authors)
            primary_cat = genres.split("|")[0]
            avg_r = float(row.get("average_rating", 4.0))
            base_qualities.append(avg_r)
            desc = (
                f"'{title}' by {authors}"
                + (f" ({year})" if year else "")
                + f" — categorized under {genres.replace('|', ', ')}. "
                + f"Goodreads community average rating {avg_r:.2f}."
            )
            records.append(
                {
                    "source_item_id": int(row["book_id"]),
                    "domain": "book",
                    "title": title,
                    "creator": authors,
                    "category": primary_cat,
                    "genres": genres,
                    "tags": f"{authors.lower()}, {genres.lower().replace('|', ', ')}",
                    "description": desc,
                    "release_year": year,
                    "price": round(float(np.clip(12.99 + (hash(title) % 18), 9.99, 29.99)), 2),
                    "image_url": clean_text(row.get("image_url", "")),
                    "is_synthetic": False,
                }
            )

        items_df = pd.DataFrame(records)
        ratings_df = _generate_clustered_ratings(
            item_ids=items_df["source_item_id"].tolist(),
            item_categories=items_df["category"].tolist(),
            item_base_quality=np.array(base_qualities, dtype=float),
            user_ids=user_ids,
            domain="book",
            min_ratings_per_user=12,
            max_ratings_per_user=24,
            seed=seed + 10,
        )
        meta = {
            "domain": "book",
            "data_source": "Goodbooks-10k Metadata + Preference-Structured Synthetic Ratings",
            "license": "Goodbooks-10k CC BY-SA 4.0 (catalog) + Synthetic User Interactions",
            "is_synthetic_catalog": False,
            "is_synthetic_interactions": True,
            "raw_items": int(len(books_raw)),
            "raw_ratings": int(len(ratings_df)),
            "selected_items": int(len(items_df)),
            "selected_ratings": int(len(ratings_df)),
        }
        return items_df, ratings_df, meta

    # Full synthetic fallback
    return _build_synthetic_books(user_ids, seed)


def _build_synthetic_books(user_ids: list[int], seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fallback synthetic books dataset when Goodbooks metadata is unavailable."""
    rng = np.random.default_rng(seed + 20)
    catalog = [
        ("Dune Chronicles", "Frank Herbert", "Science Fiction|Classics", 1965),
        ("The Pragmatic Architect", "Elena Vance", "Non-Fiction & Biography|Technology", 2021),
        ("Shadows of Meridian", "Marcus Sterling", "Mystery & Thriller", 2020),
        ("The Starlight Weaver", "Aria Lin", "Fantasy|Young Adult", 2022),
        ("Letters from Lisbon", "Clara Monteiro", "Romance|Historical Fiction", 2019),
        ("Designing Intelligent Systems", "Dr. Aravind Rao", "Non-Fiction & Biography|AI", 2023),
        ("The Clockwork Observatory", "Julian Thorne", "Fantasy|Mystery & Thriller", 2018),
        ("Echoes of the Archipelago", "Maya Kapoor", "Historical Fiction|Classics", 2017),
    ]
    cats = ["Science Fiction", "Fantasy", "Mystery & Thriller", "Romance", "Classics", "Non-Fiction & Biography", "Historical Fiction", "Young Adult"]
    items = []
    for idx in range(1, 101):
        if idx <= len(catalog):
            title, author, genres, year = catalog[idx - 1]
        else:
            c = cats[idx % len(cats)]
            title = f"The {c.split()[0]} Anthology Vol. {idx}"
            author = f"Author {idx}"
            genres = c
            year = int(rng.integers(1980, 2025))
        items.append(
            {
                "source_item_id": idx,
                "domain": "book",
                "title": title,
                "creator": author,
                "category": genres.split("|")[0],
                "genres": genres,
                "tags": f"{author.lower()}, {genres.lower().replace('|', ', ')}",
                "description": f"'{title}' by {author} ({year}) explores themes in {genres.replace('|', ', ')}.",
                "release_year": year,
                "price": round(float(rng.uniform(11.99, 28.99)), 2),
                "image_url": "",
                "is_synthetic": True,
            }
        )
    items_df = pd.DataFrame(items)
    ratings_df = _generate_clustered_ratings(
        item_ids=items_df["source_item_id"].tolist(),
        item_categories=items_df["category"].tolist(),
        item_base_quality=rng.uniform(3.4, 4.7, size=len(items_df)),
        user_ids=user_ids,
        domain="book",
        min_ratings_per_user=12,
        max_ratings_per_user=22,
        seed=seed + 21,
    )
    meta = {
        "domain": "book",
        "data_source": "Synthetic Books Fallback",
        "license": "Synthetic / Generated",
        "is_synthetic_catalog": True,
        "is_synthetic_interactions": True,
        "raw_items": len(items_df),
        "raw_ratings": len(ratings_df),
        "selected_items": len(items_df),
        "selected_ratings": len(ratings_df),
    }
    return items_df, ratings_df, meta


def _build_products_dataset(user_ids: list[int], seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build a rich curated e-commerce product catalog with structured synthetic interactions."""
    rng = np.random.default_rng(seed + 30)

    category_specs: dict[str, dict[str, Any]] = {
        "Audio & Headphones": {
            "brands": ["Sony", "Sennheiser", "Bose", "Audio-Technica", "Anker Soundcore", "Bang & Olufsen"],
            "models": ["Noise-Canceling Wireless Headphones", "Studio Monitor Earbuds", "Spatial Soundbar", "Hi-Fi DAC Amp", "Open-Back Reference Headphones", "Portable Bluetooth Speaker"],
            "tags": "wireless, anc, bluetooth, hi-res audio, usb-c, studio sound",
            "price_range": (49.0, 449.0),
        },
        "Computing & Peripherals": {
            "brands": ["Logitech", "Keychron", "Dell", "LG", "Anker", "Samsung"],
            "models": ["Mechanical Tactile Keyboard", "Ergonomic Vertical Mouse", "4K IPS USB-C Monitor", "Thunderbolt 4 Dock", "NVMe Portable SSD 2TB", "Laptop Cooling Stand"],
            "tags": "productivity, usb-c, mechanical, ergonomic, 4k, fast storage",
            "price_range": (39.0, 599.0),
        },
        "Smart Home": {
            "brands": ["Philips Hue", "Ecobee", "Aqara", "Nanoleaf", "Eufy", "TP-Link Tapo"],
            "models": ["Smart Matter Light Strip", "Learning Thermostat", "2K Indoor Security Camera", "Smart Plug Energy Monitor", "Presence Sensor Hub", "Automated Curtain Motor"],
            "tags": "smart home, matter, automation, wifi, energy saving, voice control",
            "price_range": (24.0, 249.0),
        },
        "Wearables & Fitness": {
            "brands": ["Garmin", "Polar", "Withings", "Therabody", "Oura", "Fitbit"],
            "models": ["AMOLED GPS Running Watch", "Percussion Recovery Massager", "Smart Body Composition Scale", "Heart Rate Chest Strap", "Sleep & Recovery Tracker", "Adjustable Kettlebell Set"],
            "tags": "fitness, gps, heart rate, recovery, waterproof, health tracking",
            "price_range": (55.0, 499.0),
        },
        "Home & Kitchen": {
            "brands": ["Breville", "Fellow", "Ninja", "OXO", "Ember", "Chemex"],
            "models": ["Precision Pour-Over Kettle", "Temperature Control Mug", "Dual-Zone Air Fryer", "Burr Coffee Grinder", "Espresso Barista Machine", "Insulated Carafe Set"],
            "tags": "kitchen, coffee, precision temperature, stainless steel, compact",
            "price_range": (29.0, 699.0),
        },
        "Photography & Video": {
            "brands": ["DJI", "Rode", "Elgato", "Peak Design", "Godox", "Insta360"],
            "models": ["4K Action Camera", "Wireless Lavalier Mic Kit", "3-Axis Smartphone Gimbal", "Bi-Color LED Key Light", "Carbon Travel Tripod", "Camera Sling Bag"],
            "tags": "creator, 4k video, stabilization, studio lighting, microphone",
            "price_range": (59.0, 479.0),
        },
        "Gaming": {
            "brands": ["SteelSeries", "Razer", "8BitDo", "ASUS ROG", "HyperX", "Corsair"],
            "models": ["Hall-Effect Wireless Controller", "Low-Latency Gaming Headset", "Ultralight Wireless Mouse", "240Hz OLED Gaming Monitor", "XL Desk Mat", "Stream Capture Card"],
            "tags": "gaming, low latency, rgb, esports, wireless, high refresh",
            "price_range": (29.0, 649.0),
        },
        "Travel & Accessories": {
            "brands": ["Bellroy", "Peak Design", "Nomad", "Anker", "Aer", "Samsonite"],
            "models": ["Tech Organizer Pouch", "140W GaN Travel Charger", "Weatherproof Commuter Backpack", "MagSafe Leather Wallet", "3-in-1 Foldable Wireless Dock", "Carry-On Packing Cubes"],
            "tags": "travel, gan charger, commuter, compact, durable, minimalist",
            "price_range": (25.0, 269.0),
        },
    }

    editions = ["Pro", "Ultra", "SE", "Gen 2", "Max", "Studio"]
    items = []
    item_id = 1
    for cat, spec in category_specs.items():
        lo, hi = spec["price_range"]
        for brand in spec["brands"]:
            for model in spec["models"][:4]:
                edition = editions[(item_id * 3) % len(editions)]
                title = f"{brand} {model} ({edition})"
                price = round(float(rng.uniform(lo, hi)), 2)
                year = int(rng.integers(2022, 2027))
                desc = (
                    f"{title} by {brand} in {cat}. Built with precision engineering, "
                    f"rated for daily reliability. Key features: {spec['tags']}."
                )
                items.append(
                    {
                        "source_item_id": item_id,
                        "domain": "product",
                        "title": title,
                        "creator": brand,
                        "category": cat,
                        "genres": f"{cat}|{brand}",
                        "tags": spec["tags"],
                        "description": desc,
                        "release_year": year,
                        "price": price,
                        "image_url": "",
                        "is_synthetic": True,
                    }
                )
                item_id += 1

    items_df = pd.DataFrame(items)
    ratings_df = _generate_clustered_ratings(
        item_ids=items_df["source_item_id"].tolist(),
        item_categories=items_df["category"].tolist(),
        item_base_quality=rng.uniform(3.3, 4.75, size=len(items_df)),
        user_ids=user_ids,
        domain="product",
        min_ratings_per_user=12,
        max_ratings_per_user=22,
        seed=seed + 31,
    )
    meta = {
        "domain": "product",
        "data_source": "Synthetic E-Commerce Catalog & Interactions",
        "license": "Synthetic / Generated",
        "is_synthetic_catalog": True,
        "is_synthetic_interactions": True,
        "raw_items": int(len(items_df)),
        "raw_ratings": int(len(ratings_df)),
        "selected_items": int(len(items_df)),
        "selected_ratings": int(len(ratings_df)),
    }
    return items_df, ratings_df, meta


def load_raw_datasets(
    raw_dir: Path | None = None,
    allow_download: bool | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load or build all three domain datasets and return raw unified DataFrames + manifest."""
    raw_dir = raw_dir or RAW_DATA_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    allow_dl = settings.allow_external_download if allow_download is None else allow_download
    rng_seed = settings.random_seed if seed is None else seed

    movies_items, movies_ratings, movies_meta = _load_or_build_movies(raw_dir, allow_dl, rng_seed)

    # Reuse the historical user IDs from movies so cross-domain models share user identities cleanly
    shared_user_ids = sorted(movies_ratings["source_user_id"].unique().tolist())

    books_items, books_ratings, books_meta = _load_or_build_books(raw_dir, shared_user_ids, allow_dl, rng_seed)
    products_items, products_ratings, products_meta = _build_products_dataset(shared_user_ids, rng_seed)

    all_items = pd.concat([movies_items, books_items, products_items], ignore_index=True)
    all_ratings = pd.concat([movies_ratings, books_ratings, products_ratings], ignore_index=True)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "domains": {
            "movie": movies_meta,
            "book": books_meta,
            "product": products_meta,
        },
        "totals": {
            "items": int(len(all_items)),
            "ratings": int(len(all_ratings)),
            "users": int(all_ratings["source_user_id"].nunique()),
        },
    }
    return all_items, all_ratings, manifest
