# RecSysAI — Intelligent Multi-Domain Personalized Recommendation System

A production-quality, end-to-end AI recommendation platform delivering real-time personalized suggestions across **Movies**, **Books**, and **Products** using Collaborative Filtering, Matrix Factorization (SVD), TF-IDF Content-Based Filtering, Bayesian Weighted Popularity, and a configurable Hybrid Recommendation Engine.

---

## 1. Project Introduction

Modern digital platforms rely on multi-signal personalization to match users with relevant content and products while overcoming cold-start sparsity, popularity bias, and filter bubbles. **RecSysAI** unifies data engineering, six mathematically grounded recommendation algorithms, offline evaluation benchmarking, SQLite persistence via SQLAlchemy ORM, a FastAPI REST backend with token authentication, and a 7-page dark-themed Streamlit web application.

---

## 2. Problem Statement

Standalone recommendation techniques suffer from structural weaknesses:
- **Collaborative Filtering** struggles with cold-start users/items and sparse matrices.
- **Content-Based Filtering** traps users in narrow similarity bubbles with low cross-category diversity.
- **Popularity Ranking** amplifies blockbuster bias and ignores individual taste.

RecSysAI solves these challenges by combining all signals in a normalized, diversity-aware **Hybrid Engine** that adapts dynamically to new users, new items, searches, ratings, likes, and favorites.

---

## 3. Project Objectives

1. Support **three recommendation domains**: Movies, Books, and E-Commerce Products.
2. Implement and benchmark **six recommendation algorithms** using a leak-free train/test methodology.
3. Provide **real-time personalization** that updates immediately when users rate, like, favorite, view, or search items.
4. Handle **cold-start users and items** gracefully via onboarding preferences and TF-IDF metadata matching.
5. Expose documented **FastAPI REST APIs** with HMAC-signed bearer authentication and role-based access control.
6. Deliver an interactive, responsive **7-page Streamlit application** with grounded recommendation explanations.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & ML** | Python 3.11+, NumPy, Pandas, Scikit-learn, SciPy, Joblib |
| **Algorithms** | Bayesian Popularity, User-Based CF, Item-Based CF, TruncatedSVD, TF-IDF Content-Based, Hybrid + Diversity Re-Ranking |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn, PBKDF2-HMAC-SHA256 + HMAC-SHA256 Bearer Auth |
| **Database** | SQLite + SQLAlchemy ORM (8 normalized tables) |
| **Frontend & Viz** | Streamlit, Plotly, Matplotlib, Seaborn, Custom Dark CSS |
| **Testing & EDA** | Pytest, FastAPI TestClient, Jupyter Notebook |

---

## 5. System Architecture

```mermaid
flowchart LR
    U["User (Streamlit UI / API Client)"] --> FE["Streamlit 7-Page App (app.py)"]
    U --> API["FastAPI REST API (main.py)"]
    FE --> SVC["Recommender & User Services"]
    API --> SVC
    SVC --> DB[("SQLite DB (8 Tables)")]
    SVC --> CACHE["In-Memory User Rec Cache"]
    SVC --> ENG["Hybrid Engine + 5 Sub-Models"]
    ENG --> ART["Joblib Bundle & Eval JSON (artifacts/)"]
    PIPE["Data Loader & Preprocessing (utils/)"] --> DB
```

### Project Directory Structure

```text
recommendation_system/
├── app.py                          # Streamlit 7-page interactive application
├── main.py                         # FastAPI REST API server
├── config.py                       # Centralized paths, weights, DB & auth config
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── raw/                        # Cached MovieLens & Goodbooks downloads
│   ├── processed/                  # Cleaned CSVs, train/test splits, quality report
│   └── sample/                     # Lightweight CSV snapshots
├── notebooks/
│   └── exploratory_analysis.ipynb  # Executed EDA notebook with Matplotlib & Plotly
├── models/
│   ├── base.py                     # BaseRecommender & RecommendationResult
│   ├── popularity.py               # Bayesian weighted rating & recency trending
│   ├── collaborative_filtering.py  # User-Based CF & Item-Based CF
│   ├── matrix_factorization.py     # Bias + TruncatedSVD + online user fold-in
│   ├── content_based.py            # TF-IDF + cosine similarity + user profile
│   ├── hybrid.py                   # Configurable Hybrid + cold-start + diversity
│   └── model_evaluation.py         # RMSE, MAE, P@K, R@K, F1@K, MAP@K, NDCG@K, Coverage, Diversity
├── backend/
│   ├── database.py                 # 8 SQLAlchemy ORM tables + seeding
│   ├── security.py                 # PBKDF2 password hashing & HMAC bearer tokens
│   ├── schemas/api_schemas.py      # Pydantic v2 validation schemas
│   ├── services/
│   │   ├── user_service.py         # Auth, onboarding, interactions, private history
│   │   └── recommender_service.py  # Model lifecycle, joblib persistence, rec caching
│   └── routes/                     # items, recommendations, users, interactions, models_admin
├── frontend/
│   ├── styles/theme.py             # Modern dark streaming/commerce CSS
│   ├── components/                 # Item cards & Plotly visualizations
│   └── pages/                      # 7 application pages
├── utils/
│   ├── data_loader.py              # Auto-download + explicit synthetic fallback
│   ├── preprocessing.py            # Cleaning, encoding, matrix & stratified split
│   └── helpers.py                  # Text cleaning, min-max normalization, logging
├── tests/                          # Automated unit & API integration tests
└── artifacts/
    ├── saved_models/               # Persisted joblib model bundle
    └── evaluation_results/         # Benchmark JSON & EDA figures
```

---

## 6. Dataset Information, Provenance & Licenses

RecSysAI transparently separates real-world datasets from synthetic components (and discloses both in the Admin Dashboard and on every item card):

| Domain | Source | Catalog | Interactions | License |
| :--- | :--- | :--- | :--- | :--- |
| **Movies** | **MovieLens latest-small** (GroupLens Research) | Real (450 popular movies) | Real (36,357 ratings) | GroupLens Research (non-commercial research & education) |
| **Books** | **Goodbooks-10k** Metadata + Preference-Structured Ratings | Real (240 top books) | Synthetic (6,292 preference-clustered ratings) | CC BY-SA 4.0 (catalog metadata) + Synthetic interactions |
| **Products** | **Curated E-Commerce Catalog** | Synthetic (192 items across 8 categories) | Synthetic (5,958 preference-clustered ratings) | Synthetic / Generated |

**Unified Cleaned Dataset Summary:**
- **882 items** across 3 domains (`450` movies, `240` books, `192` products)
- **350 historical users** + seeded interactive `demo_user` & `admin` accounts
- **48,607 ratings** (`39,333` training / `9,274` held-out test, **84.25% sparsity**)

---

## 7. Data Preprocessing

Implemented in [utils/preprocessing.py](file:///c:/Users/Sufiya%20inamdar/Desktop/recommendation_system/utils/preprocessing.py):
1. Automatic download and caching of MovieLens `ml-latest-small.zip` and Goodbooks `books.csv` (with synthetic fallback if offline).
2. Whitespace/punctuation text normalization and missing value handling.
3. Deduplication of items per `(domain, source_item_id)` & `(domain, title)` and latest-timestamp deduplication of ratings.
4. Contiguous integer encoding (`item_id` 1..882, `user_id` 1..350) + domain item codes (`MOV-XXXX`, `BOK-XXXX`, `PRD-XXXX`).
5. Rating clamping (`[1.0, 5.0]`), min-max normalization (`rating_norm`), and user-mean centering (`rating_centered`).
6. User-stratified chronological 80/20 train-test split preventing future test leakage into training matrices.

---

## 8. Algorithms & Mathematical Formulation

1. **Popularity-Based Filtering (Bayesian Weighted Rating)**
   $$W(i) = \frac{v_i}{v_i + m} R_i + \frac{m}{v_i + m} C_d$$
   where $v_i$ is rating count, $R_i$ is item mean rating, $C_d$ is domain global mean, and $m$ is the 60th-percentile vote threshold ($\ge 5$). Prevents 1-vote 5★ outliers from dominating, blended with log-popularity and recency decay.

2. **User-Based Collaborative Filtering**
   Computes cosine similarity $S_{uv}$ on user-mean-centered rating vectors with overlap shrinkage, predicting:
   $$\hat{r}_{ui} = \mu_u + \frac{\sum_{v \in N_k(u;i)} S_{uv}(r_{vi} - \mu_v)}{\sum_{v \in N_k(u;i)} |S_{uv}|}$$

3. **Item-Based Collaborative Filtering**
   Computes item-item cosine similarity $S_{ij}$ on user-mean-centered columns with overlap shrinkage and predicts weighted neighbor averages over the active user's rated items.

4. **Matrix Factorization via SVD**
   Decomposes bias-adjusted residuals $M_{ui} = R_{ui} - (\mu + b_u + b_i)$ via `TruncatedSVD` ($k=32$ latent factors):
   $$\hat{r}_{ui} = \text{clip}(\mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i,\ 1.0,\ 5.0)$$
   Includes closed-form Ridge projection (`_fold_in_user`) so live new ratings adapt SVD predictions immediately without full retraining.

5. **Content-Based Filtering (TF-IDF)**
   Vectorizes title, creator, category, genres, tags, and description using `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)`. Builds a rating-weighted user TF-IDF profile vector (augmented with onboarding preferences and search history) and ranks candidates by cosine similarity.

6. **Hybrid Recommendation Engine**
   Normalizes all component scores to $[0, 1]$ and combines them with configurable weights (default: **40% Collaborative**, **30% Content**, **20% Popularity**, **10% User Preference**). Automatically shifts weight away from collaborative signals for cold-start users, applies category-diversity re-ranking, and emits signal-grounded explanations.

---

## 9. Model Evaluation Methodology & Benchmark Results

Evaluated strictly on the **9,274 held-out test ratings** (120 evaluated users, `K = 10`, relevance threshold $\ge 3.5$, sampled unobserved negative pool to avoid treating unobserved items as confirmed dislikes):

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | F1@10 ↑ | MAP@10 ↑ | NDCG@10 ↑ | Coverage ↑ | Diversity ↑ | Novelty | Pop. Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (Best)** | 0.8289 | 0.6412 | **0.3583** | **0.1925** | **0.2333** | **0.2315** | **0.3216** | 0.2188 | **0.9584** | 9.7239 | 1.3708 |
| Content-Based | 0.9746 | 0.7546 | 0.3000 | 0.1615 | 0.1955 | 0.1629 | 0.2021 | 0.3299 | 0.6972 | 9.8855 | 1.0629 |
| Item-Based CF | 0.8240 | 0.6394 | 0.2025 | 0.1177 | 0.1387 | 0.1016 | 0.1942 | **0.5227** | 0.9550 | 10.5288 | 0.7033 |
| Popularity | 0.8802 | 0.6855 | 0.1892 | 0.1128 | 0.1339 | 0.0967 | 0.1661 | 0.0317 | 0.9346 | 9.0152 | 2.2459 |
| SVD (k=32) | **0.8187** | **0.6334** | 0.1300 | 0.0885 | 0.0988 | 0.0558 | 0.1340 | 0.0930 | 0.9210 | 10.4732 | 0.6649 |
| User-Based CF | 0.8307 | 0.6359 | 0.1075 | 0.0728 | 0.0812 | 0.0389 | 0.1079 | 0.1644 | 0.9293 | 10.8200 | 0.5194 |

---

## 10. Installation & Execution Instructions

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

*(Optional) Copy environment template:*
```bash
cp .env.example .env
```

### 2. Run the Streamlit Web Application

```bash
python -m streamlit run app.py
```
Open **http://localhost:8501** in your browser.

### 3. Run the FastAPI REST API Server

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Interactive OpenAPI / Swagger docs are available at **http://127.0.0.1:8000/docs**.

### 4. Run Automated Tests

```bash
python -m pytest -v
```

---

## 11. Demo Credentials

| Role | Username | Password | Purpose |
| :--- | :--- | :--- | :--- |
| Standard User | `demo_user` | `DemoPass123!` | Pre-seeded preferences & starter interactions across domains |
| Administrator | `admin` | `AdminPass123!` | Full access including `/models/retrain` and Admin Dashboard controls |

You can also register any new user account directly in the Streamlit sidebar or via `POST /users/register` to test cold-start onboarding.

---

## 12. REST API Endpoints

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | API health & loaded model status |
| `GET` | `/items` | Optional | Search, filter (`domain`, `category`, `genre`, `q`), sort & paginate items |
| `GET` | `/items/{item_id}` | Public | Retrieve detailed metadata for a single item |
| `GET` | `/recommendations/{user_id}` | Owner / Demo | Top-N recommendations (`algorithm`, `domain`, `top_n`, custom hybrid weights) |
| `GET` | `/recommendations/similar/{item_id}` | Public | Similar items (`hybrid`, `content_based`, `item_cf`) |
| `POST` | `/users/register` | Public | Register user with cold-start category/genre preferences |
| `POST` | `/users/login` | Public | Authenticate & receive signed Bearer token |
| `GET` | `/users/{user_id}/history` | Owner / Admin | Private ratings, favorites, views, interactions & search history |
| `PUT` | `/users/{user_id}/preferences` | Owner / Admin | Update preferred domains, categories & genres |
| `POST` | `/interactions/rate` | Bearer Token | Submit/update 1–5 star rating |
| `POST` | `/interactions/like` | Bearer Token | Record `like`, `dislike`, `favorite`, `unfavorite`, or `purchase` |
| `POST` | `/interactions/view` | Bearer Token | Log item detail view |
| `POST` | `/interactions/search` | Bearer Token | Log search query for search-based personalization |
| `GET` | `/models/performance` | Public | Offline evaluation comparison metrics |
| `POST` | `/models/retrain` | Admin Only | Retrain all 6 models on live SQLite database & refresh benchmarks |
| `GET` | `/admin/stats` | Public | Live DB counts, provenance report & model status |

---

## 13. Application Pages (Streamlit)

1. **Home Dashboard** — Personalized KPIs, Hybrid For-You feed, Bayesian Popularity trending picks, top-rated highlights, and recently viewed items.
2. **Discover** — Live search (logged to `SearchHistory`), domain/category/genre filters, sorting, pagination, and inline rating/like/favorite actions.
3. **For You** — Algorithm selector across all 6 engines, configurable Hybrid weight sliders, Top 5/10/20 toggle, and signal-grounded explanation cards.
4. **Similar Items** — Seed item explorer comparing Hybrid, Content-Based TF-IDF, and Item-CF similarity.
5. **User Profile** — Cold-start category/genre editor, rating history, favorites grid, interaction timeline, and search log.
6. **Model Analytics** — Interactive Plotly benchmarks for RMSE/MAE, Precision/Recall/F1/MAP/NDCG@10, Coverage vs Diversity, and rating distributions.
7. **Admin / Dataset** — Explicit real vs. synthetic provenance table, preprocessing audit report, and live model retraining trigger.

---

## 14. Future Improvements

- Implicit-feedback BPR / LightFM / Neural Collaborative Filtering (NCF) ranking models.
- Sentence-transformer dense embeddings (e.g., `all-MiniLM-L6-v2`) to complement TF-IDF lexical similarity.
- PostgreSQL + Redis caching backend for horizontal multi-worker deployment.
- Online A/B testing framework tracking live CTR and conversion uplift.
