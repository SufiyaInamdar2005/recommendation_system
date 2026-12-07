"""Integration tests for FastAPI REST endpoints, SQLite persistence, and authorization."""

from __future__ import annotations


def test_health_and_items_endpoints(api_client):
    res = api_client.get("/health")
    assert res.status_code == 200
    assert res.json()["initialized"] is True

    items_res = api_client.get("/items?domain=movie&limit=5")
    assert items_res.status_code == 200
    data = items_res.json()
    assert data["total"] >= 1
    assert all(i["domain"] == "movie" for i in data["items"])

    first_id = data["items"][0]["item_id"]
    single = api_client.get(f"/items/{first_id}")
    assert single.status_code == 200
    assert single.json()["item_id"] == first_id

    missing = api_client.get("/items/999999")
    assert missing.status_code == 404


def test_auth_registration_privacy_and_live_personalization(api_client):
    # 1. Register user A with onboarding preferences
    reg_a = api_client.post(
        "/users/register",
        json={
            "username": "alice_test",
            "email": "alice@example.com",
            "password": "StrongPassword1!",
            "preferred_categories": ["Sci-Fi", "Science Fiction"],
            "preferred_genres": ["Sci-Fi", "Thriller"],
        },
    )
    assert reg_a.status_code == 201
    token_a = reg_a.json()["access_token"]
    uid_a = reg_a.json()["user"]["user_id"]

    # Duplicate username fails cleanly
    dup = api_client.post(
        "/users/register",
        json={"username": "alice_test", "password": "StrongPassword1!"},
    )
    assert dup.status_code == 409

    # Register user B
    reg_b = api_client.post(
        "/users/register",
        json={"username": "bob_test", "password": "StrongPassword1!"},
    )
    assert reg_b.status_code == 201
    token_b = reg_b.json()["access_token"]

    # Unauthenticated history access fails (401)
    assert api_client.get(f"/users/{uid_a}/history").status_code == 401
    # User B cannot read User A's private history or recommendations (403)
    assert (
        api_client.get(
            f"/users/{uid_a}/history", headers={"Authorization": f"Bearer {token_b}"}
        ).status_code
        == 403
    )
    assert (
        api_client.get(
            f"/recommendations/{uid_a}", headers={"Authorization": f"Bearer {token_b}"}
        ).status_code
        == 403
    )

    # Cold-start recommendations for User A succeed with User A's token
    recs_before = api_client.get(
        f"/recommendations/{uid_a}?algorithm=hybrid&top_n=5",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert recs_before.status_code == 200
    assert recs_before.json()["is_cold_start"] is True
    assert len(recs_before.json()["recommendations"]) > 0

    # User A rates an item, likes an item, views an item
    target_item_id = recs_before.json()["recommendations"][0]["item"]["item_id"]
    rate_res = api_client.post(
        "/interactions/rate",
        json={"item_id": target_item_id, "rating": 5.0},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert rate_res.status_code == 200

    like_res = api_client.post(
        "/interactions/like",
        json={"item_id": target_item_id, "action": "favorite"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert like_res.status_code == 200

    view_res = api_client.post(
        "/interactions/view",
        json={"item_id": target_item_id},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert view_res.status_code == 200

    # Recommendations now exclude the rated item and are no longer cold-start
    recs_after = api_client.get(
        f"/recommendations/{uid_a}?algorithm=hybrid&top_n=5",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert recs_after.status_code == 200
    assert recs_after.json()["is_cold_start"] is False
    after_ids = [r["item"]["item_id"] for r in recs_after.json()["recommendations"]]
    assert target_item_id not in after_ids

    # History endpoint persists all actions
    hist = api_client.get(
        f"/users/{uid_a}/history",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert hist.status_code == 200
    assert len(hist.json()["ratings"]) == 1
    assert len(hist.json()["favorites"]) == 1
    assert len(hist.json()["recently_viewed"]) == 1

    # Similar items endpoint
    sim_res = api_client.get(f"/recommendations/similar/{target_item_id}?top_n=3")
    assert sim_res.status_code == 200
    assert len(sim_res.json()["similar_items"]) > 0


def test_models_performance_and_admin_retrain(api_client):
    perf = api_client.get("/models/performance")
    assert perf.status_code == 200
    assert perf.json()["best_model"] == "hybrid"

    # Normal user cannot retrain (403)
    reg = api_client.post("/users/register", json={"username": "normal_u", "password": "Password123!"})
    user_tok = reg.json()["access_token"]
    denied = api_client.post("/models/retrain", headers={"Authorization": f"Bearer {user_tok}"})
    assert denied.status_code == 403

    # Admin login succeeds & retrains
    adm_login = api_client.post("/users/login", json={"username": "admin", "password": "AdminPass123!"})
    assert adm_login.status_code == 200
    adm_tok = adm_login.json()["access_token"]
    retrain = api_client.post(
        "/models/retrain",
        json={"run_evaluation": False},
        headers={"Authorization": f"Bearer {adm_tok}"},
    )
    assert retrain.status_code == 200
    assert retrain.json()["status"] == "ok"
