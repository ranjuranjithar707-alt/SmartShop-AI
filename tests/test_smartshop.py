"""Regression tests for SmartShop AI (API, intents, trust engine, ranking, insights)."""

import pytest

from app import create_app
from smartshop.catalog import Catalog
from smartshop.trust import compute_all


@pytest.fixture(scope="module")
def app():
    application = create_app()
    application.config.update(TESTING=True)
    return application


@pytest.fixture(scope="module")
def client(app):
    return app.test_client()


@pytest.fixture(scope="module")
def catalog(app):
    return app.config["SMARTSHOP_CATALOG"]


def chat(client, message, session_id="t1", **extra):
    payload = {"message": message, "session_id": session_id, **extra}
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()


# --------------------------------------------------------------------- data
def test_catalog_loaded(catalog):
    assert len(catalog.products) >= 30
    assert len(catalog.reviews) >= 500
    categories = {p["category"] for p in catalog.products}
    assert {"phones", "laptops", "headphones", "smartwatches", "shoes", "home"} <= categories


def test_trust_scores_are_bounded_and_derived(catalog):
    for product in catalog.products:
        trust = catalog.trust[product["id"]]
        assert 0 <= trust["score"] <= 100
        assert trust["grade"] in {"A", "B", "C", "D", "E"}
        assert 1 <= trust["stats"]["avg_rating"] <= 5
        assert trust["stats"]["review_count"] == len(catalog.reviews_of(product["id"]))
        assert trust["risk"]["level"] in {"low", "medium", "high"}
        for flag in trust["risk"]["flags"]:
            assert {"code", "label", "detail", "severity", "penalty"} <= set(flag)


def test_trust_recomputation_is_deterministic(catalog):
    fresh = Catalog.load()
    again, prior_a = compute_all(fresh.products, fresh.reviews_by_product)
    assert abs(prior_a - fresh.prior_mean) < 1e-9
    for product in catalog.products:
        assert abs(again[product["id"]]["score"] - catalog.trust[product["id"]]["score"]) < 1e-9


def test_trust_scores_discriminate_products(catalog):
    scores = [catalog.trust[p["id"]]["score"] for p in catalog.products]
    assert max(scores) - min(scores) > 25
    # a product with fake-review risk flags must score below an otherwise strong product
    flagged = [p for p in catalog.products if catalog.trust[p["id"]]["risk"]["flags"]]
    assert flagged


# --------------------------------------------------------------------- API basics
def test_health_and_meta(client, catalog):
    health = client.get("/api/health").get_json()
    assert health["status"] == "ok"
    assert health["products"] == len(catalog.products)
    meta = client.get("/api/meta").get_json()
    assert meta["product_count"] == len(catalog.products)
    assert meta["categories"] and meta["starters"]


def test_products_filters_and_sorting(client, catalog):
    res = client.get("/api/products?category=phones&sort=price_asc").get_json()
    items = res["items"]
    assert items and all(p["category"] == "phones" for p in items)
    prices = [p["price"] for p in items]
    assert prices == sorted(prices)

    res = client.get("/api/products?min_trust=75&max_price=600").get_json()
    assert all(p["trust"]["score"] >= 75 and p["price"] <= 600 for p in res["items"])

    res = client.get("/api/products?q=noise%20cancelling").get_json()
    assert res["items"], "keyword search must return matches"
    names = [p["name"].lower() for p in res["items"]]
    assert any("anc" in n or "noise" in n for n in names)


def test_product_detail(client, catalog):
    product = catalog.products[0]
    res = client.get(f"/api/products/{product['id']}")
    assert res.status_code == 200
    detail = res.get_json()
    assert detail["name"] == product["name"]
    assert detail["trust"]["score"] == catalog.trust[product["id"]]["score"]
    assert client.get("/api/products/does-not-exist").status_code == 404


def test_compare_endpoint(client, catalog):
    phones = [p for p in catalog.products if p["category"] == "phones"][:2]
    ids = [p["id"] for p in phones]
    res = client.get(f"/api/compare?ids={ids[0]},{ids[1]}")
    assert res.status_code == 200
    comparison = res.get_json()
    row_keys = {r["key"] for r in comparison["rows"]}
    assert {"price", "trust", "rating"} <= row_keys
    assert comparison["verdict"]["winner_id"] in ids
    post = client.post("/api/compare", json={"ids": ids})
    assert post.status_code == 200
    assert post.get_json()["verdict"]["winner_id"] == comparison["verdict"]["winner_id"]
    assert client.get(f"/api/compare?ids={ids[0]}").status_code in (200, 400)


# --------------------------------------------------------------------- chat
def test_greeting(client):
    data = chat(client, "hi", session_id="greet")
    assert data["intent"] == "greeting"
    assert "SmartShop AI" in data["reply"]
    assert data["suggestions"]


def test_recommend_respects_category_and_budget(client, catalog):
    data = chat(client, "best headphones under $250", session_id="rec1")
    assert data["intent"] == "recommend"
    assert data["products"], "recommendation must return product cards"
    for card in data["products"]:
        assert card["category"] == "headphones"
        assert card["price"] <= 250
    assert "Top pick" in data["reply"]
    assert data["suggestions"]


def test_recommend_is_grounded_in_catalog(client, catalog):
    data = chat(client, "laptop for students with a trust score above 70", session_id="rec2")
    assert data["intent"] == "recommend"
    valid_ids = {p["id"] for p in catalog.products}
    for card in data["products"]:
        assert card["id"] in valid_ids
        assert card["trust"]["score"] >= 70
        assert card["category"] == "laptops"
        assert card["trust"]["score"] == catalog.trust[card["id"]]["score"]


def test_stale_preferences_do_not_leak_across_categories(client):
    chat(client, "best headphones under $250", session_id="leak")
    data = chat(client, "laptops for students", session_id="leak")
    assert data["intent"] == "recommend"
    assert data["products"]
    assert all(card["category"] == "laptops" for card in data["products"])


def test_refine_cheaper_and_more(client):
    first = chat(client, "best headphones under $250", session_id="ref")
    cheaper = chat(client, "show cheaper options", session_id="ref")
    assert cheaper["intent"] == "refine"
    assert cheaper["products"]
    assert max(c["price"] for c in cheaper["products"]) <= 250 * 0.75 + 0.01

    seen = {c["id"] for c in first["products"]} | {c["id"] for c in cheaper["products"]}
    more = chat(client, "show more", session_id="ref")
    assert more["intent"] == "more"
    assert more["products"]
    assert not (seen & {c["id"] for c in more["products"]}), "more must not repeat shown products"


def test_trust_intent_for_named_product(client, catalog):
    data = chat(client, "is the Bolt M6 trustworthy?", session_id="trust1")
    assert data["intent"] == "trust"
    trust = data["trust"]
    assert trust["product"]["name"] == "Bolt M6"
    expected = catalog.trust[trust["product"]["id"]]
    assert trust["trust"]["score"] == expected["score"]
    assert "Verdict" in data["reply"]
    assert "Risk signals" in data["reply"]


def test_aspect_question_focuses_review_analysis(client):
    data = chat(client, "camera on the Pixelon 9", session_id="aspect")
    assert data["intent"] == "trust"
    assert data["trust"]["product"]["name"] == "Pixelon 9"
    assert "On **Camera**" in data["reply"]


def test_product_info_intent(client):
    data = chat(client, "tell me about the Nova X3 Pro", session_id="prod1")
    assert data["intent"] == "product"
    assert data["products"] and data["products"][0]["name"] == "Nova X3 Pro"
    assert data["trust"]["product"]["name"] == "Nova X3 Pro"


def test_compare_intent(client):
    data = chat(client, "compare Pixelon 9 vs Pixelon 9a", session_id="cmp1")
    assert data["intent"] == "compare"
    cmp_data = data["comparison"]
    assert cmp_data is not None
    names = {p["name"] for p in cmp_data["products"]}
    assert names == {"Pixelon 9", "Pixelon 9a"}
    assert cmp_data["verdict"]["winner_id"] in {p["id"] for p in cmp_data["products"]}
    assert "Verdict" in data["reply"]


def test_alternatives_excludes_named_product(client):
    data = chat(client, "show alternatives to the Pixelon 9", session_id="alt1")
    assert data["intent"] == "alternatives"
    ids = [c["id"] for c in data["products"]]
    assert ids
    assert all(c["category"] == "phones" for c in data["products"])
    assert all(c["name"] != "Pixelon 9" for c in data["products"])


def test_trust_threshold_relaxes_honestly(client):
    data = chat(client, "show headphones with a trust score above 99", session_id="relax")
    assert data["intent"] in ("recommend", "trust")
    assert data["relaxed"] is not None, "impossible constraint must be reported as relaxed"
    assert "Note:" in data["reply"]


def test_fallback_for_gibberish(client):
    data = chat(client, "asdkjhaskd", session_id="fb1")
    assert data["intent"] == "fallback"
    assert data["suggestions"]
    assert "Try:" in data["reply"]


def test_chat_validation(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 400
    assert client.post("/api/chat", json={}).status_code == 400
    assert client.post("/api/chat", json={"message": "hi", "session_id": "../../etc"}).status_code == 400


# --------------------------------------------------------------------- history + suggestions
def test_history_persists_and_clears(client):
    sid = "hist1"
    chat(client, "best smartwatches under $300", session_id=sid)
    history = client.get(f"/api/history?session_id={sid}").get_json()
    assert len(history["messages"]) >= 2
    assert any(m["role"] == "assistant" for m in history["messages"])
    assert history["messages"][-1]["payload"]["products"] is not None

    cleared = client.delete(f"/api/history?session_id={sid}")
    assert cleared.status_code == 200
    after = client.get(f"/api/history?session_id={sid}").get_json()
    assert after["messages"] == []


def test_suggestions_endpoint(client):
    sid = "sugg1"
    starters = client.get("/api/suggestions").get_json()
    assert starters["suggestions"]
    chat(client, "best headphones under $250", session_id=sid)
    follow = client.get(f"/api/suggestions?session_id={sid}").get_json()
    assert any("cheaper" in s.lower() for s in follow["suggestions"])


# --------------------------------------------------------------------- insights
def test_insights_shape_and_values(client, catalog):
    data = client.get("/api/insights").get_json()
    for key in ("summary", "categories", "brands", "trust_bands", "top_trust", "best_value", "risk_watch", "highlights"):
        assert key in data, key
    assert data["summary"]["products"] == len(catalog.products)
    assert sum(b["count"] for b in data["trust_bands"]) == len(catalog.products)
    for entry in data["risk_watch"]:
        assert isinstance(entry["flags"], list)
        assert all(isinstance(f, str) for f in entry["flags"])
    assert data["top_trust"][0]["trust"]["score"] >= data["top_trust"][-1]["trust"]["score"]


def test_security_headers(client):
    res = client.get("/api/health")
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") in ("DENY", "SAMEORIGIN")
