"""SmartShop AI — Flask entry point.

Serves the JSON API and the static single-page frontend on 0.0.0.0:PORT.
Run locally:  python app.py    (or: gunicorn -b 0.0.0.0:$PORT app:app)
"""

import os
import pathlib
import re

from flask import Flask, jsonify, request, send_from_directory

from smartshop import __version__
from smartshop.catalog import Catalog
from smartshop.chat import ChatEngine
from smartshop.compare import compare_products
from smartshop.insights import build_insights
from smartshop.retrieve import BM25Index, SORT_OPTIONS, search_catalog
from smartshop.sessions import SessionStore

BASE_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_MESSAGE_LENGTH = 1200
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _float_arg(name):
    raw = request.args.get(name)
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value != value or value < 0:  # NaN or negative
        return None
    return value


def create_app(data_dir=None, catalog=None):
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    app.config["JSON_SORT_KEYS"] = False
    try:
        app.json.sort_keys = False
    except Exception:  # pragma: no cover - older Flask
        pass

    catalog = catalog or Catalog.load(data_dir)
    search_index = BM25Index(catalog)
    engine = ChatEngine(catalog, search_index)
    insights = build_insights(catalog)
    sessions = SessionStore()

    app.config["SMARTSHOP_CATALOG"] = catalog
    app.config["SMARTSHOP_ENGINE"] = engine
    app.config["SMARTSHOP_SESSIONS"] = sessions

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'",
        )
        if response.mimetype == "application/json":
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------- API routes
    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "version": __version__,
            "products": len(catalog.products),
            "reviews": len(catalog.reviews),
            "last_updated": catalog.last_updated,
        })

    @app.get("/api/meta")
    def meta():
        payload = catalog.meta()
        payload["sort_options"] = [{"key": k, "label": v} for k, v in SORT_OPTIONS.items()]
        payload["starters"] = engine.starters
        return jsonify(payload)

    @app.get("/api/products")
    def products():
        q = request.args.get("q", "").strip()[:200]
        category = request.args.get("category", "").strip()[:40] or None
        brand = request.args.get("brand", "").strip()[:60] or None
        sort = request.args.get("sort", "relevance")
        if sort not in SORT_OPTIONS:
            sort = "relevance"
        limit_raw = request.args.get("limit", "60")
        try:
            limit = max(1, min(100, int(limit_raw)))
        except (TypeError, ValueError):
            limit = 60
        exclude = [value for value in request.args.get("exclude", "").split(",") if value]
        min_price = _float_arg("min_price")
        max_price = _float_arg("max_price")
        min_trust = _float_arg("min_trust")

        items = search_catalog(
            catalog,
            search_index,
            q=q or None,
            category=category,
            brand=brand,
            min_price=min_price,
            max_price=max_price,
            min_trust=min_trust,
            sort=sort,
            limit=limit,
            exclude_ids=exclude,
        )
        return jsonify({
            "items": items,
            "total": len(items),
            "catalog_total": len(catalog.products),
            "sort": sort,
            "applied": {
                "q": q or None,
                "category": category,
                "brand": brand,
                "min_price": min_price,
                "max_price": max_price,
                "min_trust": min_trust,
            },
        })

    @app.get("/api/products/<product_id>")
    def product_detail(product_id):
        detail = catalog.detail(product_id)
        if detail is None:
            return jsonify({"error": "product_not_found", "message": f"No product with id '{product_id}'."}), 404
        return jsonify(detail)

    @app.get("/api/compare")
    def compare_get():
        ids = [value.strip() for value in request.args.get("ids", "").split(",") if value.strip()]
        return _compare_response(ids)

    @app.post("/api/compare")
    def compare_post():
        data = request.get_json(silent=True) or {}
        ids = data.get("ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            return jsonify({"error": "invalid_ids", "message": "Send {\"ids\": [\"product-a\", \"product-b\"]}."}), 400
        return _compare_response(ids)

    def _compare_response(ids):
        if len(ids) < 2:
            return jsonify({"error": "need_two_products", "message": "Provide at least two product ids to compare."}), 400
        if len(ids) > 4:
            ids = ids[:4]
        comparison = compare_products(catalog, ids)
        if comparison is None:
            return jsonify({"error": "unknown_products", "message": "Those product ids are not in the catalog."}), 404
        return jsonify(comparison)

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "invalid_body", "message": "Send a JSON body like {\"message\": \"best phones under $500\"}."}), 400
        message = data.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "empty_message", "message": "Message must be a non-empty string."}), 400
        message = message.strip()
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify({"error": "message_too_long", "message": f"Keep messages under {MAX_MESSAGE_LENGTH} characters."}), 400
        session_id = data.get("session_id")
        if session_id is not None and (not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id)):
            return jsonify({"error": "invalid_session", "message": "session_id must be 1-64 letters, digits, '-' or '_'."}), 400
        history = data.get("history") if isinstance(data.get("history"), list) else None
        if history and len(history) > 20:
            history = history[-20:]

        session = sessions.get(session_id, client_history=history)
        sessions.append(session, "user", message)
        payload = engine.respond(message, session)
        payload["session_id"] = session["id"]
        sessions.append(session, "assistant", payload["reply"], payload=payload)
        return jsonify(payload)

    @app.get("/api/history")
    def history():
        session_id = request.args.get("session_id", "")
        if not session_id:
            return jsonify({"error": "missing_session", "message": "Pass ?session_id=..."}), 400
        messages = sessions.history(session_id)
        return jsonify({"session_id": session_id, "messages": messages, "count": len(messages)})

    @app.delete("/api/history")
    def clear_history():
        session_id = request.args.get("session_id", "")
        if not session_id:
            data = request.get_json(silent=True) or {}
            session_id = data.get("session_id", "") if isinstance(data, dict) else ""
        if not session_id or not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
            return jsonify({"error": "missing_session", "message": "Pass ?session_id=... or {\"session_id\": ...}"}), 400
        cleared = sessions.clear(session_id)
        return jsonify({"cleared": cleared, "session_id": session_id})

    @app.get("/api/insights")
    def insights_endpoint():
        return jsonify(insights)

    @app.get("/api/suggestions")
    def suggestions():
        session_id = request.args.get("session_id")
        session = sessions.get(session_id) if session_id else None
        return jsonify({"suggestions": engine.suggestions_for(session) if session else engine.starters[:6]})

    # ---------------------------------------------------------------- static
    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/favicon.ico")
    def favicon():
        return ("", 204)

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "not_found", "message": "Endpoint not found."}), 404
        return send_from_directory(STATIC_DIR, "index.html")

    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({"error": "method_not_allowed", "message": "Method not allowed for this endpoint."}), 405

    @app.errorhandler(413)
    def too_large(error):
        return jsonify({"error": "payload_too_large", "message": "Request body is too large."}), 413

    @app.errorhandler(500)
    def server_error(error):  # pragma: no cover
        return jsonify({"error": "server_error", "message": "Something went wrong. Please try again."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
