"""In-memory catalog of products and their computed trust analyses."""

import json
import pathlib
from collections import defaultdict

from .trust import compute_all

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"


class Catalog:
    """Products + reviews + pre-computed trust analysis, loaded once at startup."""

    def __init__(self, products, reviews):
        self.products = list(products)
        self.reviews = list(reviews)
        self.by_id = {p["id"]: p for p in self.products}

        reviews_by_product = defaultdict(list)
        for review in self.reviews:
            reviews_by_product[review.get("product_id")].append(review)
        self.reviews_by_product = reviews_by_product
        self.trust, self.prior_mean = compute_all(self.products, reviews_by_product)

        self.category_labels = {}
        self.category_aliases = {}
        for product in self.products:
            key = product["category"]
            label = product.get("category_label") or key.title()
            self.category_labels[key] = label
            aliases = set(self.category_aliases.get(key, []))
            aliases.update(product.get("aliases") or [])
            aliases.update({key, label.lower(), key.rstrip("s")})
            self.category_aliases[key] = sorted(aliases)

        counts = defaultdict(int)
        prices = defaultdict(list)
        for product in self.products:
            counts[product["category"]] += 1
            prices[product["category"]].append(product["price"])
        self.categories = [
            {
                "key": key,
                "label": self.category_labels[key],
                "count": counts[key],
                "avg_price": round(sum(prices[key]) / len(prices[key]), 2),
            }
            for key in sorted(counts, key=lambda k: -counts[k])
        ]
        self.brands = sorted({p["brand"] for p in self.products})
        all_prices = [p["price"] for p in self.products] or [0]
        self.price_range = (min(all_prices), max(all_prices))
        self.review_dates = sorted(r.get("date", "") for r in self.reviews if r.get("date"))
        self.last_updated = self.review_dates[-1] if self.review_dates else ""

    @classmethod
    def load(cls, data_dir=None):
        directory = pathlib.Path(data_dir) if data_dir else DATA_DIR
        products = json.loads((directory / "products.json").read_text(encoding="utf-8"))
        reviews = json.loads((directory / "reviews.json").read_text(encoding="utf-8"))
        return cls(products, reviews)

    # ------------------------------------------------------------------ access
    def get(self, product_id):
        return self.by_id.get(product_id)

    def exists(self, product_id):
        return product_id in self.by_id

    def trust_of(self, product_id):
        return self.trust.get(product_id)

    def reviews_of(self, product_id):
        return self.reviews_by_product.get(product_id, [])

    def category_label(self, key):
        return self.category_labels.get(key, str(key).title())

    def card(self, product_or_id, reasons=None):
        product = product_or_id
        if isinstance(product_or_id, str):
            product = self.by_id.get(product_or_id) or {}
        pid = product.get("id")
        trust = self.trust.get(pid, {})
        stats = trust.get("stats", {})
        card = {
            "id": pid,
            "name": product.get("name"),
            "brand": product.get("brand"),
            "category": product.get("category"),
            "category_label": product.get("category_label") or self.category_label(product.get("category", "")),
            "price": product.get("price"),
            "currency": product.get("currency", "USD"),
            "icon": product.get("icon", "🛍️"),
            "accent": product.get("accent", "#4f7cff"),
            "tags": product.get("tags", []),
            "description": product.get("description", ""),
            "rating": stats.get("avg_rating", 0),
            "review_count": stats.get("review_count", 0),
            "trust": {
                "score": trust.get("score", 0),
                "grade": trust.get("grade", "?"),
                "label": trust.get("label", ""),
                "star_rating": trust.get("star_rating", 0),
                "risk_level": trust.get("risk", {}).get("level", "low"),
            },
            "pros": [p["label"] for p in trust.get("pros", [])][:2],
            "cons": [c["label"] for c in trust.get("cons", [])][:2],
        }
        if reasons:
            card["reasons"] = list(reasons)
        return card

    def cards(self, ids, reasons_by_id=None):
        out = []
        for pid in ids:
            if pid in self.by_id:
                out.append(self.card(pid, (reasons_by_id or {}).get(pid)))
        return out

    def detail(self, product_id):
        product = self.by_id.get(product_id)
        if not product:
            return None
        payload = self.card(product)
        payload["specs"] = product.get("specs", {})
        payload["trust"] = self.trust.get(product_id, {})
        return payload

    def meta(self):
        return {
            "categories": self.categories,
            "brands": self.brands,
            "price_range": {"min": self.price_range[0], "max": self.price_range[1]},
            "trust_range": {
                "min": min((t["score"] for t in self.trust.values()), default=0),
                "max": max((t["score"] for t in self.trust.values()), default=100),
            },
            "product_count": len(self.products),
            "review_count": len(self.reviews),
            "last_updated": self.last_updated,
        }
