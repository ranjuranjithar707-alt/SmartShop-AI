"""BM25 retrieval + filtered product search over the catalog."""

import math
from collections import Counter

from .nlp import normalize

SORT_OPTIONS = {
    "relevance": "Best match",
    "recommended": "Recommended",
    "price_asc": "Price: low to high",
    "price_desc": "Price: high to low",
    "trust_desc": "Trust score",
    "rating_desc": "Customer rating",
    "reviews_desc": "Most reviewed",
    "name": "Name A-Z",
}


def _doc_text(product):
    parts = [
        product.get("name", ""),
        product.get("brand", ""),
        product.get("category", ""),
        product.get("category_label", ""),
        " ".join(product.get("tags", []) or []),
        " ".join(product.get("tags", []) or []),  # tags count double
        " ".join(product.get("aliases", []) or []),
        product.get("description", ""),
        " ".join(str(v) for v in (product.get("specs") or {}).values()),
    ]
    return " ".join(parts)


class BM25Index:
    """Classic BM25 over product documents (k1=1.5, b=0.75)."""

    def __init__(self, catalog, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = [p["id"] for p in catalog.products]
        self.tfs = {}
        self.lengths = {}
        df = Counter()
        for product in catalog.products:
            tokens = normalize(_doc_text(product), expand=False, keep_stopwords=True)
            counts = Counter(tokens)
            self.tfs[product["id"]] = counts
            self.lengths[product["id"]] = len(tokens)
            for token in counts:
                df[token] += 1
        self.n_docs = len(self.doc_ids)
        self.avg_len = (sum(self.lengths.values()) / self.n_docs) if self.n_docs else 1.0
        self.idf = {
            token: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in df.items()
        }

    def search(self, query_text):
        """Return {product_id: score} for documents sharing at least one query term."""
        query_tokens = normalize(query_text, expand=True)
        if not query_tokens:
            return {}
        scores = {}
        for pid in self.doc_ids:
            tf = self.tfs[pid]
            dl = self.lengths[pid] or 1
            score = 0.0
            for token in set(query_tokens):
                freq = tf.get(token, 0)
                if not freq:
                    continue
                idf = self.idf.get(token, 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                score += idf * (freq * (self.k1 + 1)) / denom
            if score > 0:
                scores[pid] = round(score, 4)
        return scores


def search_catalog(
    catalog,
    index,
    q=None,
    category=None,
    brand=None,
    min_price=None,
    max_price=None,
    min_trust=None,
    sort="relevance",
    limit=None,
    exclude_ids=None,
):
    """Filter + rank products for the catalog endpoint. Returns a list of cards."""
    q = (q or "").strip()
    query_scores = index.search(q) if q else {}
    exclude = set(exclude_ids or [])
    results = []

    for product in catalog.products:
        pid = product["id"]
        if pid in exclude:
            continue
        if q and pid not in query_scores:
            continue
        if category and product["category"] != category:
            continue
        if brand and product["brand"].lower() != str(brand).lower():
            continue
        if min_price is not None and product["price"] < min_price:
            continue
        if max_price is not None and product["price"] > max_price:
            continue
        trust = catalog.trust.get(pid, {}).get("score", 0)
        if min_trust is not None and trust < min_trust:
            continue
        results.append((product, query_scores.get(pid, 0.0), trust))

    def price_key(item):
        return item[0]["price"]

    if sort == "price_asc":
        results.sort(key=price_key)
    elif sort == "price_desc":
        results.sort(key=price_key, reverse=True)
    elif sort == "trust_desc":
        results.sort(key=lambda item: (-item[2], price_key(item)))
    elif sort == "rating_desc":
        results.sort(key=lambda item: (-catalog.trust.get(item[0]["id"], {}).get("stats", {}).get("avg_rating", 0), -item[2]))
    elif sort == "reviews_desc":
        results.sort(key=lambda item: -catalog.trust.get(item[0]["id"], {}).get("stats", {}).get("review_count", 0))
    elif sort == "name":
        results.sort(key=lambda item: item[0]["name"].lower())
    elif sort in ("relevance", "recommended"):
        if q:
            results.sort(key=lambda item: (-item[1], -item[2]))
        else:
            results.sort(key=lambda item: (-item[2], price_key(item)))

    if limit:
        results = results[:limit]
    return [
        catalog.card(product, [f"Search relevance {score:.2f}"] if q and score else None)
        for product, score, _trust in results
    ]


def highlight_terms(q):
    return sorted(set(normalize(q or "", expand=True)))
