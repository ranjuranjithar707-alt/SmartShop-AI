"""Hybrid recommendation ranking: BM25 relevance + preference fit + trust + price fit."""

from .nlp import contains_phrase
from .preferences import CONCEPTS

HUMAN_CONCEPT = {
    "anc": "noise cancelling",
    "5g": "5G",
    "oled": "OLED display",
    "gps": "GPS",
    "ai": "AI features",
    "eco": "eco-friendly build",
    "best value": "value for money",
    "open-ear": "open-ear design",
}


def concept_label(concept):
    return HUMAN_CONCEPT.get(concept, concept.replace("-", " "))


def _product_text(product):
    parts = [
        product.get("name", ""),
        product.get("description", ""),
        " ".join(product.get("tags", []) or []),
        " ".join(str(v) for v in (product.get("specs") or {}).values()),
    ]
    return " ".join(parts).lower()


def concept_matches(product, concept):
    """True when the product plausibly satisfies the shopper concept."""
    tags = set(product.get("tags") or [])
    if concept in tags:
        return True
    text = _product_text(product)
    phrases = CONCEPTS.get(concept, [concept])
    if any(contains_phrase(text, phrase) for phrase in phrases):
        return True
    # tag families: "rugged" implies durable, "gaming" implies performance
    families = {
        "performance": {"gaming", "performance", "creator", "flagship"},
        "durable": {"rugged", "durable"},
        "rugged": {"rugged", "durable"},
        "premium": {"flagship", "premium"},
        "budget": {"budget", "best value"},
        "lightweight": {"lightweight", "portable"},
        "travel": {"travel", "portable", "lightweight"},
        "waterproof": {"waterproof", "water-resistant"},
        "water-resistant": {"water-resistant", "waterproof"},
        "running": {"running", "sport"},
        "sport": {"sport", "running", "fitness"},
        "fitness": {"fitness", "sport", "health"},
        "health": {"health", "fitness", "sleep"},
        "school": {"student"},
        "work": {"office", "work"},
        "compact": {"compact", "lightweight"},
    }
    return bool(tags & families.get(concept, set()))


def price_fit(product, prefs):
    """0..1 score: how well the price fits the requested budget."""
    price = product["price"]
    low = prefs.get("budget_min")
    high = prefs.get("budget_max")
    around = prefs.get("around")
    if around:
        distance = abs(price - around) / around
        return max(0.0, 1.0 - min(distance, 1.0) * 0.7)
    if low is None and high is None:
        return 0.7
    if low is None and high is not None:
        if price <= high:
            return 1.0 - 0.1 * (price / high) if high else 1.0
        return 0.0
    if high is None and low is not None:
        if price >= low:
            return 1.0 - 0.15 * min((price - low) / max(low, 1), 1.0)
        return 0.0
    if low <= price <= high:
        span = max(high - low, 1)
        return 1.0 - 0.1 * ((price - low) / span)
    if price < low:
        return 0.85
    return 0.0


def _budget_pref_score(product, prefs):
    """Lower is better inside a budget window - value oriented shoppers get better picks."""
    if prefs.get("around") or prefs.get("budget_max") is None:
        return 0.7
    return 0.55 + 0.45 * (1 - min(product["price"] / prefs["budget_max"], 1.0)) * 0.5


def _apply_filters(catalog, prefs, exclude_ids, min_trust_override=None):
    pool = [p for p in catalog.products if p["id"] not in exclude_ids]
    relax = {"budget": False, "min_trust": False, "brand": False, "category": False, "notes": []}

    filtered = pool
    if prefs.get("category"):
        cat_pool = [p for p in filtered if p["category"] == prefs["category"]]
        if cat_pool:
            filtered = cat_pool
            # only category-specific concepts make sense
            prefs = dict(prefs)
        else:
            relax["category"] = True
            relax["notes"].append("No products left in that category after other filters.")

    if prefs.get("brand"):
        brand_pool = [p for p in filtered if p["brand"].lower() == prefs["brand"].lower()]
        if brand_pool:
            filtered = brand_pool
        else:
            relax["brand"] = True
            relax["notes"].append(f"No {prefs['brand']} products matched the other filters, so I widened the search.")

    trust_min = min_trust_override if min_trust_override is not None else prefs.get("min_trust")
    if trust_min:
        trusted = [p for p in filtered if catalog.trust[p["id"]]["score"] >= trust_min]
        if trusted:
            filtered = trusted
        else:
            relaxed = [p for p in filtered if catalog.trust[p["id"]]["score"] >= trust_min - 10]
            if relaxed:
                filtered = relaxed
                relax["min_trust"] = True
                relax["notes"].append(f"No products reached a trust score of {trust_min}; showing the closest {trust_min - 10}+ options.")
            else:
                relax["min_trust"] = True
                relax["notes"].append(f"No products reached a trust score of {trust_min}; showing the most trusted matches instead.")

    if prefs.get("verified_only"):
        verified = [
            p for p in filtered
            if catalog.trust[p["id"]]["stats"]["verified_ratio"] >= 0.7
        ]
        if verified:
            filtered = verified

    low, high = prefs.get("budget_min"), prefs.get("budget_max")
    if low is not None or high is not None:
        in_budget = filtered
        if low is not None:
            in_budget = [p for p in in_budget if p["price"] >= low * 0.9]
        if high is not None:
            in_budget = [p for p in in_budget if p["price"] <= high]
        if not in_budget and high is not None and not prefs.get("around"):
            stretch = [p for p in filtered if p["price"] <= high * 1.3 and (low is None or p["price"] >= low * 0.9)]
            if stretch:
                in_budget = stretch
                relax["budget"] = True
                relax["notes"].append(
                    f"Nothing fit under ${high:,.0f}, so the closest options slightly above budget are shown."
                )
        if not in_budget:
            relax["budget"] = True
            filter_low = low
            candidates = [p for p in filtered if (low is None or p["price"] >= low * 0.9)]
            if candidates:
                in_budget = sorted(candidates, key=lambda p: abs(p["price"] - (high if high is not None else low)))[:3]
                relax["notes"].append("Nothing matched the budget exactly, so the closest prices are shown.")
            else:
                in_budget = filtered[:3]
                relax["notes"].append("Budget range was too narrow for this catalog, so filters were widened.")
        filtered = in_budget

    return filtered, relax


def rank_products(
    catalog,
    index,
    prefs,
    query_text=None,
    exclude_ids=None,
    limit=6,
    bm25_scores=None,
    min_trust_override=None,
):
    """Rank the catalog for a shopper request. Returns (ranked_items, relax_info)."""
    exclude_ids = set(exclude_ids or ())
    pool, relax = _apply_filters(catalog, prefs, exclude_ids, min_trust_override)
    if not pool:
        pool = [p for p in catalog.products if p["id"] not in exclude_ids]
        relax["notes"].append("No products matched every filter, so the full catalog is being searched.")

    query = (query_text or "").strip()
    scores_map = bm25_scores if bm25_scores is not None else (index.search(query) if query else {})
    # concepts that are already captured as prefs still act as relevance words
    max_bm25 = max((scores_map.get(p["id"], 0) for p in pool), default=0.0)

    concepts = [c for c in (prefs.get("concepts") or [])]
    weights = {"relevance": 0.34, "preference": 0.28, "trust": 0.24, "price": 0.14}
    if not concepts:
        weights["preference"] = 0.0
    if max_bm25 <= 0:
        weights["relevance"] = 0.0
    total_weight = sum(weights.values())

    ranked = []
    for product in pool:
        pid = product["id"]
        trust = catalog.trust[pid]
        matched_concepts = [c for c in concepts if concept_matches(product, c)]
        pref_score = (len(matched_concepts) / len(concepts)) if concepts else 0.0
        relevance = (scores_map.get(pid, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
        trust_score = trust["score"] / 100.0
        budget_component = price_fit(product, prefs) * 0.65 + _budget_pref_score(product, prefs) * 0.35

        final = (
            weights["relevance"] * relevance
            + weights["preference"] * pref_score
            + weights["trust"] * trust_score
            + weights["price"] * budget_component
        ) / total_weight

        sort_pref = prefs.get("sort")
        if sort_pref == "price_asc":
            final += 0.25 * (1 - min(product["price"] / 2000, 1.0))
        elif sort_pref == "price_desc":
            final += 0.25 * min(product["price"] / 2000, 1.0)
        elif sort_pref == "trust_desc":
            final += 0.25 * trust_score
        elif sort_pref == "rating_desc":
            final += 0.25 * (trust["stats"]["avg_rating"] / 5.0)
        elif sort_pref == "reviews_desc":
            final += 0.25 * min(trust["stats"]["review_count"] / 150, 1.0)

        reasons = build_reasons(product, trust, prefs, matched_concepts)
        ranked.append(
            {
                "product": product,
                "score": round(final, 4),
                "reasons": reasons,
                "matched_concepts": matched_concepts,
                "component_scores": {
                    "relevance": round(relevance, 3),
                    "preference": round(pref_score, 3),
                    "trust": round(trust_score, 3),
                    "price": round(budget_component, 3),
                },
            }
        )

    ranked.sort(key=lambda item: (-item["score"], -catalog.trust[item["product"]["id"]]["score"], item["product"]["price"]))
    return ranked[:limit], relax


def build_reasons(product, trust, prefs, matched_concepts):
    reasons = []
    if matched_concepts:
        shown = [concept_label(c) for c in matched_concepts[:3]]
        extra = len(matched_concepts) - len(shown)
        label = "Matches " + ", ".join(shown) + (f" +{extra} more" if extra > 0 else "")
        reasons.append(label)
    stats = trust["stats"]
    reasons.append(
        f"Trust {trust['score']}/{100} ({trust['grade']} grade) from {stats['review_count']} reviews · {round(stats['verified_ratio'] * 100)}% verified"
    )
    high = prefs.get("budget_max")
    low = prefs.get("budget_min")
    if high and product["price"] <= high:
        reasons.append(f"Fits budget: ${product['price']:,.0f} vs your ${high:,.0f} limit")
    elif low and product["price"] >= low:
        reasons.append(f"Above your ${low:,.0f} minimum at ${product['price']:,.0f}")
    if trust.get("pros"):
        reasons.append("Praised for " + ", ".join(p["label"] for p in trust["pros"][:2]))
    if trust.get("cons") and trust.get("risk", {}).get("level") != "high":
        worst = trust["cons"][0]
        if worst.get("polarity", 0) < -0.15:
            reasons.append(f"Watch out: {worst['label']} reviews are mixed")
    return reasons[:5]


def category_fallback(catalog, prefs):
    """When a strict category has no matches, suggest the largest related category."""
    if not prefs.get("category"):
        return None
    categories = [c["key"] for c in catalog.categories if c["key"] != prefs["category"]]
    return categories[0] if categories else None
