"""Catalog-wide shopping insights aggregated from reviews and trust scores."""

from collections import defaultdict


def _pct(part, total):
    return round(100.0 * part / total, 1) if total else 0.0


def build_insights(catalog):
    products = catalog.products
    trust = catalog.trust
    reviews = catalog.reviews
    total_reviews = len(reviews)

    verified_count = sum(
        round(trust[p["id"]]["stats"]["verified_ratio"] * trust[p["id"]]["stats"]["review_count"])
        for p in products
    )
    avg_price = round(sum(p["price"] for p in products) / len(products), 2) if products else 0
    avg_trust = round(sum(trust[p["id"]]["score"] for p in products) / len(products), 1) if products else 0
    avg_rating = round(sum(trust[p["id"]]["stats"]["avg_rating"] for p in products) / len(products), 2) if products else 0

    # ------------------------------------------------------------- categories
    category_rows = []
    for meta in catalog.categories:
        key = meta["key"]
        items = [p for p in products if p["category"] == key]
        if not items:
            continue
        reviews_n = sum(trust[p["id"]]["stats"]["review_count"] for p in items)
        aspect_totals = defaultdict(lambda: {"mentions": 0, "positive": 0, "label": ""})
        for p in items:
            for aspect in trust[p["id"]].get("aspects") or []:
                bucket = aspect_totals[aspect["aspect"]]
                bucket["mentions"] += aspect["mentions"]
                bucket["positive"] += aspect["positive"]
                bucket["label"] = aspect["label"]
        ranked_aspects = sorted(
            [
                {
                    "aspect": k,
                    "label": v["label"],
                    "mentions": v["mentions"],
                    "positive_pct": round(100.0 * v["positive"] / v["mentions"], 1) if v["mentions"] else 0,
                }
                for k, v in aspect_totals.items()
                if v["mentions"] >= 10
            ],
            key=lambda a: -a["positive_pct"],
        )
        best = max(items, key=lambda p: trust[p["id"]]["score"])
        category_rows.append({
            "key": key,
            "label": catalog.category_label(key),
            "count": len(items),
            "reviews": reviews_n,
            "avg_price": round(sum(p["price"] for p in items) / len(items), 2),
            "min_price": min(p["price"] for p in items),
            "max_price": max(p["price"] for p in items),
            "avg_trust": round(sum(trust[p["id"]]["score"] for p in items) / len(items), 1),
            "avg_rating": round(sum(trust[p["id"]]["stats"]["avg_rating"] for p in items) / len(items), 2),
            "top_product": catalog.card(best),
            "most_praised": ranked_aspects[:3],
            "most_criticised": list(reversed(ranked_aspects[-3:])) if ranked_aspects else [],
        })
    category_rows.sort(key=lambda r: -r["avg_trust"])

    # ----------------------------------------------------------------- brands
    brand_map = defaultdict(list)
    for p in products:
        brand_map[p["brand"]].append(p)
    brand_rows = []
    for brand, items in brand_map.items():
        reviews_n = sum(trust[p["id"]]["stats"]["review_count"] for p in items)
        brand_rows.append({
            "brand": brand,
            "count": len(items),
            "reviews": reviews_n,
            "avg_trust": round(sum(trust[p["id"]]["score"] for p in items) / len(items), 1),
            "avg_price": round(sum(p["price"] for p in items) / len(items), 2),
            "avg_rating": round(sum(trust[p["id"]]["stats"]["avg_rating"] for p in items) / len(items), 2),
        })
    brand_rows.sort(key=lambda b: -b["avg_trust"])

    # ------------------------------------------------------------ trust bands
    bands = [
        {"grade": "A", "label": "A · Excellent (85+)", "count": 0},
        {"grade": "B", "label": "B · Good (75-84)", "count": 0},
        {"grade": "C", "label": "C · Fair (65-74)", "count": 0},
        {"grade": "D", "label": "D · Weak (50-64)", "count": 0},
        {"grade": "E", "label": "E · Poor (<50)", "count": 0},
    ]
    band_index = {b["grade"]: b for b in bands}
    for p in products:
        grade = trust[p["id"]]["grade"]
        if grade in band_index:
            band_index[grade]["count"] += 1

    # ---------------------------------------------------- sentiment / ratings
    sentiment = {"positive": 0, "neutral": 0, "negative": 0}
    rating_dist = {str(i): 0 for i in range(1, 6)}
    for p in products:
        stats = trust[p["id"]]["stats"]
        for key in sentiment:
            sentiment[key] += stats["sentiment"][key]
        for star, count in stats["distribution"].items():
            if star in rating_dist:
                rating_dist[star] += count
    sentiment["total"] = sum(sentiment.values())
    sentiment["positive_pct"] = _pct(sentiment["positive"], sentiment["total"])
    sentiment["neutral_pct"] = _pct(sentiment["neutral"], sentiment["total"])
    sentiment["negative_pct"] = _pct(sentiment["negative"], sentiment["total"])

    # ------------------------------------------------------- per-product lists
    price_vs_trust = [
        {
            "id": p["id"],
            "name": p["name"],
            "price": p["price"],
            "trust": trust[p["id"]]["score"],
            "grade": trust[p["id"]]["grade"],
            "category": p["category"],
            "category_label": catalog.category_label(p["category"]),
            "icon": p.get("icon", "🛍️"),
        }
        for p in products
    ]

    sorted_by_trust = sorted(products, key=lambda p: -trust[p["id"]]["score"])
    top_trust = [catalog.card(p, [f"Trust {trust[p['id']]['score']}/100 — top of the catalog"]) for p in sorted_by_trust[:5]]

    value_rows = []
    for p in products:
        t = trust[p["id"]]
        value_index = round(t["score"] / (p["price"] or 1) * 100, 2)
        adjusted = t["score"] * (0.85 + 0.15 * (1 - min(p["price"] / max(meta_price(products), 1), 1)))
        value_rows.append((adjusted, value_index, p))
    value_rows.sort(key=lambda row: -row[0])
    best_value = []
    for _adjusted, value_index, p in value_rows[:5]:
        card = catalog.card(p, [
            f"Value index {value_index} trust points per $100 · Trust {trust[p['id']]['score']}/100 ({trust[p['id']]['grade']})"
        ])
        card["value_index"] = value_index
        best_value.append(card)

    risk_watch = []
    for p in products:
        t = trust[p["id"]]
        flag_details = t["risk"]["flags"]
        if flag_details or t["risk"]["level"] in ("medium", "high"):
            risk_watch.append({
                "id": p["id"],
                "name": p["name"],
                "icon": p.get("icon", "🛍️"),
                "category": p["category"],
                "category_label": catalog.category_label(p["category"]),
                "price": p["price"],
                "trust": t["score"],
                "grade": t["grade"],
                "risk_level": t["risk"]["level"],
                "flags": [f["label"] for f in flag_details],
                "flag_details": flag_details,
            })
    risk_watch.sort(key=lambda r: (-len(r["flags"]), r["trust"]))

    # --------------------------------------------- average trust components
    comp_map = defaultdict(lambda: {"score": [], "weight": 0.0, "label": ""})
    for p in products:
        for comp in trust[p["id"]].get("components") or []:
            bucket = comp_map[comp["key"]]
            bucket["score"].append(comp["score"])
            bucket["weight"] = comp["weight"]
            bucket["label"] = comp["label"]
    components_avg = [
        {
            "key": k,
            "label": v["label"],
            "avg_score": round(sum(v["score"]) / len(v["score"]), 1),
            "weight": v["weight"],
        }
        for k, v in comp_map.items()
    ]
    components_avg.sort(key=lambda c: -c["avg_score"])

    high_risk = [r for r in risk_watch if r["risk_level"] == "high"]
    top_category = category_rows[0] if category_rows else None
    bottom_category = category_rows[-1] if category_rows else None
    top_brand = brand_rows[0] if brand_rows else None

    highlights = []
    if top_category:
        highlights.append(
            f"{top_category['label']} are the most trusted category at {top_category['avg_trust']}/100 "
            f"({top_category['count']} products, {top_category['reviews']:,} reviews)."
        )
    if bottom_category and top_category and bottom_category["key"] != top_category["key"]:
        highlights.append(
            f"{bottom_category['label']} average a lower {bottom_category['avg_trust']}/100 — review sentiment is noticeably mixed."
        )
    highlights.append(
        f"{round(100 * verified_count / total_reviews) if total_reviews else 0}% of all {total_reviews:,} reviews are verified purchases "
        f"and {sentiment['positive_pct']}% read as positive overall."
    )
    if top_brand:
        highlights.append(
            f"{top_brand['brand']} leads brands on trust at {top_brand['avg_trust']}/100 across {top_brand['count']} products."
        )
    if risk_watch:
        highlights.append(
            f"{len(risk_watch)} product{'s' if len(risk_watch) != 1 else ''} carried at least one fake-review risk flag; "
            f"{len(high_risk)} rated high risk."
        )

    return {
        "summary": {
            "products": len(products),
            "categories": len(category_rows),
            "brands": len(brand_rows),
            "reviews": total_reviews,
            "verified_reviews": verified_count,
            "verified_pct": _pct(verified_count, total_reviews),
            "avg_price": avg_price,
            "avg_trust": avg_trust,
            "avg_rating": avg_rating,
            "min_price": min((p["price"] for p in products), default=0),
            "max_price": max((p["price"] for p in products), default=0),
            "date_from": catalog.review_dates[0] if catalog.review_dates else "",
            "date_to": catalog.review_dates[-1] if catalog.review_dates else "",
            "risk_flagged": len(risk_watch),
            "high_risk": len(high_risk),
        },
        "categories": category_rows,
        "brands": brand_rows,
        "trust_bands": bands,
        "sentiment": sentiment,
        "rating_distribution": rating_dist,
        "price_vs_trust": price_vs_trust,
        "top_trust": top_trust,
        "best_value": best_value,
        "risk_watch": risk_watch[:8],
        "trust_components": components_avg,
        "highlights": highlights,
    }


def meta_price(products):
    return max((p["price"] for p in products), default=1)
