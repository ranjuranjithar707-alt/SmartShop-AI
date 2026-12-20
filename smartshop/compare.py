"""Side-by-side product comparison with a computed verdict."""

from .nlp import tokenize


def _trust_level(score):
    if score >= 80:
        return "excellent"
    if score >= 70:
        return "solid"
    if score >= 60:
        return "mixed"
    return "weak"


def compare_products(catalog, ids, max_items=4):
    """Build comparison rows + verdict for the given product ids."""
    seen = []
    for pid in ids:
        if pid in catalog.by_id and pid not in seen:
            seen.append(pid)
    seen = seen[:max_items]
    if len(seen) < 2:
        return None

    details = [catalog.detail(pid) for pid in seen]
    trusts = [d["trust"] for d in details]

    rows = []

    prices = [d["price"] for d in details]
    cheapest = min(seen, key=lambda pid: catalog.by_id[pid]["price"])
    rows.append({
        "key": "price",
        "label": "Price",
        "higher_is_better": False,
        "winner_id": cheapest,
        "values": [
            {"id": d["id"], "value": d["price"], "display": f"${d['price']:,.0f}", "best": d["id"] == cheapest}
            for d in details
        ],
    })

    scores = [t["score"] for t in trusts]
    best_trust = max(seen, key=lambda pid: catalog.trust[pid]["score"])
    rows.append({
        "key": "trust",
        "label": "Trust score",
        "higher_is_better": True,
        "winner_id": best_trust,
        "values": [
            {
                "id": d["id"],
                "value": d["trust"]["score"],
                "display": f"{d['trust']['score']:g}/100 ({d['trust']['grade']})",
                "best": d["id"] == best_trust,
            }
            for d in details
        ],
    })

    ratings = [t["stats"]["avg_rating"] for t in trusts]
    best_rating = max(seen, key=lambda pid: catalog.trust[pid]["stats"]["avg_rating"])
    rows.append({
        "key": "rating",
        "label": "Average rating",
        "higher_is_better": True,
        "winner_id": best_rating,
        "values": [
            {
                "id": d["id"],
                "value": d["trust"]["stats"]["avg_rating"],
                "display": f"{d['trust']['stats']['avg_rating']:.2f}/5",
                "best": d["id"] == best_rating,
            }
            for d in details
        ],
    })

    most_reviewed = max(seen, key=lambda pid: catalog.trust[pid]["stats"]["review_count"])
    rows.append({
        "key": "reviews",
        "label": "Reviews analysed",
        "higher_is_better": True,
        "winner_id": most_reviewed,
        "values": [
            {
                "id": d["id"],
                "value": d["trust"]["stats"]["review_count"],
                "display": f"{d['trust']['stats']['review_count']} reviews",
                "best": d["id"] == most_reviewed,
            }
            for d in details
        ],
    })

    most_verified = max(seen, key=lambda pid: catalog.trust[pid]["stats"]["verified_ratio"])
    rows.append({
        "key": "verified",
        "label": "Verified purchases",
        "higher_is_better": True,
        "winner_id": most_verified,
        "values": [
            {
                "id": d["id"],
                "value": round(d["trust"]["stats"]["verified_ratio"] * 100),
                "display": f"{round(d['trust']['stats']['verified_ratio'] * 100)}%",
                "best": d["id"] == most_verified,
            }
            for d in details
        ],
    })

    # spec rows: union of keys in order of first appearance
    spec_keys = []
    for d in details:
        for key in d.get("specs", {}):
            if key not in spec_keys:
                spec_keys.append(key)
    for key in spec_keys:
        values = []
        for d in details:
            raw = d.get("specs", {}).get(key)
            if raw is None:
                display = "—"
            elif isinstance(raw, (list, tuple)):
                display = ", ".join(str(v) for v in raw)
            elif isinstance(raw, bool):
                display = "Yes" if raw else "No"
            else:
                display = str(raw)
            values.append({"id": d["id"], "value": raw, "display": display, "best": False})
        rows.append({"key": f"spec:{key}", "label": key, "higher_is_better": None, "winner_id": None, "values": values})

    # per-product review sentiment rows
    rows.append({
        "key": "sentiment",
        "label": "Positive reviews",
        "higher_is_better": True,
        "winner_id": max(seen, key=lambda pid: catalog.trust[pid]["stats"]["sentiment"]["positive_pct"]),
        "values": [
            {
                "id": d["id"],
                "value": d["trust"]["stats"]["sentiment"]["positive_pct"],
                "display": f"{d['trust']['stats']['sentiment']['positive_pct']}% positive",
                "best": False,
            }
            for d in details
        ],
    })

    # composite scoring for the verdict
    min_price = min(prices) or 1
    max_reviews = max(t["stats"]["review_count"] for t in trusts) or 1
    month_names = None  # not needed here
    composites = []
    for d, t in zip(details, trusts):
        stats = t["stats"]
        trust_n = t["score"] / 100.0
        price_n = min_price / d["price"] if d["price"] else 0.0
        rating_n = stats["avg_rating"] / 5.0
        verified_n = stats["verified_ratio"]
        volume_n = min(1.0, stats["review_count"] / max_reviews)
        composite = 0.40 * trust_n + 0.22 * price_n + 0.16 * rating_n + 0.10 * verified_n + 0.12 * volume_n
        composites.append({
            "id": d["id"],
            "name": d["name"],
            "composite": round(composite, 3),
            "trust": t["score"],
            "price": d["price"],
        })
    composites.sort(key=lambda c: -c["composite"])
    winner = composites[0]
    winner_detail = next(d for d in details if d["id"] == winner["id"])
    winner_trust = winner_detail["trust"]

    cheapest_detail = catalog.detail(cheapest)
    best_trust_detail = catalog.detail(best_trust)

    parts = [
        f"{winner['name']} comes out ahead overall (composite {winner['composite']:.2f}/1.00) "
        f"with a trust score of {winner_trust['score']}/100 ({winner_trust['grade']}) "
        f"from {winner_trust['stats']['review_count']} reviews at ${winner['price']:,.0f}."
    ]
    if best_trust != winner["id"]:
        parts.append(
            f"{best_trust_detail['name']} has the stronger trust score ({best_trust_detail['trust']['score']}/100)."
        )
    if cheapest != best_trust:
        parts.append(
            f"{cheapest_detail['name']} is the cheapest at ${cheapest_detail['price']:,.0f} — "
            f"{best_trust_detail['price'] - cheapest_detail['price']:+,.0f} versus the top-trust pick."
            if False else
            f"{cheapest_detail['name']} is the cheapest at ${cheapest_detail['price']:,.0f}."
        )
    if winner_trust.get("cons"):
        parts.append(f"Main caveat on the winner: reviewers flag {winner_trust['cons'][0]['label']}.")

    tradeoffs = []
    for other in composites[1:]:
        other_detail = next(d for d in details if d["id"] == other["id"])
        notes = []
        diff_price = other["price"] - winner["price"]
        if diff_price < 0:
            notes.append(f"saves ${abs(diff_price):,.0f}")
        elif diff_price > 0:
            notes.append(f"costs ${diff_price:,.0f} more")
        diff_trust = other["trust"] - winner["trust"]
        if abs(diff_trust) >= 0.5:
            notes.append(f"trust {diff_trust:+.1f} points")
        o_stats = other_detail["trust"]["stats"]
        w_stats = winner_trust["stats"]
        if o_stats["avg_rating"] - w_stats["avg_rating"] >= 0.05:
            notes.append(f"rated {o_stats['avg_rating']:.2f} vs {w_stats['avg_rating']:.2f}")
        if o_stats["verified_ratio"] - w_stats["verified_ratio"] >= 0.03:
            notes.append(f"{round(o_stats['verified_ratio'] * 100)}% vs {round(w_stats['verified_ratio'] * 100)}% verified")
        tradeoffs.append({
            "id": other["id"],
            "name": other["name"],
            "summary": f"{other['name']}: " + (", ".join(notes) if notes else "closely matched on price, rating and trust"),
        })

    return {
        "products": details,
        "rows": rows,
        "verdict": {
            "winner_id": winner["id"],
            "winner_name": winner["name"],
            "composite_scores": composites,
            "summary": " ".join(parts),
            "tradeoffs": tradeoffs,
            "best_price_id": cheapest,
            "best_trust_id": best_trust,
            "best_rating_id": best_rating,
        },
        "trust_levels": {pid: _trust_level(catalog.trust[pid]["score"]) for pid in seen},
    }
