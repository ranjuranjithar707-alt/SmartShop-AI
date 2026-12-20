"""Review-based trust scoring engine.

Every number produced here is derived from the stored review records of a
product: nothing is hard-coded per product. The score combines six evidence
components and is then discounted by explainable fake-review risk signals.
"""

import math
import re
from collections import Counter
from datetime import date

from .aspects import aspects_for, label_for
from .lexicon import score_text, split_sentences

WEIGHTS = {
    "rating": 0.30,
    "sentiment": 0.18,
    "consistency": 0.14,
    "volume": 0.14,
    "verified": 0.12,
    "recency": 0.12,
}

COMPONENT_LABELS = {
    "rating": "Weighted rating",
    "sentiment": "Review sentiment",
    "consistency": "Rating consistency",
    "volume": "Review volume",
    "verified": "Verified purchases",
    "recency": "Freshness",
}

DEFAULT_PRIOR_MEAN = 4.0   # Bayesian prior rating (0-5)
PRIOR_COUNT = 25           # how much weight the prior carries
HALF_LIFE_DAYS = 365.0     # recency half life
VOLUME_SATURATION = 90.0   # review count considered "plenty of evidence"
MAX_RISK_PENALTY = 0.18


def _parse_date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _normalise_text(text):
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).strip()


def _grade(score):
    if score >= 85:
        return "A", "High trust"
    if score >= 75:
        return "B", "Good trust"
    if score >= 65:
        return "C", "Mixed trust"
    if score >= 55:
        return "D", "Low trust"
    return "E", "Very low trust"


def _review_sentiment(review):
    combined = f"{review.get('title', '')}. {review.get('text', '')}"
    return score_text(combined)


def compute_trust(product, reviews, prior_mean=None):
    """Full trust analysis for a product: score, grade, components, risk flags.

    ``prior_mean`` is the catalog-wide average rating used as the Bayesian prior;
    when omitted a neutral prior of 4.0/5 is used.
    """
    prior = DEFAULT_PRIOR_MEAN if prior_mean is None else float(prior_mean)
    n = len(reviews)
    category = product.get("category", "")
    aspect_defs = aspects_for(category)
    aspect_stats = {
        key: {
            "mentions": 0, "positive": 0, "negative": 0, "neutral": 0,
            "polarity_sum": 0.0, "best_quote": None, "best_polarity": -9.0,
            "worst_quote": None, "worst_polarity": 9.0,
        }
        for key in aspect_defs
    }

    distribution = {str(i): 0 for i in range(1, 6)}
    ratings = []
    verified = 0
    polarity_sum = 0.0
    positive_reviews = neutral_reviews = negative_reviews = 0
    enriched = []
    duplicate_counter = Counter()

    ref_dates = [d for d in (_parse_date(r.get("date")) for r in reviews) if d]
    reference = max(ref_dates) if ref_dates else date.today()
    recency_weights = []

    for review in reviews:
        rating = review.get("rating")
        rating = int(rating) if isinstance(rating, (int, float)) or str(rating).isdigit() else 0
        if 1 <= rating <= 5:
            distribution[str(rating)] += 1
            ratings.append(rating)
        if review.get("verified"):
            verified += 1

        senti = _review_sentiment(review)
        polarity_sum += senti["polarity"]
        if senti["label"] == "positive":
            positive_reviews += 1
        elif senti["label"] == "negative":
            negative_reviews += 1
        else:
            neutral_reviews += 1

        review_date = _parse_date(review.get("date"))
        if review_date:
            age_days = max(0, (reference - review_date).days)
            recency_weights.append(0.5 ** (age_days / HALF_LIFE_DAYS))
        else:
            recency_weights.append(0.0)

        duplicate_counter[_normalise_text(review.get("text", ""))] += 1

        review_aspects = []
        for sentence in split_sentences(review.get("text", "")):
            low = sentence.lower()
            sent_score = score_text(sentence)
            for aspect_key, meta in aspect_defs.items():
                if any(keyword in low for keyword in meta["keywords"]):
                    stats = aspect_stats[aspect_key]
                    stats["mentions"] += 1
                    pol = sent_score["polarity"]
                    stats["polarity_sum"] += pol
                    if sent_score["raw"] >= 0.5 or pol > 0.15:
                        stats["positive"] += 1
                    elif sent_score["raw"] <= -0.4 or pol < -0.15:
                        stats["negative"] += 1
                    else:
                        stats["neutral"] += 1
                    if pol > stats["best_polarity"] and sent_score["raw"] > 0.2:
                        stats["best_polarity"] = pol
                        stats["best_quote"] = sentence.strip()
                    if pol < stats["worst_polarity"] and sent_score["raw"] < -0.2:
                        stats["worst_polarity"] = pol
                        stats["worst_quote"] = sentence.strip()
                    if aspect_key not in review_aspects:
                        review_aspects.append(aspect_key)

        enriched.append({
            "id": review.get("id"),
            "rating": rating,
            "title": review.get("title", ""),
            "text": review.get("text", ""),
            "date": review.get("date"),
            "verified": bool(review.get("verified")),
            "helpful": int(review.get("helpful", 0) or 0),
            "author": review.get("author", "Customer"),
            "sentiment": senti["label"],
            "polarity": senti["polarity"],
            "aspects": review_aspects,
        })

    avg_rating = sum(ratings) / len(ratings) if ratings else 0.0
    variance = 0.0
    if len(ratings) > 1:
        variance = sum((r - avg_rating) ** 2 for r in ratings) / (len(ratings) - 1)
    std_dev = math.sqrt(variance)
    verified_ratio = verified / n if n else 0.0
    mean_polarity = polarity_sum / n if n else 0.0
    recency_factor = sum(recency_weights) / n if n else 0.0
    duplicate_count = sum(c - 1 for c in duplicate_counter.values() if c > 1)
    duplicate_ratio = duplicate_count / n if n else 0.0
    low_share = (distribution["1"] + distribution["2"]) / n if n else 0.0
    high_share = (distribution["5"] + distribution["4"]) / n if n else 0.0
    bimodal = max(0.0, min(low_share, high_share) * 2 - 0.35) if n >= 10 else 0.0

    # ------------------------------------------------------------ risk signals
    flags = []
    if duplicate_ratio >= 0.05 and duplicate_count >= 2:
        flags.append({
            "code": "duplicate_text",
            "label": "Repeated review text",
            "detail": f"{duplicate_count} of {n} reviews reuse identical wording ({duplicate_ratio * 100:.0f}%).",
            "severity": "high" if duplicate_ratio >= 0.12 else "medium",
            "penalty": min(0.10, duplicate_ratio * 0.42),
        })
    if bimodal >= 0.08:
        flags.append({
            "code": "polarized",
            "label": "Polarised ratings",
            "detail": f"{low_share * 100:.0f}% of reviews are 1-2 stars while {high_share * 100:.0f}% "
                      f"are 4-5 stars — opinions are split.",
            "severity": "medium",
            "penalty": min(0.06, bimodal * 0.16),
        })
    if n >= 5 and verified_ratio < 0.5:
        flags.append({
            "code": "low_verified",
            "label": "Few verified purchases",
            "detail": f"Only {verified_ratio * 100:.0f}% of reviews come from verified buyers.",
            "severity": "medium" if verified_ratio >= 0.3 else "high",
            "penalty": min(0.06, (0.5 - verified_ratio) * 0.12),
        })
    if n < 15:
        flags.append({
            "code": "thin_evidence",
            "label": "Limited review base",
            "detail": f"Only {n} reviews — confidence is limited by the small sample.",
            "severity": "low",
            "penalty": 0.02 + 0.002 * max(0, 15 - n),
        })
    flags.sort(key=lambda f: f["penalty"], reverse=True)
    penalty = min(MAX_RISK_PENALTY, sum(f["penalty"] for f in flags))

    # ------------------------------------------------------------- components
    weighted_rating = ((n / (n + PRIOR_COUNT)) * avg_rating + (PRIOR_COUNT / (n + PRIOR_COUNT)) * prior) if n else prior
    raw_scores = {
        "rating": max(0.0, min(100.0, weighted_rating / 5.0 * 100.0)),
        "sentiment": max(0.0, min(100.0, (mean_polarity + 1.0) * 50.0)),
        "consistency": max(0.0, min(100.0, (1.0 - std_dev / 1.6) * 100.0)),
        "volume": min(100.0, (math.log1p(n) / math.log1p(VOLUME_SATURATION)) * 100.0) if n else 0.0,
        "verified": min(100.0, verified_ratio * 100.0),
        "recency": min(100.0, recency_factor * 100.0),
    }
    details = {
        "rating": f"Bayesian weighted rating {weighted_rating:.2f}/5 from {n} reviews (raw average {avg_rating:.2f}/5).",
        "sentiment": f"Average review sentiment is {mean_polarity:+.2f} on a -1 to +1 scale — "
                     f"{positive_reviews} positive, {neutral_reviews} neutral, {negative_reviews} negative.",
        "consistency": f"Rating spread (std dev {std_dev:.2f}): "
                       f"{distribution['1']}/{distribution['2']}/{distribution['3']}/{distribution['4']}/{distribution['5']} "
                       f"stars 1→5.",
        "volume": f"{n} reviews analysed — {min(100, round(raw_scores['volume']))}% of the evidence target "
                  f"({int(VOLUME_SATURATION)} reviews).",
        "verified": f"{verified} of {n} reviews are verified purchases ({verified_ratio * 100:.0f}%).",
        "recency": f"Time-weighted freshness factor {recency_factor * 100:.0f}% (one-year half-life).",
    }

    base_score = sum(raw_scores[key] * WEIGHTS[key] for key in WEIGHTS)
    score = round(max(0.0, min(100.0, base_score * (1.0 - penalty))), 1)
    grade, label = _grade(score)

    components = [
        {
            "key": key,
            "label": COMPONENT_LABELS[key],
            "score": round(raw_scores[key], 1),
            "weight": WEIGHTS[key],
            "points": round(raw_scores[key] * WEIGHTS[key] * (1.0 - penalty), 1),
            "detail": details[key],
        }
        for key in ("rating", "sentiment", "consistency", "volume", "verified", "recency")
    ]
    components.sort(key=lambda c: c["weight"], reverse=True)

    # --------------------------------------------------------------- aspects
    aspects = []
    for aspect_key, stats in aspect_stats.items():
        mentions = stats["mentions"]
        if mentions == 0:
            continue
        polarity = max(-1.0, min(1.0, stats["polarity_sum"] / mentions))
        if polarity >= 0.25:
            verdict = "praised"
        elif polarity <= -0.2:
            verdict = "criticised"
        else:
            verdict = "mixed"
        aspects.append({
            "aspect": aspect_key,
            "label": label_for(category, aspect_key),
            "mentions": mentions,
            "positive": stats["positive"],
            "negative": stats["negative"],
            "neutral": stats["neutral"],
            "polarity": round(polarity, 3),
            "score": round((polarity + 1.0) * 50.0, 1),
            "positive_pct": round(100.0 * stats["positive"] / mentions),
            "verdict": verdict,
            "quote": stats["best_quote"] if polarity >= 0 else stats["worst_quote"],
        })
    aspects.sort(key=lambda a: (a["polarity"], a["mentions"]), reverse=True)

    pros = [
        {"label": a["label"], "score": a["polarity"], "mentions": a["mentions"], "quote": a["quote"]}
        for a in aspects if a["polarity"] >= 0.25 and a["mentions"] >= 1
    ][:3]
    cons = [
        {"label": a["label"], "score": a["polarity"], "mentions": a["mentions"], "quote": a["quote"]}
        for a in sorted(aspects, key=lambda a: a["polarity"])
        if a["polarity"] <= -0.15 and a["mentions"] >= 1
    ][:3]

    top_reviews = sorted(enriched, key=lambda r: (r["helpful"], r["date"] or ""), reverse=True)[:4]

    risk_level = "low"
    if penalty >= 0.10 or any(f["severity"] == "high" for f in flags):
        risk_level = "high"
    elif penalty >= 0.035 or any(f["severity"] == "medium" for f in flags):
        risk_level = "medium"

    return {
        "score": score,
        "grade": grade,
        "label": label,
        "star_rating": round(score / 20.0, 1),
        "base_score": round(base_score, 1),
        "risk": {
            "level": risk_level,
            "penalty_pct": round(penalty * 100, 1),
            "flags": flags,
        },
        "components": components,
        "stats": {
            "review_count": n,
            "avg_rating": round(avg_rating, 2),
            "weighted_rating": round(weighted_rating, 2),
            "std_dev": round(std_dev, 2),
            "distribution": distribution,
            "verified_ratio": round(verified_ratio, 3),
            "duplicate_ratio": round(duplicate_ratio, 3),
            "recency_factor": round(recency_factor, 3),
            "mean_polarity": round(mean_polarity, 3),
            "sentiment": {
                "positive": positive_reviews,
                "neutral": neutral_reviews,
                "negative": negative_reviews,
                "positive_pct": round(100.0 * positive_reviews / n, 1) if n else 0.0,
                "neutral_pct": round(100.0 * neutral_reviews / n, 1) if n else 0.0,
                "negative_pct": round(100.0 * negative_reviews / n, 1) if n else 0.0,
            },
        },
        "aspects": aspects,
        "pros": pros,
        "cons": cons,
        "top_reviews": top_reviews,
    }


def compute_all(products, reviews_by_product):
    """Compute trust analyses for every product using the catalog-wide prior mean."""
    all_ratings = []
    for product in products:
        for review in reviews_by_product.get(product["id"], []):
            rating = review.get("rating")
            if isinstance(rating, (int, float)) and 1 <= rating <= 5:
                all_ratings.append(float(rating))
    prior_mean = (sum(all_ratings) / len(all_ratings)) if all_ratings else DEFAULT_PRIOR_MEAN
    return {
        p["id"]: compute_trust(p, reviews_by_product.get(p["id"], []), prior_mean=prior_mean)
        for p in products
    }, prior_mean
