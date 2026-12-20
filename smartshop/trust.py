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

PRIOR_MEAN = 4.0          # Bayesian prior rating (0-5)
PRIOR_COUNT = 25          # how much weight the prior carries
HALF_LIFE_DAYS = 365.0    # recency half life
VOLUME_SATURATION = 90.0  # review count considered "plenty of evidence"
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


def analyze_reviews(product, reviews):
    """Aggregate review statistics, aspect sentiment, pros/cons and risk flags."""
    n = len(reviews)
    category = product.get("category", "")
    aspect_defs = aspects_for(category)
    aspect_stats = {
        key: {
            "mentions": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "polarity_sum": 0.0,
            "best_quote": None,
            "best_polarity": -9.0,
            "worst_quote": None,
            "worst_polarity": 9.0,
        }
        for key in aspect_defs
    }

    distribution = {str(i): 0 for i in range(1, 6)}
    ratings = []
    verified = 0
    polarity_sum = 0.0
    positive_reviews = 0
    neutral_reviews = 0
    negative_reviews = 0
    enriched = []

    ref_dates = [d for d in (_parse_date(r.get("date")) for r in reviews) if d]
    reference = max(ref_dates) if ref_dates else date.today()

    recency_weights = []
    dup_counter = Counter()

    for review in reviews:
        rating = int(review.get("rating", 0) or 0)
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

        dup_counter[_normalise_text(review.get("text", ""))] += 1

        # Aspect analysis, sentence by sentence
        review_aspects = []
        for sentence in split_sentences(review.get("text", "")):
            low = sentence.lower()
            sent_score = score_text(sentence)
            for aspect_key, meta in aspect_defs.items():
                if any(kw in low for kw in meta["keywords"]):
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

    review_count = n
    avg_rating = sum(ratings) / len(ratings) if ratings else 0.0
    variance = 0.0
    if len(ratings) > 1:
        variance = sum((r - avg_rating) ** 2 for r in ratings) / (len(ratings) - 1)
    std_dev = math.sqrt(variance)
    verified_ratio = verified / review_count if review_count else 0.0
    mean_polarity = polarity_sum / review_count if review_count else 0.0
    recency_factor = sum(recency_weights) / review_count if review_count else 0.0

    duplicate_count = sum(c - 1 for c in dup_counter.values() if c > 1)
    duplicate_ratio = duplicate_count / review_count if review_count else 0.0

    low_share = (distribution["1"] + distribution["2"]) / review_count if review_count else 0.0
    high_share = (distribution["5"] + distribution["4"]) / review_count if review_count else 0.0
    bimodal = max(0.0, min(low_share, high_share) * 2 - 0.35) if review_count >= 10 else 0.0

    # ------------------------------------------------------------ risk signals
    flags = []
    if duplicate_ratio >= 0.05 and duplicate_count >= 2:
        flags.append({
            "code": "duplicate_text",
            "label": "Repeated review text",
            "detail": f"{duplicate_count} of {review_count} reviews reuse identical wording "
                      f"({duplicate_ratio * 100:.0f}%).",
            "severity": "high" if duplicate_ratio >= 0.12 else "medium",
            "penalty": min(0.10, duplicate_ratio * 0.42),
        })
    if bimodal >= 0.08:
        flags.append({
            "code": "polarized",
            "label": "Polarised ratings",
            "detail": f"{low_share * 100:.0f}% of reviews are 1-2 stars while "
                      f"{high_share * 100:.0f}% are 4-5 stars — opinions are split.",
            "severity": "medium",
            "penalty": min(0.06, bimodal * 0.16),
        })
    if review_count >= 5 and verified_ratio < 0.5:
        flags.append({
            "code": "low_verified",
            "label": "Few verified purchases",
            "detail": f"Only {verified_ratio * 100:.0f}% of reviews come from verified buyers.",
            "severity": "medium" if verified_ratio >= 0.3 else "high",
            "penalty": min(0.06, (0.5 - verified_ratio) * 0.12),
        })
    if review_count < 15:
        flags.append({
            "code": "thin_evidence",
            "label": "Limited review base",
            "detail": f"Only {review_count} reviews — confidence is limited by the small sample.",
            "severity": "low",
            "penalty": 0.02 + 0.002 * max(0, 15 - review_count),
        })

    penalty = min(MAX_RISK_PENALTY, sum(f["penalty"] for f in flags))

    # ------------------------------------------------------------- components
    v = review_count
    m = PRIOR_COUNT
    weighted_rating = ((v / (v + m)) * avg_rating + (m / (v + m)) * PRIOR_MEAN) if v else PRIOR_MEAN
    rating_score = max(0.0, min(100.0, (weighted_rating / 5.0) * 100.0))
    sentiment_score = max(0.0, min(100.0, (mean_polarity + 1.0) * 50.0))
    consistency_score = max(0.0, min(100.0, (1.0 - std_dev / 1.6) * 100.0))
    volume_score = min(100.0, (math.log1p(v) / math.log1p(VOLUME_SATURATION)) * 100.0) if v else 0.0
    verified_score = min(100.0, verified_ratio * 100.0)
    recency_score = min(100.0, recency_factor * 100.0)

    raw_scores = {
        "rating": rating_score,
        "sentiment": sentiment_score,
        "consistency": consistency_score,
        "volume": volume_score,
        "verified": verified_score,
        "recency": recency_score,
    }

    base_score = sum(raw_scores[key] * WEIGHTS[key] for key in WEIGHTS)
    score = max(0.0, min(100.0, base_score * (1.0 - penalty)))

    details = {
        "rating": f"Bayesian weighted rating {weighted_rating:.2f}/5 from {v} reviews "
                  f"(raw average {avg_rating:.2f}/5).",
        "sentiment": f"Average review sentiment is {mean_polarity:+.2f} on a -1 to +1 scale — "
                     f"{positive_reviews} positive, {neutral_reviews} neutral, {negative_reviews} negative.",
        "consistency": f"Rating spread (std dev {std_dev:.2f}) gives "
                       f"{distribution['1']}/{distribution['2']}/{distribution['3']}/{distribution['4']}/{distribution['5']} "
                       f"ratings from 1 to 5 stars.",
        "volume": f"{v} reviews analysed — {min(100, round(volume_score))}% of the evidence target "
                  f"({int(VOLUME_SATURATION)} reviews).",
        "verified": f"{verified} of {v} reviews are verified purchases ({verified_ratio * 100:.0f}%).",
        "recency": f"Time-weighted activity factor {recency_factor * 100:.0f}% (one year half-life).",
    }

    components = []
    for key in ("rating", "sentiment", "consistency", "volume", "verified", "recency"):
        components.append({
            "key": key,
            "label": COMPONENT_LABELS[key],
            "score": round(raw_scores[key], 1),
            "weight": WEIGHTS[key],
            "points": round(raw_scores[key] * WEIGHTS[key] * (1.0 - penalty), 1),
            "detail": details[key],
        })
    components.sort(key=lambda c: c["weight"], reverse=True)

    # --------------------------------------------------------------- aspects
    aspects = []
    for aspect_key, stats in aspect_stats.items():
        mentions = stats["mentions"]
        if mentions == 0:
            continue
        polarity = max(-1.0, min(1.0, stats["polarity_sum"] / mentions))
        score_pct = round((polarity + 1.0) * 50.0, 1)
        positive_pct = round(100.0 * stats["positive"] / mentions, 0)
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
            "score": score_pct,
            "positive_pct": positive_pct,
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

    top_reviews = sorted(
        enriched,
        key=lambda r: (r["helpful"], r["date"] or ""),
        reverse=True,
    )[:4]

    return {
        "review_count": review_count,
        "avg_rating": round(avg_rating, 2),
        "weighted_rating": round(weighted_rating, 2),
        "std_dev": round(std_dev, 2),
        "distribution": distribution,
        "verified_ratio": round(verified_ratio, 3),
        "mean_polarity": round(mean_polarity, 3),
        "recency_factor": round(recency_factor, 3),
        "duplicate_ratio": round(duplicate_ratio, 3),
        "sentiment": {
            "positive": positive_reviews,
            "neutral": neutral_reviews,
            "negative": negative_reviews,
            "positive_pct": round(100.0 * positive_reviews / review_count, 1) if review_count else 0.0,
            "neutral_pct": round(100.0 * neutral_reviews / review_count, 1) if review_count else 0.0,
            "negative_pct": round(100.0 * negative_reviews / review_count, 1) if review_count else 0.0,
        },
        "aspects": aspects,
        "pros": pros,
        "cons": cons,
        "top_reviews": top_reviews,
        "flags": flags,
    }


def compute_trust(product, reviews, prior_mean=None):
    """Full trust analysis for a product: score, grade, components, risk flags."""
    analysis = analyze_reviews(product, reviews)
    global PRIOR_MEAN
    saved_prior = PRIOR_MEAN
    if prior_mean is not None:
        PRIOR_MEAN = float(prior_mean)
    try:
        analysis2 = None
        # recompute weighted rating only if the prior differs, keeping one code path
        if prior_mean is not None and abs(float(prior_mean) - saved_prior) > 1e-9:
            analysis2 = analyze_reviews(product, reviews)
    finally:
        PRIOR_MEAN = saved_prior

    stats = analysis2 or analysis
    v = stats["review_count"]
    m = PRIOR_COUNT
    avg = stats["avg_rating"]
    weighted_rating = ((v / (v + m)) * (sum(float(r) for r in _ratings(reviews)) / v) + (m / (v + m)) * (prior_mean or saved_prior)) if v else (prior_mean or saved_prior)

    raw_scores = {
        "rating": max(0.0, min(100.0, weighted_rating / 5.0 * 100.0)),
        "sentiment": max(0.0, min(100.0, (stats["mean_polarity"] + 1.0) * 50.0)),
        "consistency": max(0.0, min(100.0, (1.0 - stats["std_dev"] / 1.6) * 100.0)),
        "volume": min(100.0, (math.log1p(v) / math.log1p(VOLUME_SATURATION)) * 100.0) if v else 0.0,
        "verified": min(100.0, stats["verified_ratio"] * 100.0),
        "recency": min(100.0, stats["recency_factor"] * 100.0),
    }
    penalty = min(MAX_RISK_PENALTY, sum(f["penalty"] for f in stats["flags"]))
    base_score = sum(raw_scores[key] * WEIGHTS[key] for key in WEIGHTS)
    score = round(max(0.0, min(100.0, base_score * (1.0 - penalty))), 1)
    grade, label = _grade(score)

    components = []
    for key in ("rating", "sentiment", "consistency", "volume", "verified", "recency"):
        components.append({
            "key": key,
            "label": COMPONENT_LABELS[key],
            "score": round(raw_scores[key], 1),
            "weight": WEIGHTS[key],
            "points": round(raw_scores[key] * WEIGHTS[key] * (1.0 - penalty), 1),
            "detail": stats.get("_details", {}).get(key, ""),
        })
    components.sort(key=lambda c: c["weight"], reverse=True)

    risk_level = "low"
    if penalty >= 0.10 or any(f["severity"] == "high" for f in stats["flags"]):
        risk_level = "high"
    elif penalty >= 0.035 or any(f["severity"] == "medium" for f in stats["flags"]):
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
            "flags": sorted(stats["flags"], key=lambda f: f["penalty"], reverse=True),
        },
        "components": components,
        "stats": {
            "review_count": v,
            "avg_rating": avg,
            "weighted_rating": round(weighted_rating, 2),
            "std_dev": stats["std_dev"],
            "distribution": stats["distribution"],
            "verified_ratio": stats["verified_ratio"],
            "duplicate_ratio": stats["duplicate_ratio"],
            "recency_factor": stats["recency_factor"],
            "mean_polarity": stats["mean_polarity"],
            "sentiment": stats["sentiment"],
        },
        "aspects": stats["aspects"],
        "pros": stats["pros"],
        "cons": stats["cons"],
        "top_reviews": stats["top_reviews"],
    }


def _ratings(reviews):
    return [int(r.get("rating", 0) or 0) for r in reviews if str(r.get("rating", "")).strip().isdigit() or isinstance(r.get("rating"), int)]


def score_only(product, reviews, prior_mean=None):
    """Cheap trust summary used when only score/grade/review count are needed."""
    return compute_trust(product, reviews, prior_mean=prior_mean)


def compute_all(products, reviews_by_product):
    """Compute trust analyses for a list of products using the catalog prior mean."""
    all_ratings = []
    for product in products:
        for review in reviews_by_product.get(product["id"], []):
            rating = review.get("rating")
            if isinstance(rating, (int, float)) and 1 <= rating <= 5:
                all_ratings.append(float(rating))
    prior_mean = (sum(all_ratings) / len(all_ratings)) if all_ratings else PRIOR_MEAN
    return {p["id"]: compute_trust(p, reviews_by_product.get(p["id"], []), prior_mean=prior_mean) for p in products}, prior_mean
