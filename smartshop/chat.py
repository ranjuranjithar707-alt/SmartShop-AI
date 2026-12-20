"""Chat orchestration: turns a message + session state into a grounded reply payload."""

import re
from datetime import datetime, timezone

from . import intent as intent_mod
from .compare import compare_products
from .preferences import CONCEPTS, describe, extract_preferences, has_constraints
from .rank import concept_label, rank_products
from .retrieve import BM25Index
from .sessions import new_id


def money(value):
    value = float(value or 0)
    return f"${value:,.0f}" if value.is_integer() else f"${value:,.2f}"


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verdict_for_trust(trust):
    score = trust.get("score", 0)
    risk = trust.get("risk", {})
    flags = risk.get("flags") or []
    if risk.get("level") == "high":
        return "Weak buy signal — reviewers report serious problems and risk signals are elevated."
    if score >= 82:
        return "Strong buy signal — consistent, recent and mostly verified reviews."
    if score >= 72:
        return "Generally reliable, with a few caveats worth checking in the aspect breakdown."
    if score >= 62:
        return "Mixed evidence — a fair share of reviewers raise complaints."
    return "Weak buy signal — " + (flags[0].get("label", "risk signals") if flags else "reviews are inconsistent and ratings are low.")


def sentiment_word(positive_pct):
    if positive_pct >= 75:
        return "praised"
    if positive_pct >= 55:
        return "mostly positive"
    if positive_pct >= 40:
        return "mixed"
    return "criticised"


def aspect_focus(aspects, concepts):
    focused = []
    for concept in concepts or []:
        phrases = [concept.replace("-", " ")] + CONCEPTS.get(concept, [])
        for aspect in aspects or []:
            key = aspect["aspect"].lower().replace("-", " ")
            label = aspect["label"].lower()
            if any(p in key or p in label or key in p for p in phrases):
                if aspect not in focused:
                    focused.append(aspect)
    return focused[:3]


class ChatEngine:
    def __init__(self, catalog, index=None):
        self.catalog = catalog
        self.index = index or BM25Index(catalog)
        self.starters = self._build_starters()

    # ------------------------------------------------------------------ public
    def respond(self, message, session):
        text = (message or "").strip()
        state = session["state"]
        base_prefs = state.get("prefs") if isinstance(state.get("prefs"), dict) else None
        fresh = extract_preferences(text, self.catalog, base=None)
        merged_base = base_prefs
        if base_prefs:
            fresh_cat = fresh.get("category")
            fresh_brand = fresh.get("brand")
            if fresh_cat and base_prefs.get("category") and fresh_cat != base_prefs["category"]:
                merged_base = None
            elif fresh_brand and base_prefs.get("brand") and fresh_brand != base_prefs["brand"]:
                merged_base = None
            elif fresh_cat and base_prefs.get("brand") and not fresh_brand:
                # a freshly named category starts a new browse: drop the old brand filter
                merged_base = {k: v for k, v in base_prefs.items() if k != "brand"}
        prefs = extract_preferences(text, self.catalog, base=merged_base)
        matches = intent_mod.match_products(text, self.catalog, limit=4)
        label = intent_mod.classify(text, fresh, matches, state)

        greeting_prefix = ""
        if label not in ("greeting", "thanks") and intent_mod.GREETING_RE.search(text.lower()):
            greeting_prefix = self._greeting_word(text)

        if label == "greeting":
            payload = self._reply_greeting(state)
        elif label == "thanks":
            payload = self._reply_thanks(state)
        elif label == "help":
            payload = self._reply_help(state)
        elif label == "compare":
            payload = self._reply_compare(text, matches, fresh, state)
        elif label == "trust":
            payload = self._reply_trust(text, matches, fresh, state)
        elif label == "alternatives":
            payload = self._reply_alternatives(matches[0][0], fresh, state)
        elif label == "more":
            payload = self._reply_more(text, session)
        elif label == "refine":
            payload = self._reply_refine(text, session)
        elif label == "product":
            payload = self._reply_product(matches[0][0], fresh, state)
        elif label == "recommend":
            payload = self._reply_recommend(text, prefs, fresh, state)
        else:
            payload = self._reply_fallback(text, fresh, state)

        if greeting_prefix:
            payload["reply"] = f"{greeting_prefix} {payload['reply']}"

        state["last_intent"] = label
        payload.setdefault("products", [])
        payload.setdefault("trust", None)
        payload.setdefault("comparison", None)
        payload.setdefault("relaxed", None)
        payload["intent"] = label
        payload["preferences"] = {
            "chips": describe(self._active_prefs_for_display(label, prefs, fresh, state), self.catalog),
            "raw": {
                k: v
                for k, v in prefs.items()
                if k not in ("evidence",) and v not in (None, [], False)
            },
        }
        if "suggestions" not in payload:
            payload["suggestions"] = self.starters[:4]
        payload["message_id"] = new_id("m")
        payload["created_at"] = now_iso()
        return payload

    def suggestions_for(self, session):
        state = session["state"] if session else {}
        if state.get("last_result_ids"):
            prefs = state.get("prefs") or {}
            cats = list(prefs.keys())
            if prefs.get("category"):
                label = self.catalog.category_label(prefs["category"])
                return [
                    f"Show cheaper {label.lower()}",
                    f"Show {label.lower()} with a trust score of 85+",
                    f"Best {label.lower()} under $100",
                    "Compare the top two",
                ]
            return ["Show cheaper options", "Show options with a trust score of 85+", "Compare the top two", "Show me laptops for students"]
        return self.starters[:6]

    # ------------------------------------------------------------------ helpers
    def _greeting_word(self, text):
        first = text.strip().split()[0].strip(",.!").lower()
        if first in ("hi", "hii", "hiii", "hello", "hey", "yo", "hiya", "greetings", "namaste", "sup"):
            return "Hey!"
        return "Hello!"

    def _active_prefs_for_display(self, label, prefs, fresh, state):
        if label in ("recommend", "refine", "more"):
            return prefs
        return {}

    def _build_starters(self):
        catalog = self.catalog
        starters = []
        phones = sorted(
            [p for p in catalog.products if p["category"] == "phones"],
            key=lambda p: -catalog.trust[p["id"]]["score"],
        )
        if len(phones) >= 2:
            starters.append(f"Compare {phones[0]['name']} vs {phones[1]['name']}")
        headphones = [p for p in catalog.products if p["category"] == "headphones"]
        if headphones:
            starters.append("Best headphones under $250")
        laptops = [p for p in catalog.products if p["category"] == "laptops"]
        if laptops:
            starters.append("Show me laptops for students with a trust score above 70")
        riskiest = min(catalog.products, key=lambda p: (catalog.trust[p["id"]]["score"], -len(catalog.trust[p["id"]]["risk"]["flags"])))
        starters.append(f"What do reviewers say about the {riskiest['name']}?")
        starters.append("Running shoes under $100 with good cushioning")
        starters.append("Robot vacuum for pet hair with quiet operation")
        starters.append("Best budget smartwatch for fitness tracking")
        starters.append("Home office laptop with long battery life")
        # de-duplicate while keeping order
        seen = set()
        unique = []
        for s in starters:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        return unique

    def _top_cards(self, limit=3, category=None):
        pool = [p for p in self.catalog.products if not category or p["category"] == category]
        pool.sort(key=lambda p: -self.catalog.trust[p["id"]]["score"])
        cards = []
        for product in pool[:limit]:
            trust = self.catalog.trust[product["id"]]
            reasons = [
                f"Trust {trust['score']}/100 ({trust['grade']} grade) from {trust['stats']['review_count']} reviews",
            ]
            if trust.get("pros"):
                reasons.append("Praised for " + ", ".join(p["label"] for p in trust["pros"][:2]))
            cards.append(self.catalog.card(product, reasons))
        return cards

    def _save_results(self, state, prefs, items, query_text=None):
        ids = [item["product"]["id"] for item in items] if items and isinstance(items[0], dict) and "product" in items[0] else []
        state["prefs"] = prefs
        state["last_result_ids"] = ids
        shown = state.get("shown_ids") or []
        for pid in ids:
            if pid not in shown:
                shown.append(pid)
        state["shown_ids"] = shown[-40:]
        if query_text is not None:
            state["last_query"] = query_text

    # ------------------------------------------------------------------ intents
    def _reply_greeting(self, state):
        reply = (
            "Hi, I'm **SmartShop AI** — your review-powered shopping assistant. Tell me what you're shopping for "
            "(category, budget, must-have features) and I'll rank real products from this catalog using review evidence: "
            "trust scores, verified-purchase rates and aspect-level review analysis.\n\n"
            "Everything is computed locally from the product and review data — no paid APIs."
        )
        cards = self._top_cards(3)
        return {
            "reply": reply,
            "products": cards,
            "suggestions": self.starters[:4],
        }

    def _reply_thanks(self, state):
        reply = "You're welcome! Tell me if you want cheaper options, a side-by-side comparison, or the review analysis behind any trust score."
        return {"reply": reply, "suggestions": self.starters[:3]}

    def _reply_help(self, state):
        reply = (
            "Here's what I can do — all answers are grounded in the catalog's "
            f"{len(self.catalog.products)} products and {len(self.catalog.reviews):,} reviews:\n\n"
            "• **Recommend products** from natural language, e.g. \"best noise cancelling headphones under $200\" or \"laptop for students with a trust score above 75\".\n"
            "• **Explain trust scores** — weighted rating, sentiment, consistency, verified purchases, freshness and volume, adjusted for fake-review risk signals.\n"
            "• **Analyse reviews by aspect** — what buyers praise and criticise (battery, camera, comfort, noise cancelling…).\n"
            "• **Compare products** side by side — \"compare Nova X3 Pro vs Pixelon 9\" — with a computed verdict.\n"
            "• **Refine** — \"show cheaper options\", \"only 85+ trust score\", \"more options\".\n"
            "• **Track preferences** during a chat and persist history in your browser."
        )
        return {"reply": reply, "suggestions": self.starters[:4]}

    def _reply_alternatives(self, product, fresh, state):
        prefs = {
            "category": product["category"],
            "brand": None,
            "budget_min": fresh.get("budget_min"),
            "budget_max": fresh.get("budget_max"),
            "around": fresh.get("around"),
            "min_trust": fresh.get("min_trust"),
            "concepts": [],
            "sort": fresh.get("sort") or "trust_desc",
            "verified_only": bool(fresh.get("verified_only")),
        }
        label = self.catalog.category_label(product["category"]).lower()
        intro = (
            f"Here are alternatives to the **{product['name']}** in {label}, "
            "ranked by trust score, relevance and price:"
        )
        query_text = f"{product['name']} {product.get('description', '')} {' '.join(product.get('tags') or [])}"
        payload = self._reply_recommend(
            "",
            prefs,
            fresh,
            state,
            query_text=query_text,
            exclude_ids=[product["id"]],
            intro_override=intro,
        )
        shown = state.get("shown_ids") or []
        if product["id"] not in shown:
            shown.append(product["id"])
        state["shown_ids"] = shown
        return payload

    def _reply_recommend(self, text, prefs, fresh, state, query_text=None, exclude_ids=None, intro_override=None):
        # cheap follow-ups without explicit numbers: tighten budget relative to previous search
        working = dict(prefs)
        working["concepts"] = list(prefs.get("concepts") or [])
        notes_extra = []
        if re.search(r"\b(cheaper|less expensive|more affordable|lower price|even cheaper|cheaper ones)\b", text.lower()) and fresh.get("budget_max") is None and fresh.get("budget_min") is None:
            base_max = prefs.get("budget_max") or prefs.get("around")
            pool_prices = [self.catalog.by_id[pid]["price"] for pid in state.get("last_result_ids", []) if pid in self.catalog.by_id]
            reference = base_max or (max(pool_prices) if pool_prices else None)
            if reference:
                working["budget_max"] = round(reference * 0.75, 2)
                working["around"] = None
                working["sort"] = "price_asc"
                notes_extra.append(f"Lowered the budget ceiling to {money(working['budget_max'])}.")
        if re.search(r"\b(higher trust|more trusted|better trust|more reliable|more trustworthy)\b", text.lower()) and fresh.get("min_trust") is None:
            working["min_trust"] = max(prefs.get("min_trust") or 0, 80)
            notes_extra.append("Raised the minimum trust score to 80.")
        if fresh.get("verified_only"):
            working["verified_only"] = True

        # "alternatives to X" / cheap alternatives anchored on the product just discussed
        topic_id = state.get("topic_product_id")
        if topic_id and topic_id in self.catalog.by_id and not fresh.get("category") and not fresh.get("brand"):
            topic = self.catalog.by_id[topic_id]
            if re.search(r"\b(alternative|alternatives|instead|other options\s+in|similar)\b", text.lower()):
                if not working.get("category"):
                    working["category"] = topic["category"]
                notes_extra.append(
                    f"Looking for alternatives to the {topic['name']} in {self.catalog.category_label(topic['category'])}."
                )
                exclude_ids = list(set(list(exclude_ids or []) + [topic_id]))
                if not state.get("last_query"):
                    query_text = f"{topic['category']} {topic['name']}"

        query = text if query_text is None else query_text
        ranked, relax = rank_products(
            self.catalog,
            self.index,
            working,
            query_text=query,
            exclude_ids=exclude_ids,
            limit=6,
        )
        if not ranked:
            reply = (
                "I couldn't find a product that satisfies those constraints, even after widening the filters. "
                "Try a higher budget or a broader category."
            )
            return {
                "reply": reply,
                "products": [],
                "suggestions": [
                    f"Best {self.catalog.category_label(working['category']).lower()}" if working.get("category") else "Best headphones under $250",
                    "Show me laptops for students with a trust score above 70",
                    "Show budget smartwatches",
                ],
            }

        cards = [self.catalog.card(item["product"], item["reasons"]) for item in ranked]
        relax_notes = list(notes_extra) + list(relax.get("notes") or [])
        reply = intro_override or self._recommend_intro(working, len(cards))
        reply += "\n\n" + self._ranked_lines(ranked, cards)
        reply += "\n\n" + self._recommend_verdict(ranked, cards)
        if relax_notes:
            reply += "\n\n" + " ".join(f"Note: {note}" for note in relax_notes)

        self._save_results(state, working, ranked, query_text=query)
        if ranked:
            state["topic_product_id"] = ranked[0]["product"]["id"]
        return {
            "reply": reply,
            "products": cards,
            "relaxed": relax if relax.get("notes") else None,
            "suggestions": self._suggestions_for_results(ranked, working, relax),
        }

    def _recommend_intro(self, prefs, count):
        bits = []
        category = prefs.get("category")
        brand = prefs.get("brand")
        concepts = [c for c in (prefs.get("concepts") or []) if c not in ("budget", "premium", "best value")]
        if brand:
            bits.append(brand)
        if category:
            bits.append(self.catalog.category_label(category).lower())
        elif not brand:
            bits.append("products")
        noun = " ".join(bits) if bits else "products"
        clause = f"for {noun}"
        if concepts:
            clause += " with " + ", ".join(concept_label(c) for c in concepts[:4])
        around = prefs.get("around")
        low, high = prefs.get("budget_min"), prefs.get("budget_max")
        if around:
            clause += f" around {money(around)}"
        elif high is not None and low is not None:
            clause += f" between {money(low)} and {money(high)}"
        elif high is not None:
            clause += f" under {money(high)}"
        elif low is not None:
            clause += f" from {money(low)}"
        if prefs.get("min_trust"):
            clause += f" with a trust score of {prefs['min_trust']}+"
        if prefs.get("verified_only"):
            clause += " backed mostly by verified buyers"
        word = "pick" if count == 1 else "picks"
        return f"Here {'is' if count == 1 else 'are'} {count} {word} {clause}, ranked by preference fit, trust score and price:"

    def _ranked_lines(self, ranked, cards):
        lines = []
        for index, (item, card) in enumerate(zip(ranked, cards), start=1):
            trust = card["trust"]
            lines.append(
                f"{index}. **{card['name']}** — {money(card['price'])} · Trust {trust['score']}/100 (Grade {trust['grade']})"
            )
            reasons = [r for r in (item["reasons"] or []) if not r.lower().startswith("trust ")][:3]
            if reasons:
                lines.append("   • " + " · ".join(reasons))
        return "\n".join(lines)

    def _recommend_verdict(self, ranked, cards):
        top = cards[0]
        top_item = ranked[0]
        trust = top["trust"]
        bits = [
            f"**Top pick: {top['name']}** at {money(top['price'])} — trust score {trust['score']}/100 "
            f"({trust['grade']} grade) from {top['review_count']} reviews"
        ]
        if top_item["matched_concepts"]:
            bits.append("it covers " + ", ".join(concept_label(c) for c in top_item["matched_concepts"][:3]))
        sentence = bits[0]
        if len(bits) > 1:
            sentence += ", and " + bits[1]
        sentence += "."
        alternatives = []
        if len(cards) > 1:
            second = cards[1]
            if second["price"] < top["price"]:
                save = top["price"] - second["price"]
                alternatives.append(f"choose the **{second['name']}** ({money(second['price'])}, saves {money(save)})")
            elif second["trust"]["score"] > trust["score"]:
                alternatives.append(
                    f"the **{second['name']}** scores higher on trust ({second['trust']['score']}/100) for {money(second['price'])}"
                )
            else:
                alternatives.append(f"compare it with the **{second['name']}** ({money(second['price'])})")
        if alternatives:
            sentence += " If you'd rather trade trust for price or dig deeper, " + "; ".join(alternatives) + "."
        full_card = self.catalog.trust.get(top["id"], {})
        cons = full_card.get("cons") or []
        if cons:
            worst = cons[0]
            if worst.get("score", worst.get("polarity", 0)) < -0.1:
                sentence += f" Main caveat: reviewers often flag {worst['label']}."
        return sentence

    def _suggestions_for_results(self, ranked, prefs, relax):
        out = []
        cards = [self.catalog.card(item["product"]) for item in ranked]
        first = cards[0]
        if len(cards) >= 2:
            out.append(f"Compare {first['name']} vs {cards[1]['name']}")
        lowest_price = min(c["price"] for c in cards)
        if lowest_price > 25:
            out.append("Show cheaper options")
        if first["trust"]["score"] < 85:
            out.append("Show options with a trust score of 85+")
        out.append(f"What do reviewers say about the {first['name']}?")
        if first["category"]:
            out.append(f"Show alternatives to the {first['name']}")
        return out[:5]

    def _reply_more(self, text, session):
        state = session["state"]
        prefs = dict(state.get("prefs") or {})
        exclude = list(state.get("shown_ids") or [])
        query = state.get("last_query") or ""
        fresh = extract_preferences(text, self.catalog, base=None)
        if fresh.get("min_trust") and not prefs.get("min_trust"):
            prefs["min_trust"] = fresh["min_trust"]
        if fresh.get("sort"):
            prefs["sort"] = fresh["sort"]
        if fresh.get("verified_only"):
            prefs["verified_only"] = True
        ranked, relax = rank_products(
            self.catalog, self.index, prefs, query_text=query, exclude_ids=exclude, limit=6
        )
        if not ranked:
            reply = (
                "You've seen every product that fits those criteria in this catalog. "
                "Try widening the budget, removing a filter, or switching to another category."
            )
            category = prefs.get("category")
            suggestions = [
                f"Best {self.catalog.category_label(category).lower()} under $300" if category else "Best headphones under $250",
                "Show me laptops for students with a trust score above 70",
                "Running shoes under $100 with good cushioning",
            ]
            return {"reply": reply, "products": [], "suggestions": suggestions, "relaxed": None}

        cards = [self.catalog.card(item["product"], item["reasons"]) for item in ranked]
        reply = f"Here are {len(cards)} more option{'s' if len(cards) != 1 else ''} you haven't seen yet:"
        reply += "\n\n" + self._ranked_lines(ranked, cards)
        reply += "\n\n" + self._recommend_verdict(ranked, cards)
        notes = list(relax.get("notes") or [])
        if notes:
            reply += "\n\n" + " ".join(f"Note: {note}" for note in notes)
        self._save_results(state, prefs, ranked, query_text=None)
        return {
            "reply": reply,
            "products": cards,
            "relaxed": relax if notes else None,
            "suggestions": self._suggestions_for_results(ranked, prefs, relax),
        }

    def _reply_refine(self, text, session):
        state = session["state"]
        base = dict(state.get("prefs") or {})
        query = state.get("last_query") or ""
        prefs = extract_preferences(text, self.catalog, base=base)
        if prefs.get("category") is None and base.get("category"):
            prefs["category"] = base["category"]
        return self._reply_recommend(text, prefs, extract_preferences(text, self.catalog), state, query_text=query)

    def _reply_product(self, product, fresh, state):
        detail = self.catalog.detail(product["id"])
        trust = detail["trust"]
        stats = trust["stats"]
        specs = detail.get("specs") or {}
        spec_pairs = []
        for key, value in specs.items():
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(v) for v in value)
            elif isinstance(value, bool):
                value = "Yes" if value else "No"
            spec_pairs.append(f"{key}: {value}")
        spec_line = " · ".join(spec_pairs[:6])
        lines = [
            f"**{detail['icon']} {detail['name']}** — {detail['brand']} · {detail['category_label']} · {money(detail['price'])}",
            detail["description"],
        ]
        if spec_line:
            lines.append("Specs — " + spec_line)
        lines.append(
            f"**Trust {trust['score']}/100 (Grade {trust['grade']})** — {stats['avg_rating']:.2f}★ from "
            f"{stats['review_count']} reviews · {round(stats['verified_ratio'] * 100)}% verified purchases · "
            f"{stats['sentiment']['positive_pct']}% positive sentiment"
        )
        if trust.get("pros"):
            lines.append("Reviewers praise: " + "; ".join(
                f"{p['label']} ({sentiment_word(self._aspect_positive_pct(trust, p['label']))}, {p['mentions']} mentions)"
                for p in trust["pros"][:3]
            ))
        if trust.get("cons"):
            lines.append("Reviewers flag: " + "; ".join(
                f"{c['label']} ({sentiment_word(self._aspect_positive_pct(trust, c['label']))}, {c['mentions']} mentions)"
                for c in trust["cons"][:3]
            ))
        lines.append(verdict_for_trust(trust))
        card = self.catalog.card(detail, ["Details, specs and review summary from the catalog"])
        state["topic_product_id"] = detail["id"]
        return {
            "reply": "\n".join(lines),
            "products": [card],
            "trust": {"product": self._slim_detail(detail), "trust": trust},
            "suggestions": self._suggestions_for_product(detail),
        }

    def _aspect_positive_pct(self, trust, label):
        for aspect in trust.get("aspects") or []:
            if aspect["label"] == label:
                return aspect.get("positive_pct", 0)
        return 0

    def _slim_detail(self, detail):
        return {k: v for k, v in detail.items() if k != "trust"}

    def _suggestions_for_product(self, detail):
        name = detail["name"]
        category = detail["category"]
        category_label = self.catalog.category_label(category).lower()
        return [
            f"What do reviewers say about the {name}?",
            f"Show alternatives to the {name}",
            f"Best {category_label} under {money(detail['price'])}",
            f"Show {category_label} with a trust score of 80+",
        ]

    def _reply_trust(self, text, matches, fresh, state):
        if matches:
            product = matches[0][0]
            detail = self.catalog.detail(product["id"])
            trust = detail["trust"]
            stats = trust["stats"]
            lines = [
                f"**{detail['icon']} {detail['name']} — trust score {trust['score']}/100 (Grade {trust['grade']}, {trust['label']})**",
                f"{stats['avg_rating']:.2f}★ average from {stats['review_count']} reviews · "
                f"{round(stats['verified_ratio'] * 100)}% verified purchases · "
                f"{stats['sentiment']['positive_pct']}% positive sentiment",
                "",
                "Why this score (top components):",
            ]
            components = sorted(trust.get("components") or [], key=lambda c: -c["points"])[:3]
            for comp in components:
                lines.append(f"• **{comp['label']}** {comp['score']}/100 (weight {round(comp['weight'] * 100)}%): {comp['detail']}")
            risk = trust.get("risk") or {}
            if risk.get("flags"):
                lines.append("Risk signals: " + "; ".join(f.get("label", "") for f in risk["flags"]))
            else:
                lines.append("Risk signals: none detected (no duplicate reviews, no extreme polarization, healthy verified ratio).")

            asked_concepts = fresh.get("concepts") or []
            focused = aspect_focus(trust.get("aspects"), asked_concepts)
            if asked_concepts and not focused:
                lines.append(
                    "\nOn **" + ", ".join(concept_label(c) for c in asked_concepts[:3]) + "**: reviewers rarely discuss this for this product."
                )
            if focused:
                for aspect in focused:
                    if aspect["mentions"] == 0:
                        lines.append(f"\nOn **{aspect['label']}**: reviewers rarely mention it for this product.")
                    else:
                        lines.append(
                            f"\nOn **{aspect['label']}**: {aspect['positive_pct']}% of {aspect['mentions']} mentions are positive — "
                            f"{sentiment_word(aspect['positive_pct'])}."
                        )

            praised = [a for a in (trust.get("aspects") or []) if a["mentions"] >= 3 and a["positive_pct"] >= 60]
            criticised = [a for a in (trust.get("aspects") or []) if a["mentions"] >= 3 and a["positive_pct"] < 45]
            praised.sort(key=lambda a: -a["score"])
            criticised.sort(key=lambda a: a["score"])
            if praised:
                lines.append(
                    "Reviewers praise: " + ", ".join(f"{a['label']} ({a['positive_pct']}% positive, {a['mentions']} mentions)" for a in praised[:3])
                )
            if criticised:
                lines.append(
                    "Reviewers criticise: " + ", ".join(f"{a['label']} ({a['positive_pct']}% positive, {a['mentions']} mentions)" for a in criticised[:3])
                )
            if trust.get("pros"):
                quote = trust["pros"][0].get("quote")
                if quote:
                    lines.append(f'Representative positive review: "{quote}"')
            if trust.get("cons"):
                quote = trust["cons"][0].get("quote")
                if quote:
                    lines.append(f'Representative critical review: "{quote}"')
            lines.append("")
            lines.append("**Verdict:** " + verdict_for_trust(trust))
            card = self.catalog.card(detail)
            state["topic_product_id"] = detail["id"]
            return {
                "reply": "\n".join(lines),
                "products": [],
                "trust": {"product": self._slim_detail(detail), "trust": trust},
                "suggestions": self._suggestions_for_product(detail),
            }

        # no specific product named: category / concept / catalog-wide trust overview
        category = fresh.get("category")
        if category or fresh.get("concepts"):
            ranked, relax = rank_products(
                self.catalog,
                self.index,
                {**fresh, "sort": fresh.get("sort") or "trust_desc"},
                query_text=text,
                limit=5,
            )
            if ranked:
                cards = [self.catalog.card(item["product"], item["reasons"]) for item in ranked]
                scope = self.catalog.category_label(category).lower() if category else "the catalog"
                body = self._ranked_lines(ranked, cards)
                concepts = fresh.get("concepts") or []
                aspect_lines = []
                if concepts:
                    for item in ranked:
                        product = item["product"]
                        product_trust = self.catalog.trust[product["id"]]
                        for aspect in aspect_focus(product_trust.get("aspects"), concepts):
                            aspect_lines.append(
                                f"• {product['name']} — {aspect['label']}: {aspect['positive_pct']}% of "
                                f"{aspect['mentions']} mentions positive ({sentiment_word(aspect['positive_pct'])})."
                            )
                if aspect_lines:
                    body += (
                        "\n\nWhat reviewers say on "
                        + ", ".join(concept_label(c) for c in concepts[:3])
                        + ":\n"
                        + "\n".join(aspect_lines[:8])
                    )
                reply = (
                    f"Here's how the most trustworthy matches in {scope} rank by review-based trust score:\n\n"
                    + body
                    + "\n\nAsk about any product by name for the full breakdown, or tell me to compare two of them."
                )
                self._save_results(state, {**fresh, "sort": "trust_desc"}, ranked, query_text=text)
                state["topic_product_id"] = cards[0]["id"]
                return {
                    "reply": reply,
                    "products": cards,
                    "relaxed": relax if relax.get("notes") else None,
                    "suggestions": self._suggestions_for_results(ranked, fresh, relax),
                }

        top = self._top_cards(3)
        cards = sorted(self.catalog.products, key=lambda p: self.catalog.trust[p["id"]]["score"])
        flagged = [p for p in cards if self.catalog.trust[p["id"]]["risk"]["flags"]][:3]
        lines = [
            "Trust scores are computed from stored reviews only: weighted rating, sentiment, rating consistency, "
            "verified purchases, freshness and review volume — then discounted for fake-review risk signals.\n",
            "**Most trusted right now:** " + ", ".join(
                f"{c['name']} ({c['trust']['score']}/100, Grade {c['trust']['grade']})" for c in top
            ) + ".",
        ]
        if flagged:
            lines.append(
                "**Watch out:** " + ", ".join(
                    f"{p['name']} ({self.catalog.trust[p['id']]['score']}/100, risk: {', '.join(f.get('label', '') for f in self.catalog.trust[p['id']]['risk']['flags'][:2])})"
                    for p in flagged
                ) + " have risk signals in their review data."
            )
        lines.append("\nName any product to see its full trust breakdown and review analysis.")
        return {
            "reply": "\n".join(lines),
            "products": top,
            "suggestions": [
                f"What do reviewers say about the {flagged[0]['name']}?" if flagged else "What do reviewers say about the Bolt M6?",
                "Compare Pixelon 9 vs Pixelon 9a",
                "Show headphones with a trust score above 75",
                "Show me laptops for students with a trust score above 70",
            ],
        }

    def _reply_compare(self, text, matches, fresh, state):
        targets, had_split = intent_mod.compare_targets(text, self.catalog)
        intro_note = ""
        ids = [t["id"] for t in targets[:3]]
        if len(ids) < 2:
            if len(ids) == 1:
                product = self.catalog.by_id[ids[0]]
                alternatives = [
                    p for p in self.catalog.products
                    if p["category"] == product["category"] and p["id"] != product["id"]
                ]
                alternatives.sort(key=lambda p: -self.catalog.trust[p["id"]]["score"])
                if alternatives:
                    alt = alternatives[0]
                    ids.append(alt["id"])
                    intro_note = (
                        f"You named the {product['name']}, so I compared it against the top-rated alternative "
                        f"in {self.catalog.category_label(product['category'])}: the {alt['name']}."
                    )
            if len(ids) < 2 and fresh.get("category"):
                ranked, _ = rank_products(
                    self.catalog, self.index, {**fresh, "sort": "trust_desc"},
                    query_text=text, limit=2,
                )
                ids = [item["product"]["id"] for item in ranked]
                if len(ids) >= 2:
                    intro_note = "I compared the two strongest matches for your request."
            if len(ids) < 2 and state.get("last_result_ids"):
                ids = list(state["last_result_ids"])[:3]
                if len(ids) >= 2:
                    intro_note = "I compared the top matches from your previous search."

        if len(ids) < 2:
            reply = (
                "Sure — which two products should I compare? You can name them directly, for example "
                f"\"compare {self._starter_pair()}\"."
            )
            return {
                "reply": reply,
                "suggestions": [f"Compare {self._starter_pair()}", "Best phones under $600", "What do reviewers say about the Pixelon 9?"],
            }

        comparison = compare_products(self.catalog, ids)
        if not comparison:
            reply = "I need two different products from the catalog to compare. Try naming both products."
            return {"reply": reply, "suggestions": [f"Compare {self._starter_pair()}"]}

        products = comparison["products"]
        verdict = comparison["verdict"]
        names = " vs ".join(p["name"] for p in products)
        lines = [f"**{names} — side-by-side comparison**"]
        if intro_note:
            lines.append(intro_note)
        lines.append("")
        key_rows = [r for r in comparison["rows"] if r["key"] in ("price", "trust", "rating", "reviews", "verified")]
        for row in key_rows:
            values = " vs ".join(f"{v['display']}" + (" ✓" if v["best"] else "") for v in row["values"])
            lines.append(f"• **{row['label']}**: {values}")
        lines.append("")
        lines.append("**Verdict:** " + verdict["summary"])
        if verdict.get("tradeoffs"):
            lines.append("")
            lines.append("Trade-offs:")
            for trade in verdict["tradeoffs"]:
                lines.append(f"• {trade['summary']}")
        lines.append("")
        lines.append("The full table below includes specs, review sentiment and aspect highlights for each product.")

        state["topic_product_id"] = verdict["winner_id"]
        suggestions = [
            f"What do reviewers say about the {verdict['winner_name']}?",
            f"Show alternatives to the {verdict['winner_name']}",
        ]
        if len(products[0].get("category", "")) and products[0]["category"] == products[1]["category"]:
            label = self.catalog.category_label(products[0]["category"]).lower()
            suggestions.append(f"Show cheaper {label}")
        else:
            suggestions.append("Show cheaper options")
        suggestions.append("Compare the top two phones")
        return {
            "reply": "\n".join(lines),
            "comparison": comparison,
            "suggestions": suggestions[:4],
            "products": [],
        }

    def _starter_pair(self):
        phones = sorted(
            [p for p in self.catalog.products if p["category"] == "phones"],
            key=lambda p: -self.catalog.trust[p["id"]]["score"],
        )
        if len(phones) >= 2:
            return f"{phones[0]['name']} vs {phones[1]['name']}"
        products = self.catalog.products
        return f"{products[0]['name']} vs {products[1]['name']}" if len(products) >= 2 else "two products"

    def _reply_fallback(self, text, fresh, state):
        reply = (
            "I couldn't map that to a product request yet. I can recommend products, explain review-based trust scores, "
            "compare items and analyse reviews — all from this catalog's data.\n\n"
            "Try:\n"
            f"• \"{self.starters[1] if len(self.starters) > 1 else 'Best headphones under $250'}\"\n"
            "• \"Is the Pixelon 9 trustworthy?\"\n"
            f"• \"{self.starters[0] if self.starters else 'Compare Pixelon 9 vs Pixelon 9a'}\""
        )
        return {"reply": reply, "suggestions": self.starters[:4]}
