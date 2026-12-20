"""Extract shopping preferences (budget, category, brand, concepts) from text."""

import re

from .nlp import contains_phrase, find_phrase

# Free-text phrases that map to catalog tags / shopping concepts.
CONCEPTS = {
    "anc": ["anc", "noise cancelling", "noise cancelling", "noise cancellation", "noise-cancelling", "noise canceling", "active noise"],
    "wireless": ["wireless", "bluetooth", "cordless", "true wireless"],
    "earbuds": ["earbuds", "earbud", "in-ear", "in ear", "buds", "earphones"],
    "over-ear": ["over-ear", "over ear", "around ear"],
    "open-ear": ["open-ear", "open ear", "bone conduction"],
    "wired": ["wired", "cable"],
    "studio": ["studio", "music production", "mixing", "monitoring"],
    "gaming": ["gaming", "gamer", "games", "fps", "esports"],
    "running": ["running", "runner", "run", "jogging", "marathon", "jogs"],
    "hiking": ["hiking", "hike", "trail", "outdoor", "trekking"],
    "waterproof": ["waterproof", "water resistant", "water-resistant", "rain", "wet"],
    "water-resistant": ["splash", "sweat", "sweaty", "gym"],
    "lightweight": ["lightweight", "light weight", "light-weight", "light", "featherweight", "portable", "easy to carry"],
    "portable": ["portable", "travel", "on the go", "commute", "commuting", "backpack"],
    "camera": ["camera", "photo", "photos", "photography", "selfie", "selfies", "picture", "pictures", "video recording"],
    "photo-editing": ["photo editing", "lightroom", "photoshop", "raw photos"],
    "video-editing": ["video editing", "video editor", "editing", "render", "rendering", "premiere", "davinci", "4k footage"],
    "photography": ["photography", "camera phone", "camera-first"],
    "battery": ["battery life", "battery", "long lasting", "long battery", "all day battery", "runtime"],
    "fast-charging": ["fast charging", "fast charge", "quick charge", "quick charging", "charges fast"],
    "wireless-charging": ["wireless charging", "wireless charge"],
    "5g": ["5g"],
    "oled": ["oled", "amoled"],
    "ai": ["ai", "artificial intelligence", "machine learning"],
    "foldable": ["foldable", "folding", "fold", "dual screen"],
    "compact": ["compact", "small phone", "small", "one hand", "one-handed", "pocketable", "light"],
    "mid-range": ["mid-range", "midrange", "mid range", "mid tier"],
    "student": ["student", "college", "school", "university", "studying", "study"],
    "office": ["office", "work", "working from home", "spreadsheets", "meetings", "productivity", "business"],
    "business": ["business", "professional", "corporate"],
    "travel": ["travel", "trip", "flight", "flights", "airplane", "vacation", "hotel"],
    "family": ["family", "families", "kids", "household"],
    "creator": ["creator", "content creator", "youtuber", "designer", "design work"],
    "multitasking": ["multitasking", "many tabs", "multitask", "heavy workloads"],
    "keyboard": ["keyboard", "typing", "type a lot", "key travel"],
    "durable": ["durable", "durability", "rugged", "sturdy", "tough", "long lasting build", "industrial"],
    "portable laptop": ["ultrabook", "chromebook", "thin laptop"],
    "sound": ["sound", "sound quality", "audio", "bass", "mids", "treble", "clarity", "music quality"],
    "music": ["music", "songs", "podcasts", "listening", "spotify"],
    "calls": ["calls", "calling", "phone calls", "zoom calls", "meetings", "microphone", "mic"],
    "comfort": ["comfort", "comfortable", "comfy", "soft", "long sessions"],
    "cushioning": ["cushioning", "cushioned", "shock absorption", "plush", "soft sole", "impact"],
    "eco": ["eco", "sustainable", "recycled", "eco friendly", "eco-friendly"],
    "everyday": ["everyday", "daily", "casual", "day to day"],
    "sport": ["sport", "sports", "athletic", "court", "tennis", "football", "training shoes"],
    "health": ["health", "heart rate", "spo2", "blood oxygen", "sleep tracking", "step counting", "blood pressure"],
    "sleep": ["sleep", "sleep tracking", "insomnia"],
    "fitness": ["fitness", "workout", "gym", "exercise", "training", "step tracking"],
    "gps": ["gps", "navigation", "route tracking", "map"],
    "quiet": ["quiet", "silent", "low noise", "not loud"],
    "air-purifier": ["air purifier", "purifier", "allergy", "allergies", "allergens", "air quality", "hepa", "smoke", "dust"],
    "robot-vacuum": ["robot vacuum", "robot cleaner", "vacuum", "vacuum cleaner", "mop", "mopping", "robot"],
    "pet": ["pet", "pets", "dog", "cat", "pet hair", "hair"],
    "air-fryer": ["air fryer", "airfryer", "fryer", "oil free"],
    "kitchen": ["kitchen", "cooking", "cook", "appliance"],
    "coffee": ["coffee", "espresso", "latte", "cappuccino"],
    "smart-home": ["smart home", "smarthome", "smart device", "automation", "voice assistant", "alexa", "google home"],
    "smart-speaker": ["smart speaker", "speaker", "speakers"],
    "budget": ["cheap", "cheapest", "budget", "affordable", "inexpensive", "low price", "low-cost", "save money", "tight budget", "not expensive"],
    "premium": ["premium", "flagship", "high end", "high-end", "top of the line", "luxury", "pro"],
    "best value": ["best value", "value for money", "bang for the buck", "bang for buck", "worth the money", "good deal", "bargain"],
    "performance": ["fast", "powerful", "performance", "speed", "snappy", "responsive", "no lag", "high performance"],
    "display": ["display", "screen", "bright screen", "refresh rate", "resolution", "colors", "colourful", "oled screen"],
    "rugged": ["rugged", "drop proof", "heavy duty", "built tough"],
    "grip": ["grip", "traction", "non slip", "non-slip", "court shoes"],
    "app": ["app", "app control", "companion app", "phone app"],
    "timer": ["timer", "delay start", "programmable", "pre-set"],
}

UNITS_AFTER_NUMBER = (
    "hour", "hours", "hr", "hrs", "day", "days", "gb", "mb", "tb", "mah", "mp",
    "hz", "inch", "inches", "in", "w", "kw", "l", "litre", "liter", "ml", "g",
    "kg", "mm", "cm", "pa", "star", "stars", "percent", "%", "years", "months",
)

_MONEY = r"(?:\$|usd\s*|€|£|₹\s*)?(\d[\d,]*(?:\.\d+)?\s*[km]?)"
_NUM_RE = re.compile(_MONEY, re.IGNORECASE)

TRUST_PATTERNS = [
    r"trust(?:ed)?\s*(?:score)?\s*(?:of|above|over|at least|higher than|>=|>)?\s*(\d{2,3})",
    r"(\d{2,3})\s*\+?\s*(?:or higher\s*)?trust(?:ed|\s*score)?",
    r"trust(?:ed)?\s*score\s*(?:above|over|at least)\s*(\d{2,3})",
]


def _to_amount(token):
    token = token.strip().lower().replace(",", "").replace(" ", "")
    if not token:
        return None
    multiplier = 1
    if token.endswith("k"):
        multiplier = 1000
        token = token[:-1]
    elif token.endswith("m"):
        multiplier = 1000000
        token = token[:-1]
    try:
        return float(token) * multiplier
    except ValueError:
        return None


def _match_amount(text, match, end_group):
    """Return the numeric amount of a match unless the number is clearly a spec unit."""
    raw = match.group(end_group)
    value = _to_amount(raw)
    if value is None:
        return None
    tail = text[match.end():]
    if re.match(r"\s*(?:[a-z%]+)", tail):
        unit = re.match(r"\s*([a-z%]+)", tail).group(1)
        if unit in UNITS_AFTER_NUMBER:
            return None
    return value


def _extract_budget(text):
    budget = {"min": None, "max": None, "around": None, "evidence": []}
    patterns_range = [
        r"(?:between|from)\s+" + _MONEY + r"\s*(?:and|to|-|–)\s*" + _MONEY,
        _MONEY + r"\s*(?:-|–|to)\s*" + _MONEY,
        _MONEY + r"\s*(?:and|to)\s*" + _MONEY,
    ]
    for pattern in patterns_range:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            low, high = _to_amount(match.group(1)), _to_amount(match.group(2))
            if low and high and low < high and low >= 5:
                budget["min"], budget["max"] = low, high
                budget["evidence"].append(match.group(0).strip())
                text = text.replace(match.group(0), " ")
                break

    approx_patterns = [
        r"(?:around|about|roughly|approximately|approx\.?|near|~)\s*" + _MONEY,
        _MONEY + r"\s*(?:ish|or so)",
    ]
    if budget["max"] is None:
        for pattern in approx_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                value = _match_amount(text, match, 1)
                if value and value >= 10:
                    budget["around"] = value
                    budget["min"] = round(value * 0.75, 2)
                    budget["max"] = round(value * 1.3, 2)
                    budget["evidence"].append(match.group(0).strip())
                    text = text.replace(match.group(0), " ")
                    break

    max_patterns = [
        r"(?:under|below|less than|lower than|cheaper than|max(?:imum)?|up to|within|no more than|at most|budget(?: of| is|:)?|<=|<)\s*" + _MONEY,
        _MONEY + r"\s*(?:or less|max(?:imum)?|budget|tops)\b",
    ]
    max_hit = None
    for pattern in max_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value = _match_amount(text, match, 1)
            if value and value >= 5:
                max_hit = (value, match.group(0).strip())
                break
        if max_hit:
            break
    upstream_cheaper = re.search(r"(?:cheaper|less expensive|lower priced|nothing over|under|below)\b", text)
    if max_hit and not budget["around"]:
        budget["max"] = max_hit[0] if budget["max"] is None else min(budget["max"], max_hit[0])
        budget["evidence"].append(max_hit[1])

    min_hit = None
    min_patterns = [
        r"(?:over|above|more than|at least|starting at|minimum of|>=|>)\s*" + _MONEY,
        _MONEY + r"\s*(?:or more|\+|plus)\b",
    ]
    if not budget["max"] or upstream_cheaper is None:
        for pattern in min_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                value = _match_amount(text, match, 1)
                if value and value >= 20:
                    min_hit = (value, match.group(0).strip())
                    break
            if min_hit:
                break
    if min_hit and (budget["min"] is None or min_hit[0] > budget["min"]):
        if budget["max"] is None or min_hit[0] < budget["max"]:
            budget["min"] = min_hit[0]
            budget["evidence"].append(min_hit[1])
    return budget


def _extract_trust_min(text):
    for pattern in TRUST_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            if 20 <= value <= 100:
                return value, match.group(0).strip()
    if re.search(r"(highly trusted|very trustworthy|most trustworthy|top rated|highly rated)", text):
        return 75, "highly trusted"
    return None, None


def _mask(text, pattern_list):
    for pattern in pattern_list:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text


def extract_preferences(message, catalog, base=None):
    """Extract structured preferences from a message, optionally merging a base."""
    text = (message or "").lower()
    prefs = {
        "budget_min": None,
        "budget_max": None,
        "around": None,
        "category": None,
        "brand": None,
        "concepts": [],
        "min_trust": None,
        "sort": None,
        "verified_only": False,
        "evidence": [],
    }
    if base:
        prefs.update({
            "budget_min": base.get("budget_min"),
            "budget_max": base.get("budget_max"),
            "around": base.get("around"),
            "category": base.get("category"),
            "brand": base.get("brand"),
            "concepts": list(base.get("concepts") or []),
            "min_trust": base.get("min_trust"),
            "sort": base.get("sort"),
            "verified_only": base.get("verified_only", False),
            "evidence": [],
        })

    # category (earliest mention wins so "headphones under $200" stays headphones)
    best_category = None
    best_pos = 10 ** 6
    for key, aliases in catalog.category_aliases.items():
        for alias in aliases:
            pos = find_phrase(text, alias)
            if 0 <= pos < best_pos:
                best_pos = pos
                best_category = key
    if best_category:
        if prefs["category"] and prefs["category"] != best_category:
            # switching category resets category-specific concepts
            prefs["concepts"] = []
        prefs["category"] = best_category
        prefs["evidence"].append(f"category: {catalog.category_label(best_category)}")

    # brand
    for brand in catalog.brands:
        if contains_phrase(text, brand.lower()):
            prefs["brand"] = brand
            prefs["evidence"].append(f"brand: {brand}")
            break

    # concepts
    matched_concepts = []
    for concept, phrases in CONCEPTS.items():
        if any(contains_phrase(text, phrase) for phrase in phrases):
            if concept not in matched_concepts:
                matched_concepts.append(concept)
    for concept in matched_concepts:
        if concept not in prefs["concepts"]:
            prefs["concepts"].append(concept)
    if matched_concepts:
        prefs["evidence"].append("keywords: " + ", ".join(matched_concepts[:5]))

    # trust threshold (masked out before budget parsing)
    trust_min, trust_ev = _extract_trust_min(text)
    if trust_min is not None:
        prefs["min_trust"] = trust_min
        prefs["evidence"].append(f"min trust: {trust_min}")
        text = _mask(text, TRUST_PATTERNS)
        text = re.sub(r"(highly trusted|very trustworthy|most trustworthy)", " ", text)

    # budget
    budget = _extract_budget(text)
    if budget["max"] is not None:
        prefs["budget_max"] = budget["max"]
    if budget["min"] is not None:
        prefs["budget_min"] = budget["min"]
    if budget["around"] is not None:
        prefs["around"] = budget["around"]
    if budget["evidence"]:
        prefs["evidence"].extend(f"budget: {ev}" for ev in budget["evidence"])

    # sort intentions
    if re.search(r"\b(cheapest|lowest price|price low to high|sort by price)\b", text):
        prefs["sort"] = "price_asc"
        prefs["evidence"].append("sort: cheapest first")
    elif re.search(r"\b(most expensive|highest price)\b", text):
        prefs["sort"] = "price_desc"
    elif re.search(r"\b(highest trust|most trusted|trust score first|top trust)\b", text):
        prefs["sort"] = "trust_desc"
        prefs["evidence"].append("sort: trust first")
    elif re.search(r"\b(best rated|top rated|highest rated|highest rating)\b", text):
        prefs["sort"] = "rating_desc"
        prefs["evidence"].append("sort: best rated")
    elif re.search(r"\b(most reviewed|popular)\b", text):
        prefs["sort"] = "reviews_desc"
    if re.search(r"\b(verified reviews only|verified buyers only)\b", text):
        prefs["verified_only"] = True

    return prefs


def has_constraints(prefs):
    return bool(
        prefs.get("category")
        or prefs.get("brand")
        or prefs.get("concepts")
        or prefs.get("budget_max")
        or prefs.get("budget_min")
        or prefs.get("min_trust")
    )


def describe(prefs, catalog):
    """Human-readable preference chips for the UI."""
    chips = []
    if prefs.get("category"):
        chips.append({"kind": "category", "text": catalog.category_label(prefs["category"])})
    if prefs.get("brand"):
        chips.append({"kind": "brand", "text": prefs["brand"]})
    if prefs.get("budget_max") and prefs.get("budget_min"):
        chips.append({"kind": "budget", "text": f"${prefs['budget_min']:,.0f} – ${prefs['budget_max']:,.0f}"})
    elif prefs.get("budget_max"):
        chips.append({"kind": "budget", "text": f"Under ${prefs['budget_max']:,.0f}"})
    elif prefs.get("budget_min"):
        chips.append({"kind": "budget", "text": f"Over ${prefs['budget_min']:,.0f}"})
    if prefs.get("min_trust"):
        chips.append({"kind": "trust", "text": f"Trust ≥ {prefs['min_trust']}"})
    concepts = prefs.get("concepts") or []
    if concepts:
        chips.append({"kind": "keywords", "text": ", ".join(c.replace("-", " ") for c in concepts[:6])})
    if prefs.get("sort"):
        chips.append({"kind": "sort", "text": prefs["sort"].replace("_", " ")})
    return chips
