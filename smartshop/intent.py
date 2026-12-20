"""Product name matching and chat intent classification."""

import re

from .nlp import normalize, tokenize
from .preferences import CONCEPTS

SUFFIX_TOKENS = {"pro", "mini", "lite", "se", "one", "air", "open", "daily", "plus", "max", "ultra"}

NAME_PHRASE_BONUS = 4.0
BRAND_WEIGHT = 1.0
MODEL_WEIGHT = 2.0
SUFFIX_WEIGHT = 1.0
UNMATCHED_PENALTY = 0.35
MIN_MATCH_SCORE = 1.9

COMPARE_RE = re.compile(
    r"\b(?:vs\.?|versus|compare|comparison|compared to|compared with|against|which (?:one )?is better|difference between|head to head|or is)\b"
)
TRUST_RE = re.compile(
    r"\b(?:trust(?:ed|worthy)?|trust ?score|reliable|reliability|worth (?:buying|it|the money)|"
    r"should i buy|is (?:it|this|that|the [\w\s]+?) (?:any )?(?:good|safe|legit|reliable|worth)|"
    r"reviews? (?:say|about|on|for)|how (?:good|reliable) is|real reviews?|legit|scam|"
    r"what do (?:people|buyers|reviewers|owners) (?:say|think)|review analysis|green flags|red flags)\b"
)
GREETING_RE = re.compile(r"^(hi|hello|hey|yo|hii+|hiya|good (?:morning|afternoon|evening)|namaste|greetings|sup)\b")
THANKS_RE = re.compile(r"\b(thanks|thank you|thx|appreciate it|cheers|that helps|perfect, thanks)\b")
HELP_RE = re.compile(
    r"\b(what can you do|how do you work|what do you do|help me|^help$|what should i ask|"
    r"commands|capabilities|who are you|how can you help|what are you|features|examples?)\b"
)
MORE_RE = re.compile(
    r"\b(more options|show more|more choices|more like|anything else|another|others|other options|"
    r"alternatives|next ones|keep going|what else|more picks|see more|different ones|similar ones)\b"
)
REFINE_RE = re.compile(
    r"\b(cheaper|less expensive|more affordable|lower price|higher trust|better trust|more trusted|"
    r"only verified|verified only|trust score above|even cheaper|lower trust|best value|"
    r"show me cheaper|sort by|filter|refine|only |just the|with trust|higher rated|top rated)\b"
)
PRODUCT_INFO_RE = re.compile(
    r"\b(tell me about|what about|details?|specs?|specifications?|information|info|how much is|price of)\b"
)
RECOMMEND_CUES_RE = re.compile(
    r"\b(?:best|top|recommend\w*|suggest\w*|show|find|looking for|need|want|buy|shop\w*|options|picks|under|budget|cheap\w*|affordable|premium|gift|ideas?)\b"
    r"|\$\s?\d|\d+\s*(?:dollars|usd|bucks)"
)
ALT_RE = re.compile(r"\b(?:alternatives?|instead of|competitors?|similar to|other than)\b")
REVIEW_PHRASE_RE = re.compile(
    r"trust ?score|review analysis|red flags|green flags|reviews? (?:say|about|on|for)|what do (?:people|buyers|reviewers|owners) (?:say|think)"
)


def _name_token_variants(product):
    name = product.get("name", "")
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    tokens = set(tokenize(name)) | set(tokenize(split))
    brand_tokens = set(tokenize(product.get("brand", "")))
    return tokens, brand_tokens


def _token_weight(token, brand_tokens):
    if token in brand_tokens:
        return BRAND_WEIGHT
    if token in SUFFIX_TOKENS:
        return SUFFIX_WEIGHT
    return MODEL_WEIGHT


def match_products(message, catalog, limit=4):
    """Return [(product, score)] for products explicitly named in the message."""
    if not message:
        return []
    text = message.lower()
    msg_tokens = set(tokenize(message))
    msg_stems = {t for t in normalize(message, expand=False, keep_stopwords=True)}
    pool = msg_tokens | msg_stems

    scored = []
    for product in catalog.products:
        tokens, brand_tokens = _name_token_variants(product)
        if not tokens:
            continue
        matched = [t for t in tokens if t in pool]
        # require at least one distinctive (non-brand) name token
        if not any(t not in brand_tokens for t in matched):
            continue
        matched_weight = sum(_token_weight(t, brand_tokens) for t in matched)
        unmatched = [t for t in tokens if t not in matched]
        score = matched_weight - UNMATCHED_PENALTY * len(unmatched)
        if product["name"].lower() in text:
            score += NAME_PHRASE_BONUS
        if score >= MIN_MATCH_SCORE:
            scored.append((product, round(score, 3)))

    if not scored:
        return []
    scored.sort(key=lambda item: (-item[1], item[0]["name"]))
    top = scored[0][1]
    kept = [item for item in scored if item[1] >= top * 0.6][:limit]
    return kept


def best_product_match(message, catalog):
    matches = match_products(message, catalog, limit=3)
    return matches[0][0] if matches else None


def compare_targets(message, catalog):
    """Products named on each side of a comparison question."""
    parts = re.split(r"\b(?:vs\.?|versus|compared to|compared with|against)\b", message, flags=re.IGNORECASE)
    candidates = []
    if len(parts) >= 2:
        for part in parts:
            for product, _score in match_products(part, catalog, limit=2):
                if product["id"] not in [c["id"] for c in candidates]:
                    candidates.append(product)
    if len(candidates) < 2:
        cleaned = re.sub(r"\b(?:compare|comparison|which one is better|which is better|difference between|or is|and)\b", " ", message, flags=re.IGNORECASE)
        for product, _score in match_products(cleaned, catalog, limit=3):
            if product["id"] not in [c["id"] for c in candidates]:
                candidates.append(product)
    if len(candidates) < 2:
        for product, _score in match_products(message, catalog, limit=3):
            if product["id"] not in [c["id"] for c in candidates]:
                candidates.append(product)
    return candidates, len(parts) >= 2


def classify(message, prefs, product_matches, session_state):
    """Return one of: compare, trust, greeting, thanks, help, alternatives, more, refine, recommend, product, fallback."""
    text = (message or "").lower().strip()
    strong_request = bool(
        prefs.get("category")
        or prefs.get("budget_max") is not None
        or prefs.get("budget_min") is not None
        or prefs.get("around") is not None
        or prefs.get("min_trust")
    )
    has_constraints = strong_request or bool(prefs.get("brand") or prefs.get("concepts"))
    has_last = bool(session_state.get("last_result_ids"))
    compare_signal = bool(COMPARE_RE.search(text))
    trust_signal = bool(TRUST_RE.search(text))
    recommend_cues = bool(RECOMMEND_CUES_RE.search(text))

    if compare_signal and (len(product_matches) >= 2 or "vs" in text or "versus" in text or "compare" in text):
        return "compare"
    if compare_signal and has_last:
        return "compare"
    if trust_signal and product_matches:
        explicit_trust_q = re.search(
            r"\b(?:should i buy|worth (?:buying|it|the money)|trust(?:ed|worthy)?|trust ?score|reliab\w*|"
            r"legit|scam|any good|is (?:it|this|that|the [\w\s]+?) (?:any )?(?:good|safe|legit|reliable|worth))\b",
            text,
        )
        if explicit_trust_q or not recommend_cues:
            return "trust"
    if trust_signal and REVIEW_PHRASE_RE.search(text) and not recommend_cues and not strong_request:
        return "trust"
    if trust_signal and not strong_request and not recommend_cues:
        return "trust"
    if GREETING_RE.search(text) and not product_matches and not has_constraints:
        return "greeting"
    if THANKS_RE.search(text) and not product_matches and not has_constraints and not has_last:
        return "thanks"
    if HELP_RE.search(text) and not product_matches and not strong_request:
        return "help"
    if ALT_RE.search(text):
        if product_matches:
            return "alternatives"
        if has_last:
            return "more"
    if has_last and MORE_RE.search(text) and not product_matches:
        return "more"
    if product_matches and not recommend_cues and not strong_request:
        # a named product with no shopping cues: aspect/review question or plain product info
        name_l = (product_matches[0][0].get("name") or "").lower()
        aspect_concepts = [
            c for c in (prefs.get("concepts") or [])
            if not any(p in name_l for p in [c] + CONCEPTS.get(c, []))
        ]
        if trust_signal or aspect_concepts:
            return "trust"
        return "product"
    if has_constraints and REFINE_RE.search(text) and re.search(
        r"\b(cheaper|less expensive|more affordable|lower price|higher trust|better trust|more trusted|only verified|verified only|even cheaper|best value|sort by|filter)\b",
        text,
    ):
        # explicit constraints plus refine wording: treat as fresh recommendation with merged prefs
        return "recommend"
    if has_last and REFINE_RE.search(text) and not has_constraints and not product_matches:
        return "refine"
    if has_constraints or product_matches:
        return "recommend"
    return "fallback"
