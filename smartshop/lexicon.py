"""Small, dependency-free sentiment lexicon for review analysis and chat text.

It is intentionally compact and explainable: every score comes from weighted
opinion words, with simple negation and intensifier handling.
"""

import re

POSITIVE = {
    "good": 1.0, "great": 1.3, "excellent": 1.7, "amazing": 1.7, "awesome": 1.5,
    "love": 1.5, "loved": 1.4, "loving": 1.2, "perfect": 1.6, "best": 1.4,
    "fantastic": 1.6, "superb": 1.6, "impressive": 1.3, "impressed": 1.2,
    "happy": 1.0, "satisfied": 1.1, "solid": 0.8, "sturdy": 0.9,
    "comfortable": 1.1, "comfy": 1.0, "fast": 0.9, "quick": 0.8, "smooth": 0.9,
    "crisp": 0.9, "clear": 0.8, "reliable": 1.2, "worth": 1.0, "worthwhile": 1.1,
    "recommend": 1.3, "recommended": 1.2, "bright": 0.7, "sharp": 0.8,
    "quiet": 0.8, "lightweight": 0.8, "durable": 1.0, "accurate": 0.9,
    "helpful": 0.8, "nice": 0.8, "decent": 0.5, "flawless": 1.4, "premium": 0.9,
    "rich": 0.6, "punchy": 0.7, "snappy": 0.8, "affordable": 0.9, "enjoy": 1.2,
    "enjoyed": 1.2, "works": 0.6, "wonderful": 1.5, "brilliant": 1.4,
    "beautiful": 1.2, "beauty": 0.8, "pleased": 1.0, "surprised": 0.5,
    "value": 0.6, "trustworthy": 1.2, "loud": 0.3, "powerful": 0.9,
    "effective": 1.0, "convenient": 0.8, "versatile": 0.7, "stunning": 1.4,
}

NEGATIVE = {
    "bad": 1.2, "terrible": 1.7, "awful": 1.6, "horrible": 1.6, "worst": 1.6,
    "poor": 1.2, "disappointed": 1.4, "disappointing": 1.4, "hate": 1.4,
    "hated": 1.3, "broken": 1.5, "defective": 1.5, "failed": 1.3, "fails": 1.2,
    "stopped": 1.1, "slow": 0.9, "laggy": 1.1, "lag": 0.9, "buggy": 1.2,
    "unstable": 1.1, "crashes": 1.2, "crash": 1.0, "noisy": 0.9,
    "uncomfortable": 1.1, "heavy": 0.6, "flimsy": 1.1, "weak": 0.9,
    "overheats": 1.2, "overheating": 1.2, "drains": 1.0, "drain": 0.9,
    "dim": 0.7, "flickers": 0.9, "flickering": 0.9, "blurry": 1.0,
    "grainy": 0.8, "muffled": 0.9, "distorted": 1.0, "inaccurate": 1.2,
    "unreliable": 1.3, "waste": 1.3, "regret": 1.3, "returned": 1.2,
    "refund": 1.0, "useless": 1.5, "annoying": 1.0, "frustrating": 1.2,
    "cracked": 1.2, "worn": 0.8, "leaks": 1.0, "slippery": 0.8, "bulky": 0.7,
    "expensive": 0.5, "overpriced": 1.1, "mediocre": 0.8, "meh": 0.7,
    "issue": 0.7, "issues": 0.7, "problem": 0.8, "problems": 0.8,
    "complaint": 0.7, "scratch": 0.8, "scratched": 0.9, "scratches": 0.9,
    "clamp": 0.3, "stiff": 0.6, "died": 1.2, "dies": 1.1, "dead": 1.2,
}

NEGATORS = {
    "not", "no", "never", "hardly", "without", "nothing", "barely", "cannot",
    "cant", "can't", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "isnt", "isn't", "wasnt", "wasn't", "wont", "won't", "nor", "neither",
}

INTENSIFIERS = {
    "very": 1.3, "really": 1.25, "extremely": 1.5, "super": 1.3, "truly": 1.25,
    "absolutely": 1.4, "so": 1.15, "incredibly": 1.4, "totally": 1.3,
}

_TOKEN_RE = re.compile(r"[a-z']+")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")


def tokenize(text: str) -> list:
    return _TOKEN_RE.findall((text or "").lower())


def split_sentences(text: str) -> list:
    parts = [s.strip() for s in _SENTENCE_RE.findall(text or "") if s.strip()]
    return parts or ([text.strip()] if (text or "").strip() else [])


def score_text(text: str) -> dict:
    """Return raw sentiment, normalised polarity and a label for a piece of text."""
    tokens = tokenize(text)
    raw = 0.0
    hits = 0
    for idx, tok in enumerate(tokens):
        weight = POSITIVE.get(tok)
        if weight is None:
            neg = NEGATIVE.get(tok)
            weight = -neg if neg is not None else None
        if weight is None:
            continue
        hits += 1
        # look back up to 3 tokens for negation and intensifiers
        factor = 1.0
        flipped = False
        for back in range(1, 4):
            if idx - back < 0:
                break
            prev = tokens[idx - back]
            if prev in NEGATORS and not flipped:
                flipped = True
            elif prev in INTENSIFIERS:
                factor *= INTENSIFIERS[prev]
            elif prev in POSITIVE or prev in NEGATIVE:
                break
        if flipped:
            weight = -weight * 0.8
        raw += weight * factor
    polarity = 0.0
    if hits:
        # squash into [-1, 1]; more opinion words = more confident
        polarity = max(-1.0, min(1.0, raw / (2.2 + 0.35 * len(tokens) ** 0.5)))
    if raw >= 0.7:
        label = "positive"
    elif raw <= -0.6:
        label = "negative"
    else:
        label = "neutral"
    return {"raw": round(raw, 3), "polarity": round(polarity, 3), "label": label, "hits": hits}
