"""Lightweight text utilities: tokenising, stemming, phrase matching, synonyms."""

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "so", "to", "of",
    "in", "on", "at", "by", "for", "with", "without", "from", "as", "is", "are",
    "was", "were", "be", "been", "being", "am", "do", "does", "did", "have",
    "has", "had", "i", "me", "my", "mine", "we", "us", "our", "you", "your",
    "they", "them", "their", "it", "its", "this", "that", "these", "those",
    "there", "here", "what", "which", "who", "whom", "when", "where", "why",
    "how", "can", "could", "should", "would", "will", "shall", "may", "might",
    "must", "about", "into", "over", "under", "up", "down", "out", "off", "just",
    "very", "really", "any", "some", "all", "also", "too", "more", "most", "much",
    "please", "show", "find", "need", "want", "looking", "look", "like", "get",
    "give", "tell", "know", "thing", "things", "something", "recommend",
    "suggest", "suggestions", "option", "options", "choice", "choices",
}

# Query-side synonym expansion (maps a user word to catalog vocabulary).
SYNONYMS = {
    "notebook": ["laptop"],
    "notebooks": ["laptop"],
    "computer": ["laptop"],
    "pc": ["laptop"],
    "cans": ["headphone"],
    "headset": ["headphone"],
    "earphones": ["earbuds"],
    "earphone": ["earbuds"],
    "buds": ["earbuds"],
    "smartwatch": ["watch"],
    "smartwatches": ["watch"],
    "wearable": ["smartwatch"],
    "sneakers": ["shoes"],
    "trainers": ["shoes"],
    "footwear": ["shoes"],
    "vacuum": ["robot-vacuum", "cleaning"],
    "purifier": ["air-purifier"],
    "fryer": ["air-fryer"],
    "speaker": ["smart-speaker"],
    "cheap": ["budget", "affordable"],
    "cheapest": ["budget", "affordable"],
    "affordable": ["budget"],
    "inexpensive": ["budget"],
    "flagship": ["premium"],
    "luxury": ["premium"],
    "premium": ["flagship"],
    "cancelling": ["anc", "noise"],
    "cancellation": ["anc", "noise"],
    "photography": ["camera", "photo"],
    "photos": ["camera"],
    "selfie": ["camera"],
    "workout": ["fitness", "sport"],
    "gym": ["fitness", "sport"],
    "jogging": ["running"],
    "hike": ["hiking", "trail"],
    "trail": ["hiking"],
    "waterproof": ["water-resistant", "waterproof"],
    "commute": ["travel", "portable"],
    "college": ["student"],
    "university": ["student"],
    "school": ["student"],
    "work": ["office"],
    "coffee": ["coffee", "kitchen"],
    "cooking": ["kitchen", "cooking"],
    "silent": ["quiet"],
    "music": ["sound", "music"],
    "bass": ["sound"],
    "audio": ["sound"],
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PHRASE_CACHE = {}


def tokenize(text):
    return _TOKEN_RE.findall((text or "").lower())


def stem(token):
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize(text, expand=False, keep_stopwords=False):
    """Tokenise + stem; optionally expand synonyms and drop stopwords (for queries)."""
    tokens = []
    for raw in tokenize(text):
        if not keep_stopwords and raw in STOPWORDS:
            continue
        tok = stem(raw)
        tokens.append(tok)
        if expand and raw in SYNONYMS:
            for extra in SYNONYMS[raw]:
                for part in extra.replace("-", " ").split():
                    tokens.append(stem(part))
    return tokens


def _phrase_regex(phrase):
    regex = _PHRASE_CACHE.get(phrase)
    if regex is None:
        pattern = r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])"
        regex = re.compile(pattern)
        _PHRASE_CACHE[phrase] = regex
    return regex


def contains_phrase(text, phrase):
    return bool(_phrase_regex(phrase).search((text or "").lower()))


def find_phrase(text, phrase):
    match = _phrase_regex(phrase).search((text or "").lower())
    return match.start() if match else -1


def title_case_word(word):
    return word[:1].upper() + word[1:] if word else word
