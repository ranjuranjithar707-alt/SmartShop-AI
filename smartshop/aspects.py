"""Review aspect definitions used for review analysis.

Each category has a small set of aspects that shoppers actually care about.
An aspect carries a display label and keyword phrases that are matched inside
review sentences so we can compute per-aspect sentiment.
"""

ASPECTS = {
    "phones": {
        "battery": {"label": "Battery life", "keywords": ["battery", "charge", "charging", "runtime", "mah", "power"]},
        "camera": {"label": "Camera", "keywords": ["camera", "photo", "photos", "video", "zoom", "selfie", "lens"]},
        "display": {"label": "Display", "keywords": ["display", "screen", "oled", "amoled", "refresh rate", "brightness"]},
        "performance": {"label": "Performance", "keywords": ["performance", "speed", "fast", "processor", "chip", "gaming", "lag"]},
        "value": {"label": "Value for money", "keywords": ["price", "value", "worth", "money", "expensive", "overpriced", "pricey"]},
    },
    "laptops": {
        "performance": {"label": "Performance", "keywords": ["performance", "speed", "processor", "cpu", "gpu", "multitasking", "rendering"]},
        "battery": {"label": "Battery life", "keywords": ["battery", "charge", "charging", "runtime", "hours"]},
        "display": {"label": "Display", "keywords": ["display", "screen", "oled", "panel", "brightness", "colours", "colors"]},
        "keyboard": {"label": "Keyboard & build", "keywords": ["keyboard", "keys", "trackpad", "build", "hinge", "chassis"]},
        "value": {"label": "Value for money", "keywords": ["price", "value", "worth", "money", "expensive", "overpriced"]},
    },
    "headphones": {
        "sound": {"label": "Sound quality", "keywords": ["sound", "bass", "audio", "mids", "treble", "clarity", "muffled", "distorted"]},
        "comfort": {"label": "Comfort & fit", "keywords": ["comfort", "comfortable", "fit", "ear", "ears", "headband", "clamp"]},
        "battery": {"label": "Battery life", "keywords": ["battery", "charge", "charging", "runtime", "hours"]},
        "noise": {"label": "Noise cancelling", "keywords": ["noise", "cancelling", "cancellation", "anc", "isolation", "blocking"]},
        "value": {"label": "Value for money", "keywords": ["price", "value", "worth", "money", "expensive", "overpriced"]},
    },
    "smartwatches": {
        "battery": {"label": "Battery life", "keywords": ["battery", "charge", "charging", "days"]},
        "accuracy": {"label": "Health accuracy", "keywords": ["heart rate", "gps", "accuracy", "inaccurate", "sleep", "steps", "sensor"]},
        "display": {"label": "Display", "keywords": ["display", "screen", "brightness", "always-on"]},
        "comfort": {"label": "Comfort & design", "keywords": ["comfort", "strap", "band", "fit", "light", "bulky", "design"]},
        "value": {"label": "Value for money", "keywords": ["price", "value", "worth", "money", "expensive", "overpriced"]},
    },
    "shoes": {
        "comfort": {"label": "Comfort", "keywords": ["comfort", "comfortable", "cushioning", "cushion", "soft", "insole"]},
        "fit": {"label": "Fit & sizing", "keywords": ["fit", "size", "sizing", "width", "toe box", "narrow", "tight"]},
        "durability": {"label": "Durability", "keywords": ["durable", "durability", "outsole", "wear", "worn", "cracked", "sole", "glue"]},
        "grip": {"label": "Grip & traction", "keywords": ["grip", "traction", "slippery", "wet", "surface", "trail"]},
        "value": {"label": "Value for money", "keywords": ["price", "value", "worth", "money", "expensive", "overpriced"]},
    },
    "home": {
        "performance": {"label": "Performance", "keywords": ["performance", "powerful", "suction", "cleaning", "works", "effective", "weak"]},
        "noise": {"label": "Noise", "keywords": ["noise", "noisy", "quiet", "loud", "sound"]},
        "app": {"label": "App & smart features", "keywords": ["app", "schedule", "alexa", "google", "wifi", "connect", "buggy", "firmware"]},
        "build": {"label": "Build & design", "keywords": ["build", "plastic", "quality", "flimsy", "design", "sturdy", "dustbin"]},
        "value": {"label": "Value for money", "keywords": ["price", "value", "worth", "money", "expensive", "overpriced"]},
    },
}


def aspects_for(category: str) -> dict:
    """Return the aspect definition map for a category (empty dict if unknown)."""
    return ASPECTS.get(category, {})


def label_for(category: str, aspect: str) -> str:
    return ASPECTS.get(category, {}).get(aspect, {}).get("label", aspect.replace("_", " ").title())
