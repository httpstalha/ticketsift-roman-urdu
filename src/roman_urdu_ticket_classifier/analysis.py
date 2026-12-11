"""Rule-based urgency, sentiment and language detection.

These run alongside the Naive Bayes category prediction: a ticket can
be a routine delivery question or a critical, angry escalation, and
staff need that signal before they even open the message.
"""

from __future__ import annotations

from .normalize import normalize_text, tokenize

# (phrase, points, reason) - matched on normalized text.
URGENCY_RULES: list[tuple[str, int, str]] = [
    ("consumer court", 5, "mentions consumer court / legal action"),
    ("legal action", 5, "threatens legal action"),
    ("police", 5, "mentions police"),
    ("fraud", 4, "accuses fraud"),
    ("dhoka", 4, "accuses fraud (dhoka)"),
    ("scam", 4, "calls it a scam"),
    ("third time", 4, "third time contacting"),
    ("teesri dafa", 4, "third time contacting (teesri dafa)"),
    ("bar bar", 3, "repeatedly contacting (bar bar)"),
    ("again and again", 3, "repeatedly contacting"),
    ("urgent", 3, "says urgent"),
    ("foran", 3, "wants immediate action (foran)"),
    ("fori", 3, "wants immediate action (fori)"),
    ("immediately", 3, "wants immediate action"),
    ("asap", 3, "says ASAP"),
    ("jaldi", 2, "asks to hurry (jaldi)"),
    ("paisay wapas", 3, "demands money back (paisay wapas)"),
    ("refund", 2, "asks for a refund"),
    ("gussa", 2, "expresses anger (gussa)"),
    ("angry", 2, "expresses anger"),
    ("tang aa gaya", 2, "fed up (tang aa gaya)"),
    ("fed up", 2, "fed up"),
    ("bohat din", 2, "waiting many days (bohat din)"),
    ("hafta ho gaya", 2, "waiting a week (hafta ho gaya)"),
    ("still waiting", 2, "still waiting"),
    ("koi jawab nahi", 3, "no reply received (koi jawab nahi)"),
    ("no response", 3, "no response received"),
    ("shikayat", 2, "formal complaint (shikayat)"),
    ("complaint", 2, "formal complaint"),
    ("manager", 2, "asks for a manager"),
    ("supervisor", 2, "asks for a supervisor"),
    ("aaj hi", 2, "wants it today (aaj hi)"),
    ("today itself", 2, "wants it today"),
]

POSITIVE_WORDS = {
    "shukriya", "acha", "achha", "behtareen", "zabardast", "khush",
    "satisfied", "happy", "great", "excellent", "good", "nice",
    "pasand", "umda", "best", "love", "perfect",
}
NEGATIVE_WORDS = {
    "kharab", "gussa", "naraz", "bura", "bekar", "dhoka", "fraud",
    "scam", "tang", "pareshan", "mayus", "ghatiya", "worst", "bad",
    "angry", "disappointed", "frustrated", "useless", "terrible",
    "galat", "shikayat",
}

ROMAN_URDU_MARKERS = {
    "mera", "nahi", "hai", "kya", "kyun", "kaise", "kab", "kitna",
    "chahiye", "karo", "batao", "gaya", "aya", "mila", "paisay",
    "wapas", "jaldi", "bohat", "abhi", "kal", "aj", "bhi", "aur",
    "lekin", "phir", "pehle", "dobara", "theek", "masla", "shukriya",
    "mujhe", "apka", "raha", "ho", "kar", "diya", "liya", "bheja",
    "ghar", "din", "hafta", "mahina", "saal", "waqt", "log",
}
ENGLISH_MARKERS = {
    "the", "please", "my", "order", "payment", "account", "delivery",
    "refund", "price", "product", "service", "issue", "problem",
    "when", "where", "how", "why", "what", "want", "need", "still",
    "waiting", "received", "charged", "login", "password", "thanks",
    "hello", "team", "support", "customer", "amount", "bank",
}


def detect_urgency(text: str) -> dict:
    """Score urgency from keyword rules -> low/medium/high/critical."""
    normalized = f" {normalize_text(text)} "
    score = 0
    reasons: list[str] = []
    for phrase, points, reason in URGENCY_RULES:
        if f" {phrase} " in normalized or phrase in normalized:
            score += points
            reasons.append(reason)
    # Shouting / repeated punctuation is a weak anger signal.
    if text.count("!") >= 3:
        score += 1
        reasons.append("repeated exclamation marks")
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        score += 1
        reasons.append("message written in capital letters")
    if score >= 7:
        level = "critical"
    elif score >= 4:
        level = "high"
    elif score >= 2:
        level = "medium"
    else:
        level = "low"
    return {"level": level, "score": score, "reasons": reasons}


def detect_sentiment(text: str) -> dict:
    tokens = set(tokenize(text, remove_stopwords=False))
    positive = sorted(tokens & POSITIVE_WORDS)
    negative = sorted(tokens & NEGATIVE_WORDS)
    if len(negative) > len(positive):
        label = "negative"
    elif len(positive) > len(negative):
        label = "positive"
    else:
        label = "neutral"
    return {
        "label": label,
        "positive_words": positive,
        "negative_words": negative,
    }


def detect_language(text: str) -> dict:
    """roman_urdu / english / mixed from marker-word counts."""
    tokens = normalize_text(text).split()
    urdu_hits = sum(1 for t in tokens if t in ROMAN_URDU_MARKERS)
    english_hits = sum(1 for t in tokens if t in ENGLISH_MARKERS)
    total = urdu_hits + english_hits
    if total == 0:
        return {"label": "english", "roman_urdu_ratio": 0.0,
                "roman_urdu_markers": 0, "english_markers": 0}
    ratio = urdu_hits / total
    if ratio >= 0.65:
        label = "roman_urdu"
    elif ratio <= 0.35:
        label = "english"
    else:
        label = "mixed"
    return {
        "label": label,
        "roman_urdu_ratio": round(ratio, 3),
        "roman_urdu_markers": urdu_hits,
        "english_markers": english_hits,
    }
