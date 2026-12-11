"""Roman Urdu text normalization and tokenization.

Roman Urdu has no standard spelling: the same word appears as
``nahi / nhi / nahin``, ``hai / hy / ha``, ``aya / aaya`` and so on.
We fold those variants to one canonical form before classification so
the Naive Bayes model does not waste probability mass on spellings.
"""

from __future__ import annotations

import re
import unicodedata

# Variant -> canonical form. Keys are matched as whole tokens.
VARIANT_MAP: dict[str, str] = {
    # negation
    "nhi": "nahi", "nahin": "nahi", "nae": "nahi", "nai": "nahi",
    "nah": "nahi", "nhe": "nahi",
    # hai / hain / tha family
    "hy": "hai", "ha": "hai", "he": "hai", "hain": "hai", "hen": "hai",
    "tha": "tha", "thi": "tha", "thay": "tha", "thy": "tha",
    # pronouns / possessives
    "meri": "mera", "mere": "mera", "mujhy": "mujhe", "mujhay": "mujhe",
    "mjhe": "mujhe", "apki": "apka", "apke": "apka", "aapka": "apka",
    "aapki": "apka", "aap": "ap", "hamara": "hamara", "hmara": "hamara",
    "uska": "uska", "uski": "uska", "unka": "unka", "unki": "unka",
    # common verbs
    "aaya": "aya", "aayi": "aya", "aaye": "aya", "agaya": "gaya",
    "gaye": "gaya", "gayi": "gaya", "hua": "hua", "hui": "hua",
    "hue": "hua", "huwa": "hua",
    "aa": "aya", "hogya": "ho gaya", "hogaya": "ho gaya",
    "hogayi": "ho gaya", "hogai": "ho gaya", "kr": "kar", "kro": "karo",
    "karen": "karo", "karain": "karo", "ker": "kar", "kerna": "karna",
    "chahiye": "chahiye", "chaheye": "chahiye", "chahye": "chahiye",
    "bta": "bata", "btain": "batao", "batain": "batao", "btayen": "batao",
    "milaa": "mila", "mili": "mila", "milega": "milega", "milegi": "milega",
    "bheja": "bheja", "bheji": "bheja", "bhja": "bheja",
    "raha": "raha", "rahi": "raha", "rha": "raha", "rhi": "raha",
    "diya": "diya", "di": "diya", "diye": "diya",
    "liya": "liya", "li": "liya",
    # question / time words
    "kab": "kab", "kb": "kab", "kyun": "kyun", "kiun": "kyun", "q": "kyun",
    "kese": "kaise", "kesy": "kaise", "kaisay": "kaise",
    "kitna": "kitna", "kitni": "kitna", "kitne": "kitna", "ktna": "kitna",
    "abhi": "abhi", "abi": "abhi", "abh": "abhi",
    "kal": "kal", "aaj": "aj", "aj": "aj",
    "jaldi": "jaldi", "jldi": "jaldi",
    "bohat": "bohat", "boht": "bohat", "bht": "bohat", "bahut": "bohat",
    # money / order words
    "paisay": "paisay", "paise": "paisay", "pesay": "paisay",
    "pese": "paisay", "rupay": "rupay", "rupees": "rupay", "rs": "rupay",
    "wapas": "wapas", "wapis": "wapas", "wapsi": "wapas",
    "order": "order", "oders": "order", "oderss": "order",
    # politeness / misc
    "shukriya": "shukriya", "shukria": "shukriya", "thanks": "shukriya",
    "thank": "shukriya", "meharbani": "shukriya",
    "masla": "masla", "masala": "masla", "issue": "masla",
    "problem": "masla", "pareshani": "masla",
    "theek": "theek", "thk": "theek", "thik": "theek",
    "galat": "galat", "ghalat": "galat",
    "kharab": "kharab", "khrab": "kharab",
    "band": "band", "bund": "band",
    "dobara": "dobara", "dubara": "dobara",
    "pehle": "pehle", "pehly": "pehle", "pahle": "pehle",
    "phir": "phir", "fir": "phir",
    "bhi": "bhi", "be": "bhi",
    "aur": "aur", "or": "aur",
    "lekin": "lekin", "lakin": "lekin", "magar": "lekin", "but": "lekin",
    "sir": "sir", "bhai": "bhai", "bhaii": "bhai",
}

# Tokens dropped before classification (they carry little category signal).
# Negation "nahi" is deliberately NOT a stopword: "order aya" vs
# "order nahi aya" mean opposite things.
STOPWORDS: frozenset[str] = frozenset({
    "hai", "tha", "the", "a", "an", "is", "are", "was", "were", "to",
    "of", "in", "on", "for", "and", "or", "my", "i", "me", "we", "you",
    "ap", "mera", "apka", "uska", "unka", "hamara", "yeh", "ye", "woh",
    "wo", "is", "us", "ko", "ka", "ki", "ke", "se", "mein", "main",
    "par", "per", "bhi", "aur", "sir", "bhai", "please", "plz",
    "assalamualaikum", "assalam", "alaikum", "hello", "hi", "dear",
    "team", "janab", "mujhe", "hum", "aap",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")


def normalize_text(text: str) -> str:
    """Lowercase, strip accents/punctuation, fold spelling variants."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    # Collapse emphatic repeats: "bohaaat" -> "bohat", "pleaseee" -> "please".
    text = _REPEAT_RE.sub(r"\1", text)
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text):
        canonical = VARIANT_MAP.get(token, token)
        tokens.extend(canonical.split())
    return " ".join(tokens)


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Normalized tokens, optionally without stopwords / pure numbers."""
    tokens = normalize_text(text).split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    # Pure numbers (amounts, order ids) are weak category signals and
    # explode the vocabulary; keep alphanumeric codes like "cod".
    return [t for t in tokens if not t.isdigit()]
