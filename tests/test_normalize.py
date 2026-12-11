import pytest

from roman_urdu_ticket_classifier.normalize import normalize_text, tokenize


@pytest.mark.parametrize("variant", ["nahi", "nhi", "nahin", "nai", "nae"])
def test_negation_variants_fold(variant):
    assert normalize_text(f"order {variant} aya") == "order nahi aya"


@pytest.mark.parametrize("variant", ["hai", "hy", "ha", "hain", "hen"])
def test_hai_variants_fold(variant):
    assert normalize_text(f"masla {variant}") == "masla hai"


@pytest.mark.parametrize("text,expected", [
    ("meri payment", "mera payment"),
    ("aapki team", "apka team"),
    ("parcel aaya", "parcel aya"),
    ("hogya hai", "ho gaya hai"),
    ("paise wapis karo", "paisay wapas karo"),
    ("boht jldi", "bohat jaldi"),
    ("kitni price", "kitna price"),
    ("ghalat address", "galat address"),
    ("thk hai", "theek hai"),
    ("mujhy batain", "mujhe batao"),
])
def test_variant_map(text, expected):
    assert normalize_text(text) == expected


def test_lowercase_and_punctuation():
    assert normalize_text("Mera ORDER nahi aya!!!") == "mera order nahi aya"


def test_emphatic_repeats_collapse():
    assert normalize_text("bohaaat achaaa") == "bohat acha"


def test_empty_text():
    assert normalize_text("") == ""
    assert tokenize("") == []


def test_tokenize_removes_stopwords_but_keeps_negation():
    tokens = tokenize("mera order abhi tak nahi aya hai")
    assert "nahi" in tokens
    assert "mera" not in tokens
    assert "hai" not in tokens


def test_tokenize_keeps_stopwords_when_asked():
    tokens = tokenize("mera order hai", remove_stopwords=False)
    assert "mera" in tokens and "hai" in tokens


def test_tokenize_drops_pure_numbers():
    assert tokenize("2500 rupay kat gaye") == ["rupay", "kat", "gaya"]


def test_tokenize_keeps_alphanumeric_codes():
    assert "cod" in tokenize("COD available hai")
