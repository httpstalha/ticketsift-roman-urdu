import pytest

from roman_urdu_ticket_classifier.classifier import NaiveBayesClassifier
from roman_urdu_ticket_classifier.routing import CATEGORIES


def small_model():
    return NaiveBayesClassifier().fit(
        ["order nahi aya parcel late hai",
         "parcel deliver nahi hua courier late",
         "payment kat gayi paisay deduct",
         "paisay kat gaye payment fail"],
        ["delivery_order", "delivery_order",
         "billing_payment", "billing_payment"],
    )


def test_fit_and_predict():
    model = small_model()
    assert model.predict("parcel nahi aya") == "delivery_order"
    assert model.predict("payment paisay kat") == "billing_payment"


def test_probabilities_sum_to_one(model):
    probs = model.predict_proba("mera order nahi aya")
    assert set(probs) == set(CATEGORIES)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_top_k_sorted_descending(model):
    ranked = model.top_k("refund chahiye paisay wapas", k=3)
    assert len(ranked) == 3
    assert ranked[0][1] >= ranked[1][1] >= ranked[2][1]
    assert ranked[0][0] == "refund_return"


def test_top_k_clamps_k(model):
    assert len(model.top_k("order nahi aya", k=99)) == len(CATEGORIES)
    assert len(model.top_k("order nahi aya", k=0)) == 1


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        NaiveBayesClassifier().predict("order")


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(["a"], ["x", "y"])


def test_fit_rejects_empty():
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit([], [])


def test_alpha_must_be_positive():
    with pytest.raises(ValueError):
        NaiveBayesClassifier(alpha=0)


def test_unknown_words_do_not_crash(model):
    probs = model.predict_proba("xyzzy foobar qwerty")
    assert sum(probs.values()) == pytest.approx(1.0)


def test_explain_returns_positive_keywords(model):
    keywords = model.explain("refund chahiye paisay wapas karo")
    assert keywords
    assert all(k["weight"] > 0 for k in keywords)
    assert any(k["token"] in {"refund", "wapas", "paisay"} for k in keywords)


def test_summary(model, rows):
    summary = model.summary()
    assert summary["classes"] == sorted(CATEGORIES)
    assert sum(summary["documents_per_class"].values()) == len(rows)
    assert summary["vocabulary_size"] > 100


@pytest.mark.parametrize("text,expected", [
    ("mera order abhi tak nahi aya 5 din ho gaye", "delivery_order"),
    ("payment deduct ho gayi lekin confirm nahi hua", "billing_payment"),
    ("OTP nahi aa raha login nahi ho raha", "account_login"),
    ("app crash ho jati hai website load nahi hoti", "technical_issue"),
    ("product wapas karna hai refund chahiye", "refund_return"),
    ("is watch ki price kya hai stock available hai", "product_inquiry"),
    ("teesri dafa hai manager se baat karao shikayat hai",
     "complaint_escalation"),
    ("shop ke timings kya hain address bata dein", "general"),
])
def test_realistic_messages(model, text, expected):
    assert model.predict(text) == expected
