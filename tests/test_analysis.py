import pytest

from roman_urdu_ticket_classifier.analysis import (
    detect_language,
    detect_sentiment,
    detect_urgency,
)


@pytest.mark.parametrize("text,level", [
    ("shop ke timings kya hain", "low"),
    ("jaldi jawab dein order ka", "medium"),
    ("urgent hai foran jawab do", "high"),
    ("consumer court jaonga legal action loonga", "critical"),
    ("yeh teesri dafa hai koi jawab nahi de raha", "critical"),
    ("paisay wapas karo refund chahiye", "high"),
])
def test_urgency_levels(text, level):
    assert detect_urgency(text)["level"] == level


def test_urgency_reasons_given():
    result = detect_urgency("urgent hai jaldi karo")
    assert result["score"] > 0
    assert result["reasons"]


def test_urgency_shouting_adds_score():
    calm = detect_urgency("mera order nahi aya")
    loud = detect_urgency("MERA ORDER NAHI AYA!!!")
    assert loud["score"] > calm["score"]


@pytest.mark.parametrize("text,label", [
    ("bohat shukriya service achi lagi khush hoon", "positive"),
    ("bohat kharab service hai gussa aa raha hai", "negative"),
    ("order ka status bata dein", "neutral"),
    ("thank you great service", "positive"),
    ("this is the worst and useless service", "negative"),
])
def test_sentiment(text, label):
    assert detect_sentiment(text)["label"] == label


def test_sentiment_lists_words():
    result = detect_sentiment("kharab aur bekar cheez hai")
    assert "kharab" in result["negative_words"]


@pytest.mark.parametrize("text,label", [
    ("mera order abhi tak nahi aya kab milega", "roman_urdu"),
    ("please tell me when my order will be delivered", "english"),
    ("mera payment deduct ho gaya but order confirm nahi hua please check",
     "mixed"),
])
def test_language(text, label):
    assert detect_language(text)["label"] == label


def test_language_ratio_bounds():
    result = detect_language("mera order nahi aya")
    assert 0.0 <= result["roman_urdu_ratio"] <= 1.0
    assert result["roman_urdu_markers"] > 0
