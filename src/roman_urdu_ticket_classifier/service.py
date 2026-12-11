"""Orchestration: train once on the bundled dataset, classify tickets,
and compute held-out evaluation metrics."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from .analysis import detect_language, detect_sentiment, detect_urgency
from .classifier import NaiveBayesClassifier
from .config import Settings, load_settings
from .data import category_counts, load_tickets, stratified_split
from .routing import CATEGORIES, CATEGORY_INFO, route, suggested_reply


def train_classifier(rows: list[dict], alpha: float = 1.0) -> NaiveBayesClassifier:
    return NaiveBayesClassifier(alpha=alpha).fit(
        [row["text"] for row in rows], [row["category"] for row in rows]
    )


@lru_cache(maxsize=1)
def _default_model() -> tuple[NaiveBayesClassifier, tuple[dict, ...]]:
    settings = load_settings()
    rows = load_tickets(settings.dataset_path)
    return train_classifier(rows, alpha=settings.laplace_alpha), tuple(rows)


def get_default_classifier() -> NaiveBayesClassifier:
    return _default_model()[0]


def classify_ticket(text: str, classifier: NaiveBayesClassifier | None = None) -> dict:
    """Full triage result for one support message."""
    if text is None or not str(text).strip():
        raise ValueError("ticket text must not be empty")
    model = classifier or get_default_classifier()
    ranked = model.top_k(text, k=3)
    category, confidence = ranked[0]
    urgency = detect_urgency(text)
    return {
        "text": text,
        "category": category,
        "category_label": CATEGORY_INFO[category]["label"],
        "confidence": round(confidence, 4),
        "top_categories": [
            {"category": label, "probability": round(prob, 4)}
            for label, prob in ranked
        ],
        "urgency": urgency,
        "sentiment": detect_sentiment(text),
        "language": detect_language(text),
        "routing": route(category, urgency["level"]),
        "suggested_reply": suggested_reply(category),
        "explanation_keywords": model.explain(text),
    }


def classify_batch(texts: list[str],
                   classifier: NaiveBayesClassifier | None = None) -> list[dict]:
    return [classify_ticket(text, classifier) for text in texts]


def evaluate(rows: list[dict] | None = None,
             settings: Settings | None = None) -> dict:
    """Stratified held-out evaluation: accuracy, per-class P/R/F1,
    macro F1 and a confusion matrix."""
    settings = settings or load_settings()
    if rows is None:
        rows = load_tickets(settings.dataset_path)
    train, test = stratified_split(rows, settings.test_fraction, settings.random_seed)
    model = train_classifier(train, alpha=settings.laplace_alpha)

    confusion: dict[str, Counter[str]] = {c: Counter() for c in CATEGORIES}
    correct = 0
    for row in test:
        predicted = model.predict(row["text"])
        confusion[row["category"]][predicted] += 1
        correct += int(predicted == row["category"])

    per_class: dict[str, dict] = {}
    for category in CATEGORIES:
        tp = confusion[category][category]
        fp = sum(confusion[other][category] for other in CATEGORIES if other != category)
        fn = sum(confusion[category][other] for other in CATEGORIES if other != category)
        support = sum(confusion[category].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[category] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class)
    return {
        "dataset_rows": len(rows),
        "train_rows": len(train),
        "test_rows": len(test),
        "accuracy": round(correct / len(test), 4) if test else 0.0,
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            actual: {predicted: confusion[actual].get(predicted, 0)
                     for predicted in CATEGORIES}
            for actual in CATEGORIES
        },
        "category_counts": category_counts(rows),
        "note": "Held-out split of the bundled SYNTHETIC dataset; "
                "real-world accuracy depends on training on real tickets.",
    }


@lru_cache(maxsize=1)
def cached_metrics() -> dict:
    return evaluate()
