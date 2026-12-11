"""Trainable multinomial Naive Bayes classifier (pure Python).

No scikit-learn, no API keys: log-probabilities with Laplace smoothing,
softmax-normalized class probabilities, and per-token explanations.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .normalize import tokenize


class NaiveBayesClassifier:
    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha (Laplace smoothing) must be > 0")
        self.alpha = alpha
        self.classes_: list[str] = []
        self.class_doc_counts_: Counter[str] = Counter()
        self.class_token_counts_: dict[str, Counter[str]] = {}
        self.class_token_totals_: Counter[str] = Counter()
        self.vocabulary_: set[str] = set()
        self._fitted = False

    # -- training ------------------------------------------------------
    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayesClassifier":
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("cannot train on an empty dataset")
        self.class_doc_counts_ = Counter(labels)
        self.classes_ = sorted(self.class_doc_counts_)
        self.class_token_counts_ = {c: Counter() for c in self.classes_}
        self.class_token_totals_ = Counter()
        self.vocabulary_ = set()
        for text, label in zip(texts, labels):
            tokens = tokenize(text)
            self.class_token_counts_[label].update(tokens)
            self.class_token_totals_[label] += len(tokens)
            self.vocabulary_.update(tokens)
        if not self.vocabulary_:
            raise ValueError("training texts produced an empty vocabulary")
        self._fitted = True
        return self

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    # -- inference -----------------------------------------------------
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("classifier is not trained yet; call fit() first")

    def _log_prior(self, label: str) -> float:
        total_docs = sum(self.class_doc_counts_.values())
        return math.log(self.class_doc_counts_[label] / total_docs)

    def _log_token_prob(self, token: str, label: str) -> float:
        count = self.class_token_counts_[label].get(token, 0)
        denominator = self.class_token_totals_[label] + self.alpha * len(self.vocabulary_)
        return math.log((count + self.alpha) / denominator)

    def log_scores(self, text: str) -> dict[str, float]:
        self._check_fitted()
        tokens = [t for t in tokenize(text) if t in self.vocabulary_]
        counts = Counter(tokens)
        scores: dict[str, float] = {}
        for label in self.classes_:
            score = self._log_prior(label)
            for token, n in counts.items():
                score += n * self._log_token_prob(token, label)
            scores[label] = score
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        """Class probabilities via softmax over log scores (sum to 1)."""
        scores = self.log_scores(text)
        peak = max(scores.values())
        exps = {label: math.exp(score - peak) for label, score in scores.items()}
        total = sum(exps.values())
        return {label: value / total for label, value in exps.items()}

    def predict(self, text: str) -> str:
        probabilities = self.predict_proba(text)
        return max(probabilities, key=lambda label: probabilities[label])

    def top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        probabilities = self.predict_proba(text)
        ranked = sorted(probabilities.items(), key=lambda item: -item[1])
        return ranked[: max(1, min(k, len(ranked)))]

    def explain(self, text: str, top_n: int = 5) -> list[dict]:
        """Tokens that most pushed the prediction vs the runner-up class."""
        self._check_fitted()
        ranked = self.top_k(text, k=2)
        predicted = ranked[0][0]
        runner_up = ranked[1][0] if len(ranked) > 1 else predicted
        counts = Counter(t for t in tokenize(text) if t in self.vocabulary_)
        contributions = []
        for token, n in counts.items():
            weight = n * (
                self._log_token_prob(token, predicted)
                - self._log_token_prob(token, runner_up)
            )
            contributions.append({"token": token, "weight": round(weight, 4)})
        contributions.sort(key=lambda item: -item["weight"])
        return [c for c in contributions if c["weight"] > 0][:top_n]

    def summary(self) -> dict:
        self._check_fitted()
        return {
            "classes": list(self.classes_),
            "documents_per_class": dict(sorted(self.class_doc_counts_.items())),
            "vocabulary_size": len(self.vocabulary_),
            "alpha": self.alpha,
        }
