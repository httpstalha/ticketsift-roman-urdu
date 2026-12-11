"""Dataset loading and stratified train/test splitting."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from .routing import CATEGORIES


def load_tickets(path: str | Path) -> list[dict]:
    """Load a labeled CSV with ``text,category`` columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"text", "category"} <= set(reader.fieldnames):
            raise ValueError("dataset CSV must have text,category columns")
        for row in reader:
            text = (row.get("text") or "").strip()
            category = (row.get("category") or "").strip()
            if not text or not category:
                continue
            if category not in CATEGORIES:
                raise ValueError(f"unknown category in dataset: {category!r}")
            rows.append({"text": text, "category": category})
    if not rows:
        raise ValueError("dataset CSV contains no usable rows")
    return rows


def category_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["category"] for row in rows)
    return {category: counts.get(category, 0) for category in CATEGORIES}


def stratified_split(
    rows: list[dict], test_fraction: float = 0.2, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Deterministic per-category split so every class is tested."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    rng = random.Random(seed)
    train: list[dict] = []
    test: list[dict] = []
    for category in sorted(by_category):
        items = list(by_category[category])
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_fraction)) if len(items) > 1 else 0
        test.extend(items[:n_test])
        train.extend(items[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
