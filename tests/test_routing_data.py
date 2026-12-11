import pytest

from roman_urdu_ticket_classifier.data import (
    category_counts,
    load_tickets,
    stratified_split,
)
from roman_urdu_ticket_classifier.routing import (
    CATEGORIES,
    REPLY_TEMPLATES,
    route,
    suggested_reply,
)


@pytest.mark.parametrize("category,team", [
    ("billing_payment", "Payments Team"),
    ("delivery_order", "Logistics Team"),
    ("technical_issue", "Technical Support"),
    ("account_login", "Account Support"),
    ("refund_return", "Returns Team"),
    ("product_inquiry", "Sales Team"),
    ("complaint_escalation", "Escalations Team"),
    ("general", "General Support"),
])
def test_routing_teams(category, team):
    assert route(category)["team"] == team


def test_critical_escalates_any_category():
    result = route("product_inquiry", "critical")
    assert result["team"] == "Escalations Team"
    assert result["sla_hours"] == 1


def test_high_urgency_shortens_sla():
    assert route("refund_return", "high")["sla_hours"] <= 2


def test_unknown_category_falls_back_to_general():
    assert route("nonsense")["team"] == "General Support"


@pytest.mark.parametrize("category", CATEGORIES)
def test_every_category_has_bilingual_reply(category):
    reply = suggested_reply(category)
    assert reply["roman_urdu"]
    assert reply["english"]
    assert set(REPLY_TEMPLATES) == set(CATEGORIES)


def test_dataset_size_and_balance(rows):
    assert len(rows) >= 240
    counts = category_counts(rows)
    assert set(counts) == set(CATEGORIES)
    assert all(count >= 30 for count in counts.values())
    assert max(counts.values()) - min(counts.values()) <= 2


def test_dataset_rows_valid(rows):
    assert all(row["text"].strip() for row in rows)
    assert all(row["category"] in CATEGORIES for row in rows)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tickets(tmp_path / "nope.csv")


def test_load_bad_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar\nhello,world\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_tickets(path)


def test_load_unknown_category(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("text,category\nhello,unknown_cat\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_tickets(path)


def test_stratified_split_covers_all_categories(rows):
    train, test = stratified_split(rows, 0.2, seed=42)
    assert len(train) + len(test) == len(rows)
    assert {r["category"] for r in test} == set(CATEGORIES)
    assert {r["category"] for r in train} == set(CATEGORIES)


def test_stratified_split_deterministic(rows):
    first = stratified_split(rows, 0.2, seed=7)
    second = stratified_split(rows, 0.2, seed=7)
    assert first == second


def test_stratified_split_rejects_bad_fraction(rows):
    with pytest.raises(ValueError):
        stratified_split(rows, 1.5)
