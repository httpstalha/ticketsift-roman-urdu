import csv
import json

import pytest
from fastapi.testclient import TestClient

from roman_urdu_ticket_classifier.api import app
from roman_urdu_ticket_classifier.cli import main
from roman_urdu_ticket_classifier.service import (
    classify_batch,
    classify_ticket,
    evaluate,
)

client = TestClient(app)


def test_classify_ticket_full_shape():
    result = classify_ticket("mera order abhi tak nahi aya 5 din ho gaye")
    assert result["category"] == "delivery_order"
    assert 0 < result["confidence"] <= 1
    assert len(result["top_categories"]) == 3
    assert result["routing"]["team"] == "Logistics Team"
    assert result["suggested_reply"]["roman_urdu"]
    assert result["language"]["label"] == "roman_urdu"
    assert result["urgency"]["level"] in {"low", "medium", "high", "critical"}
    assert result["sentiment"]["label"] in {"positive", "neutral", "negative"}


def test_classify_empty_raises():
    with pytest.raises(ValueError):
        classify_ticket("   ")


def test_classify_batch():
    results = classify_batch(["order nahi aya", "refund chahiye paisay wapas"])
    assert [r["category"] for r in results] == ["delivery_order", "refund_return"]


def test_evaluate_metrics(rows):
    metrics = evaluate(rows)
    assert metrics["dataset_rows"] == len(rows)
    assert metrics["train_rows"] + metrics["test_rows"] == len(rows)
    assert 0.8 <= metrics["accuracy"] <= 1.0
    assert 0.8 <= metrics["macro_f1"] <= 1.0
    assert set(metrics["per_class"]) == set(metrics["confusion_matrix"])
    for stats in metrics["per_class"].values():
        assert 0.0 <= stats["precision"] <= 1.0
        assert 0.0 <= stats["recall"] <= 1.0
        assert 0.0 <= stats["f1"] <= 1.0


def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_categories():
    response = client.get("/categories")
    assert response.status_code == 200
    assert len(response.json()) == 8


def test_api_classify():
    response = client.post(
        "/classify",
        json={"text": "payment deduct ho gayi lekin confirm nahi hua"},
    )
    assert response.status_code == 200
    assert response.json()["category"] == "billing_payment"


def test_api_classify_blank_rejected():
    assert client.post("/classify", json={"text": "  "}).status_code == 422
    assert client.post("/classify", json={}).status_code == 422


def test_api_batch():
    response = client.post("/classify/batch", json={
        "texts": ["order nahi aya", "app crash ho rahi hai"]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["results"][0]["category"] == "delivery_order"


def test_api_batch_blank_rejected():
    response = client.post("/classify/batch", json={"texts": ["ok", " "]})
    assert response.status_code == 422


def test_api_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["accuracy"] > 0.8
    assert "confusion_matrix" in body


def test_cli_classify(capsys):
    assert main(["classify", "mera order nahi aya"]) == 0
    out = capsys.readouterr().out
    assert "delivery_order" in out
    assert "Logistics Team" in out


def test_cli_classify_json(capsys):
    assert main(["classify", "refund chahiye", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["category"] == "refund_return"


def test_cli_categories(capsys):
    assert main(["categories"]) == 0
    assert "billing_payment" in capsys.readouterr().out


def test_cli_train_and_eval(capsys):
    assert main(["train"]) == 0
    assert "vocabulary" in capsys.readouterr().out
    assert main(["eval"]) == 0
    assert "accuracy" in capsys.readouterr().out


def test_cli_batch_csv(tmp_path, capsys):
    source = tmp_path / "in.csv"
    source.write_text(
        "text\nmera order nahi aya\nrefund chahiye paisay wapas\n",
        encoding="utf-8")
    target = tmp_path / "out.csv"
    assert main(["batch", str(source), str(target)]) == 0
    with target.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["category"] for r in rows] == ["delivery_order", "refund_return"]
    assert all(r["team"] for r in rows)


def test_cli_batch_missing_input(tmp_path):
    assert main(["batch", str(tmp_path / "no.csv"),
                 str(tmp_path / "out.csv")]) == 1
