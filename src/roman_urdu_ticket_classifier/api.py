"""FastAPI application.

Run locally:
    PYTHONPATH=src uvicorn roman_urdu_ticket_classifier.api:app --reload

Offline Naive Bayes triage for Roman Urdu + English support tickets.
The bundled training data is synthetic; retrain on real tickets
(TICKETS_CSV) before production use.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from . import __version__
from .routing import CATEGORIES, CATEGORY_INFO
from .schemas import BatchClassifyRequest, ClassifyRequest
from .service import cached_metrics, classify_batch, classify_ticket

app = FastAPI(
    title="AI Roman Urdu Support Ticket Classifier",
    description=(
        "Offline triage for Pakistani support inboxes: category, "
        "confidence, urgency, sentiment, language, team routing and a "
        "suggested first reply for Roman Urdu + English messages. "
        "Pure-Python Naive Bayes, no API keys."
    ),
    version=__version__,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "data": "bundled synthetic dataset"}


@app.get("/categories")
def categories() -> list[dict]:
    return [{"category": c, **CATEGORY_INFO[c]} for c in CATEGORIES]


@app.post("/classify")
def classify(request: ClassifyRequest) -> dict:
    try:
        return classify_ticket(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/classify/batch")
def classify_batch_endpoint(request: BatchClassifyRequest) -> dict:
    try:
        results = classify_batch(request.texts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"count": len(results), "results": results}


@app.get("/metrics")
def metrics() -> dict:
    return cached_metrics()
