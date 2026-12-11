# TicketSift — Roman Urdu Support Ticket Classifier

[![CI](https://github.com/httpstalha/ticketsift-roman-urdu/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/ticketsift-roman-urdu/actions/workflows/ci.yml)

Offline triage for Pakistani customer-support inboxes. Customers write
in Roman Urdu mixed with English — *"mera order abhi tak nahi aya"*,
*"payment deduct ho gayi lekin confirm nahi hua"* — and staff read and
route every message by hand. This project classifies each ticket into
one of 8 categories, detects urgency, sentiment and language, routes
it to the right team with an SLA, and suggests a first reply in Roman
Urdu and English. It is a trainable, pure-Python multinomial Naive
Bayes model: no API keys, no heavy ML dependencies, runs anywhere.

## Table of Contents

- [The Problem](#the-problem)
- [Features](#features)
- [Categories and Routing](#categories-and-routing)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [API](#api)
- [CLI](#cli)
- [Dataset](#dataset)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Author](#author)
- [License](#license)

## The Problem

Small e-commerce sellers, SaaS teams and service businesses in
Pakistan receive support on WhatsApp, Instagram and email, mostly in
Roman Urdu. Roman Urdu has no standard spelling — `nahi / nhi / nahin`,
`hai / hy`, `aya / aaya` — so keyword filters break, and English-only
helpdesk auto-tagging misroutes tickets. A refund request sitting in
the delivery queue, or an angry third-time customer treated as a
routine inquiry, costs money and reputation. This classifier folds
spelling variants to canonical forms, then applies a transparent
Naive Bayes model plus rule-based urgency detection so every message
lands with the right team, at the right priority, with a ready first
reply.

## Features

| Feature | Detail |
|---|---|
| Roman Urdu normalization | 100+ spelling variants folded (`nhi→nahi`, `hy→hai`, `hogya→ho gaya`, `paise→paisay`), emphatic repeats collapsed, negation kept |
| Trainable classifier | Multinomial Naive Bayes in pure Python: log-probabilities, Laplace smoothing, softmax probabilities |
| 8 ticket categories | Billing, delivery, technical, account, refund, product inquiry, complaint/escalation, general |
| Confidence + top-3 | Ranked categories with probabilities for every ticket |
| Keyword explanation | Tokens that most pushed the prediction vs the runner-up class |
| Urgency detection | Rule-based low/medium/high/critical with human-readable reasons (legal threats, third contact, `paisay wapas`, shouting) |
| Sentiment | Positive/neutral/negative from a Roman Urdu + English lexicon |
| Language detection | `roman_urdu` / `english` / `mixed` from marker-word ratios |
| Team routing + SLA | Category → team; critical tickets auto-escalate with a 1-hour SLA |
| Suggested replies | First-reply template per category in Roman Urdu and English |
| Batch mode | CSV in → classified CSV out via CLI, or `POST /classify/batch` |
| Three interfaces | FastAPI REST API, Streamlit UI, argparse CLI with `--json` |
| Honest evaluation | Stratified held-out split, per-class precision/recall/F1, confusion matrix |

## Categories and Routing

| Category | Team | SLA |
|---|---|---|
| `billing_payment` | Payments Team | 4h |
| `delivery_order` | Logistics Team | 4h |
| `technical_issue` | Technical Support | 8h |
| `account_login` | Account Support | 4h |
| `refund_return` | Returns Team | 24h |
| `product_inquiry` | Sales Team | 12h |
| `complaint_escalation` | Escalations Team | 2h |
| `general` | General Support | 24h |

Critical-urgency tickets are routed to the Escalations Team with a
1-hour SLA regardless of category.

## Architecture

```mermaid
flowchart LR
    A["Customer message<br/>Roman Urdu + English"] --> B["Normalization<br/>spelling variants folded"]
    B --> C["Naive Bayes classifier<br/>8 categories + probabilities"]
    B --> D["Rule analysis<br/>urgency, sentiment, language"]
    C --> E["Routing + SLA<br/>suggested first reply"]
    D --> E
    E --> F["API / CLI / Streamlit UI"]
    G["Labeled CSV dataset<br/>data/tickets.csv"] --> C
```

## Quickstart

```bash
git clone https://github.com/httpstalha/ticketsift-roman-urdu.git
cd ticketsift-roman-urdu
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q            # 108 tests
python eval/run_eval.py        # held-out evaluation

# CLI
PYTHONPATH=src python -m roman_urdu_ticket_classifier.cli \
  classify "mera order abhi tak nahi aya, 5 din ho gaye hain"

# API
PYTHONPATH=src uvicorn roman_urdu_ticket_classifier.api:app --reload
# Streamlit UI
streamlit run app.py
# Docker
docker compose up
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and version |
| `GET /categories` | Categories, teams, SLAs, descriptions |
| `POST /classify` | Classify one ticket message |
| `POST /classify/batch` | Classify up to 500 messages |
| `GET /metrics` | Held-out evaluation metrics |

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "mera order abhi tak nahi aya, 5 din ho gaye hain"}'
```

```json
{
  "text": "mera order abhi tak nahi aya, 5 din ho gaye hain",
  "category": "delivery_order",
  "category_label": "Delivery & Order Tracking",
  "confidence": 0.9061,
  "top_categories": [
    {"category": "delivery_order", "probability": 0.9061},
    {"category": "refund_return", "probability": 0.0862},
    {"category": "billing_payment", "probability": 0.0062}
  ],
  "urgency": {"level": "low", "score": 0, "reasons": []},
  "sentiment": {"label": "neutral", "positive_words": [], "negative_words": []},
  "language": {"label": "roman_urdu", "roman_urdu_ratio": 0.889},
  "routing": {"team": "Logistics Team", "sla_hours": 4},
  "suggested_reply": {
    "roman_urdu": "Assalamualaikum, takheer ke liye mazrat. Apna order number bhej dein, hum courier se abhi status confirm karke apko bata dete hain.",
    "english": "Hello, sorry for the delay. Please share your order number and we will confirm the courier status for you right away."
  },
  "explanation_keywords": [
    {"token": "order", "weight": 1.9522},
    {"token": "nahi", "weight": 0.6994}
  ]
}
```

An angry escalation is caught by the urgency rules even before staff
open it:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "yeh teesri dafa hai, bohat gussa aa raha hai, manager se baat karao"}'
# -> complaint_escalation, urgency critical, routed to Escalations Team (SLA 1h)
```

## CLI

```bash
# Single ticket (human-readable or --json)
python -m roman_urdu_ticket_classifier.cli classify "payment deduct ho gayi lekin confirm nahi hua" --json

# Batch: CSV with a text column in, classified CSV out
python -m roman_urdu_ticket_classifier.cli batch tickets.csv classified.csv

# Train summary, held-out evaluation, category list
python -m roman_urdu_ticket_classifier.cli train
python -m roman_urdu_ticket_classifier.cli eval
python -m roman_urdu_ticket_classifier.cli categories
```

(Set `PYTHONPATH=src` first, or `pip install -e .` and use the
`roman-urdu-ticket-classifier` command.)

## Dataset

`data/tickets.csv` contains **288 labeled tickets, 36 per category**,
generated by `scripts/generate_data.py` from hand-written Roman Urdu /
English templates with slot filling (cities, amounts, products,
JazzCash/Easypaisa/COD channels). Regenerate deterministically with:

```bash
python scripts/generate_data.py
```

**This dataset is synthetic.** It models the kind of messages
Pakistani businesses receive, but it is not real customer data. For
production, label your own (consented, anonymised) tickets in the
same `text,category` CSV format and point `TICKETS_CSV` at the file —
the model retrains on startup.

## Evaluation

Stratified 80/20 held-out split (232 train / 56 test, seed 42),
`python eval/run_eval.py`:

- **Accuracy: 91.07%**
- **Macro F1: 0.9100**

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| billing_payment | 1.000 | 1.000 | 1.000 | 7 |
| delivery_order | 0.875 | 1.000 | 0.933 | 7 |
| technical_issue | 0.750 | 0.857 | 0.800 | 7 |
| account_login | 1.000 | 1.000 | 1.000 | 7 |
| refund_return | 1.000 | 0.857 | 0.923 | 7 |
| product_inquiry | 0.875 | 1.000 | 0.933 | 7 |
| complaint_escalation | 0.857 | 0.857 | 0.857 | 7 |
| general | 1.000 | 0.714 | 0.833 | 7 |

These numbers measure performance on held-out *synthetic* tickets
from the same templates; expect lower accuracy on real, messier
inboxes until the model is retrained on real labeled data. The eval
script also prints the full confusion matrix and writes
`eval/results.json`.

## Project Structure

```
ticketsift-roman-urdu/
├── app.py                        # Streamlit UI
├── data/tickets.csv              # 288 labeled synthetic tickets
├── eval/run_eval.py              # held-out evaluation
├── scripts/generate_data.py      # deterministic dataset generator
├── src/roman_urdu_ticket_classifier/
│   ├── normalize.py              # Roman Urdu spelling normalization
│   ├── classifier.py             # multinomial Naive Bayes
│   ├── analysis.py               # urgency / sentiment / language
│   ├── routing.py                # teams, SLAs, reply templates
│   ├── data.py                   # CSV loading, stratified split
│   ├── service.py                # classify + evaluate orchestration
│   ├── schemas.py                # Pydantic request models
│   ├── api.py                    # FastAPI app
│   ├── cli.py                    # argparse CLI
│   └── config.py                 # env-based settings
├── tests/                        # 108 tests
├── Dockerfile / docker-compose.yml
├── pyproject.toml / requirements.txt
└── .github/workflows/ci.yml
```

## Configuration

All settings are optional environment variables (see `.env.example`);
the app runs offline with safe defaults and no API keys.

| Variable | Default | Meaning |
|---|---|---|
| `RANDOM_SEED` | `42` | Seed for the stratified eval split |
| `TEST_FRACTION` | `0.2` | Held-out fraction for evaluation |
| `LAPLACE_ALPHA` | `1.0` | Naive Bayes smoothing strength |
| `TICKETS_CSV` | *(bundled)* | Path to your own labeled `text,category` CSV |

## Limitations

- The bundled dataset is **synthetic and template-based**; real-world
  accuracy will differ and the model should be retrained on real,
  consented, anonymised tickets before production use.
- Naive Bayes assumes word independence; sarcasm, long multi-issue
  messages and Urdu-script (Nastaliq) text are out of scope.
- Urgency and sentiment are transparent keyword rules, not learned
  models — they can miss subtle cases and should support, not
  replace, human judgement on escalations.
- Suggested replies are starting templates; staff should personalise
  them and never ask customers for passwords or OTPs.

## Roadmap

- Character n-gram features for unseen Roman Urdu spellings
- Multi-label classification for tickets with two issues
- Active-learning loop: staff corrections feed back into training
- WhatsApp / helpdesk webhook examples (Zendesk, Freshdesk, custom)
- Urdu-script transliteration front-end

## Author

**Muhammad Talha Mazhar** — building AI & automation projects with
Python in Pakistan. GitHub: [@httpstalha](https://github.com/httpstalha)

## License

MIT — see [LICENSE](LICENSE).
