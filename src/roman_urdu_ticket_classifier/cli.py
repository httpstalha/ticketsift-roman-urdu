"""Command-line interface.

Examples:
    python -m roman_urdu_ticket_classifier.cli classify "mera order nahi aya"
    python -m roman_urdu_ticket_classifier.cli classify "..." --json
    python -m roman_urdu_ticket_classifier.cli batch tickets.csv out.csv
    python -m roman_urdu_ticket_classifier.cli train
    python -m roman_urdu_ticket_classifier.cli eval
    python -m roman_urdu_ticket_classifier.cli categories
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .config import load_settings
from .data import category_counts, load_tickets
from .routing import CATEGORIES, CATEGORY_INFO
from .service import classify_ticket, evaluate, train_classifier

BATCH_FIELDS = ["text", "category", "confidence", "urgency", "sentiment",
                "language", "team", "sla_hours"]


def _print_result(result: dict) -> None:
    print(f"Category   : {result['category']} ({result['category_label']})")
    print(f"Confidence : {result['confidence']:.2%}")
    top = ", ".join(
        f"{t['category']} {t['probability']:.2%}" for t in result["top_categories"]
    )
    print(f"Top 3      : {top}")
    urgency = result["urgency"]
    print(f"Urgency    : {urgency['level']} (score {urgency['score']})"
          + (f" - {'; '.join(urgency['reasons'])}" if urgency["reasons"] else ""))
    print(f"Sentiment  : {result['sentiment']['label']}")
    print(f"Language   : {result['language']['label']}")
    print(f"Route to   : {result['routing']['team']} "
          f"(SLA {result['routing']['sla_hours']}h)")
    keywords = ", ".join(k["token"] for k in result["explanation_keywords"])
    if keywords:
        print(f"Keywords   : {keywords}")
    print(f"Reply (RU) : {result['suggested_reply']['roman_urdu']}")
    print(f"Reply (EN) : {result['suggested_reply']['english']}")


def cmd_classify(args: argparse.Namespace) -> int:
    result = classify_ticket(args.text)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_result(result)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    source = Path(args.input)
    if not source.exists():
        print(f"input file not found: {source}", file=sys.stderr)
        return 1
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "text" not in reader.fieldnames:
            print("input CSV must have a text column", file=sys.stderr)
            return 1
        texts = [(row.get("text") or "").strip() for row in reader]
    texts = [t for t in texts if t]
    if not texts:
        print("input CSV contains no ticket texts", file=sys.stderr)
        return 1
    rows = []
    for text in texts:
        result = classify_ticket(text)
        rows.append({
            "text": text,
            "category": result["category"],
            "confidence": result["confidence"],
            "urgency": result["urgency"]["level"],
            "sentiment": result["sentiment"]["label"],
            "language": result["language"]["label"],
            "team": result["routing"]["team"],
            "sla_hours": result["routing"]["sla_hours"],
        })
    with Path(args.output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BATCH_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"classified {len(rows)} tickets -> {args.output}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    settings = load_settings()
    rows = load_tickets(args.data or settings.dataset_path)
    model = train_classifier(rows, alpha=settings.laplace_alpha)
    summary = model.summary()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"trained on {len(rows)} tickets from {args.data or settings.dataset_path}")
        print(f"vocabulary size: {summary['vocabulary_size']}")
        for category, count in summary["documents_per_class"].items():
            print(f"  {category}: {count}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = load_settings()
    rows = load_tickets(args.data or settings.dataset_path)
    metrics = evaluate(rows, settings)
    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print(f"rows: {metrics['dataset_rows']} "
              f"(train {metrics['train_rows']}, test {metrics['test_rows']})")
        print(f"accuracy: {metrics['accuracy']:.2%}  macro F1: {metrics['macro_f1']:.4f}")
        for category in CATEGORIES:
            stats = metrics["per_class"][category]
            print(f"  {category:<22} P={stats['precision']:.3f} "
                  f"R={stats['recall']:.3f} F1={stats['f1']:.3f} "
                  f"support={stats['support']}")
    return 0


def cmd_categories(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps(
            [{"category": c, **CATEGORY_INFO[c]} for c in CATEGORIES], indent=2))
    else:
        for category in CATEGORIES:
            info = CATEGORY_INFO[category]
            print(f"{category:<22} {info['label']} -> {info['team']} "
                  f"(SLA {info['sla_hours']}h)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roman-urdu-ticket-classifier",
        description="Classify Roman Urdu + English support tickets (offline).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classify", help="classify one ticket message")
    p.add_argument("text")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("batch", help="classify a CSV with a text column")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("train", help="train on the dataset and show a summary")
    p.add_argument("--data", default="")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="held-out evaluation metrics")
    p.add_argument("--data", default="")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("categories", help="list categories and routing")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_categories)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
