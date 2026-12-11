"""Offline evaluation: stratified held-out split of data/tickets.csv.

Run:  python eval/run_eval.py
Writes eval/results.json (git-ignored generated artifact).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roman_urdu_ticket_classifier.routing import CATEGORIES  # noqa: E402
from roman_urdu_ticket_classifier.service import evaluate  # noqa: E402


def main() -> None:
    metrics = evaluate()
    print(f"dataset rows : {metrics['dataset_rows']} "
          f"(train {metrics['train_rows']}, test {metrics['test_rows']})")
    print(f"accuracy     : {metrics['accuracy']:.2%}")
    print(f"macro F1     : {metrics['macro_f1']:.4f}")
    print("\nper-class:")
    for category in CATEGORIES:
        stats = metrics["per_class"][category]
        print(f"  {category:<22} P={stats['precision']:.3f} "
              f"R={stats['recall']:.3f} F1={stats['f1']:.3f} "
              f"support={stats['support']}")
    print("\nconfusion matrix (rows=actual, cols=predicted):")
    header = "actual\\pred".ljust(24) + "".join(c[:12].ljust(13) for c in CATEGORIES)
    print(header)
    for actual in CATEGORIES:
        row = metrics["confusion_matrix"][actual]
        print(actual.ljust(24) + "".join(str(row[c]).ljust(13) for c in CATEGORIES))
    print(f"\n{metrics['note']}")
    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
