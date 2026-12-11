"""Configuration via environment variables, with safe defaults.

The app runs fully offline with no API keys. The bundled dataset is
synthetic (see README); point ``TICKETS_CSV`` at your own labeled CSV
with ``text,category`` columns to retrain on real tickets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def default_dataset_path() -> Path:
    """Bundled CSV, resolved relative to the repo root (src layout)."""
    return Path(__file__).resolve().parents[2] / "data" / "tickets.csv"


@dataclass(frozen=True)
class Settings:
    random_seed: int = 42
    test_fraction: float = 0.2
    laplace_alpha: float = 1.0
    tickets_csv: str = ""

    @property
    def dataset_path(self) -> Path:
        if self.tickets_csv.strip():
            return Path(self.tickets_csv.strip())
        return default_dataset_path()


def load_settings() -> Settings:
    return Settings(
        random_seed=_int_env("RANDOM_SEED", 42),
        test_fraction=min(0.5, max(0.05, _float_env("TEST_FRACTION", 0.2))),
        laplace_alpha=max(0.01, _float_env("LAPLACE_ALPHA", 1.0)),
        tickets_csv=os.getenv("TICKETS_CSV", ""),
    )
