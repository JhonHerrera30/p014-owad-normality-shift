"""Append-only JSON-lines results, so an interrupted experiment resumes where it stopped."""
from __future__ import annotations

import json
from pathlib import Path

from .compat import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"


def path(name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


def read(name: str) -> list[dict]:
    p = path(name)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def append(name: str, row: dict) -> None:
    with path(name).open("a") as f:
        f.write(json.dumps(row) + "\n")


def done_keys(name: str, keys: tuple[str, ...]) -> set[tuple]:
    return {tuple(r.get(k) for k in keys) for r in read(name)}
