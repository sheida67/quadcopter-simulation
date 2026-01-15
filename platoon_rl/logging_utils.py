"""Logging utilities for run folders and CSV outputs."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional


def build_run_id(prefix: str = "run") -> str:
    """Create a unique run identifier."""

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"


def ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""

    os.makedirs(path, exist_ok=True)


def write_json(path: str, payload: Dict[str, Any]) -> None:
    """Write JSON payload to disk."""

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: str, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    """Write rows to CSV file."""

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_csv(path: str, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    """Append rows to CSV file."""

    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def config_to_dict(config: Any) -> Dict[str, Any]:
    """Convert dataclass config to dictionary."""

    if hasattr(config, "__dataclass_fields__"):
        return asdict(config)
    return dict(config)
