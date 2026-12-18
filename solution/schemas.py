"""JSON Schema loading and validation helpers."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

SCHEMAS_DIR = Path(__file__).resolve().parents[1] / "data" / "schema"

VALID_MODULES = (
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
)
VALID_VISIBILITIES = ("direct", "technical_restricted", "manual")
VALID_ROLES = ("client", "support", "functional", "developer")


@lru_cache(maxsize=4)
def load_schema(name: str) -> dict[str, Any]:
    path = SCHEMAS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def validate_ticket_input(ticket: dict[str, Any]) -> None:
    jsonschema.validate(instance=ticket, schema=load_schema("ticket_input.schema.json"))


def validate_prediction(prediction: dict[str, Any]) -> None:
    jsonschema.validate(instance=prediction, schema=load_schema("prediction.schema.json"))


def validate_metrics(metrics_obj: dict[str, Any]) -> None:
    jsonschema.validate(instance=metrics_obj, schema=load_schema("metrics.schema.json"))
    for key, value in metrics_obj["metrics"].items():
        if round(value, 4) != value:
            raise ValueError(f"Metric '{key}' ({value}) must be rounded to 4 decimal places.")
