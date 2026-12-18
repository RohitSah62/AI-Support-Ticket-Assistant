"""Evaluation metrics calculation matching validation/VALIDATION.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from solution.pipeline import TicketAssistant
from solution.schemas import validate_metrics


def compute_f1(y_true_pos: list[bool], y_pred_pos: list[bool]) -> float:
    """Compute F1 with exact special-case handling from VALIDATION.md."""
    tp = sum(1 for yt, yp in zip(y_true_pos, y_pred_pos) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true_pos, y_pred_pos) if not yt and yp)
    fn = sum(1 for yt, yp in zip(y_true_pos, y_pred_pos) if yt and not yp)

    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2 * tp) / (2 * tp + fp + fn)


def compute_metrics(
    gold_items: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    candidate_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    if len(gold_items) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(gold_items)} gold items vs {len(predictions)} predictions."
        )
    n = len(gold_items)
    if n == 0:
        raise ValueError("Gold dataset is empty.")

    solv_correct = 0
    clarity_true: list[bool] = []
    clarity_pred: list[bool] = []
    tech_true: list[bool] = []
    tech_pred: list[bool] = []
    citation_eligible = 0
    citation_hits = 0
    total_cost = 0.0

    for item, pred in zip(gold_items, predictions):
        gold = item["gold"]
        if bool(pred["solvable_by_ai"]["value"]) == bool(gold["solvable_by_ai"]):
            solv_correct += 1

        # Positive for clarity_f1 is an UNCLEAR ticket (is_clear == False)
        clarity_true.append(not bool(gold["is_clear"]))
        clarity_pred.append(not bool(pred["clarity"]["is_clear"]))

        # Positive for technical_routing_f1 is requires_technical_team == True
        tech_true.append(bool(gold["requires_technical_team"]))
        tech_pred.append(bool(pred["requires_technical_team"]))

        relevant_ids = set(gold.get("relevant_source_ids") or [])
        if relevant_ids:
            citation_eligible += 1
            pred_ids = {c["id"] for c in (pred.get("citations") or []) if c.get("id")}
            if relevant_ids & pred_ids:
                citation_hits += 1

        total_cost += float(pred["telemetry"]["cost_usd"])

    metrics_obj = {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": dataset_name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solv_correct / n, 4),
            "clarity_f1": round(compute_f1(clarity_true, clarity_pred), 4),
            "technical_routing_f1": round(compute_f1(tech_true, tech_pred), 4),
            "citation_hit_rate": round(
                (citation_hits / citation_eligible) if citation_eligible > 0 else 0.0, 4
            ),
            "avg_cost_usd_per_ticket": round(total_cost / n, 4),
        },
    }
    validate_metrics(metrics_obj)
    return metrics_obj


def run_evaluation(
    assistant: TicketAssistant,
    gold_path: Path,
    out_path: Path,
    candidate_name: str,
    predictions_out_path: Path | None = None,
) -> dict[str, Any]:
    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
    predictions: list[dict[str, Any]] = []
    for item in gold_items:
        predictions.append(assistant.analyze_ticket(item["input"]))

    if predictions_out_path is not None:
        predictions_out_path.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out_path.open("w", encoding="utf-8") as f:
            for p in predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    metrics_obj = compute_metrics(
        gold_items=gold_items,
        predictions=predictions,
        candidate_name=candidate_name,
        dataset_name=gold_path.name,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_obj, indent=2) + "\n", encoding="utf-8")
    return metrics_obj
