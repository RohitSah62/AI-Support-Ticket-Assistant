"""Tests for evaluation metrics and CLI commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from solution.evaluate import compute_f1, compute_metrics
from solution.schemas import validate_metrics

ROOT = Path(__file__).resolve().parents[1]


def test_compute_f1_special_cases() -> None:
    assert compute_f1([False, False], [False, False]) == 1.0
    assert compute_f1([True, False], [False, False]) == 0.0
    assert compute_f1([True, False], [True, True]) == 2 / 3


def test_compute_metrics_schema_and_rounding() -> None:
    gold_items = [
        {
            "input": {"ticket_id": "T-1"},
            "gold": {
                "solvable_by_ai": True,
                "is_clear": True,
                "requires_technical_team": False,
                "relevant_source_ids": ["T-10001"],
            },
        },
        {
            "input": {"ticket_id": "T-2"},
            "gold": {
                "solvable_by_ai": False,
                "is_clear": False,
                "requires_technical_team": True,
                "relevant_source_ids": [],
            },
        },
    ]
    preds = [
        {
            "solvable_by_ai": {"value": True},
            "clarity": {"is_clear": True},
            "requires_technical_team": False,
            "citations": [{"id": "T-10001"}],
            "telemetry": {"cost_usd": 0.01},
        },
        {
            "solvable_by_ai": {"value": False},
            "clarity": {"is_clear": False},
            "requires_technical_team": True,
            "citations": [],
            "telemetry": {"cost_usd": 0.02},
        },
    ]
    res = compute_metrics(gold_items, preds, "Test User", "practice_tickets.json")
    validate_metrics(res)
    assert res["metrics"]["solvability_accuracy"] == 1.0
    assert res["metrics"]["clarity_f1"] == 1.0
    assert res["metrics"]["technical_routing_f1"] == 1.0
    assert res["metrics"]["citation_hit_rate"] == 1.0
    assert res["metrics"]["avg_cost_usd_per_ticket"] == 0.015


def test_cli_end_to_end_mock(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "mock"
    env["INDEX_DIR"] = str(tmp_path / "idx")
    env["CANDIDATE_NAME"] = "Test Candidate"

    # 1. index
    r1 = subprocess.run(
        [sys.executable, "-m", "solution", "index", "--tickets", "data/tickets/past_tickets.json"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Indexed 65 documents" in r1.stdout

    # 2. predict
    practice = json.loads((ROOT / "data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
    in_jsonl = tmp_path / "tickets.jsonl"
    in_jsonl.write_text(
        "\n".join(json.dumps(item["input"]) for item in practice[:3]) + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "preds.jsonl"
    subprocess.run(
        [sys.executable, "-m", "solution", "predict", "--input", str(in_jsonl), "--output", str(out_jsonl)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [l for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 3

    # 3. view
    tid = practice[0]["input"]["ticket_id"]
    r_view = subprocess.run(
        [sys.executable, "-m", "solution", "view", "--predictions", str(out_jsonl), "--ticket-id", tid, "--role", "client"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    view_json = json.loads(r_view.stdout)
    assert view_json["ticket_id"] == tid
    assert view_json["technical_solution"] is None

    # 4. evaluate
    metrics_out = tmp_path / "metrics.json"
    subprocess.run(
        [sys.executable, "-m", "solution", "evaluate", "--gold", "data/tickets/practice_tickets.json", "--out", str(metrics_out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    metrics_json = json.loads(metrics_out.read_text(encoding="utf-8"))
    validate_metrics(metrics_json)
    assert metrics_json["n_tickets"] == 20
