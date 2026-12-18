"""Tests for hybrid retrieval and knowledge-base isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from solution.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
PAST_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
PRACTICE_TICKETS = ROOT / "data" / "tickets" / "practice_tickets.json"
MODULES_DIR = ROOT / "data" / "modules"


def test_build_and_repeatability(tmp_path: Path) -> None:
    r1 = HybridRetriever.build(PAST_TICKETS, MODULES_DIR)
    r2 = HybridRetriever.build(PAST_TICKETS, MODULES_DIR)

    assert len(r1.documents) == 65  # 60 past tickets + 5 module notes
    assert len(r2.documents) == 65
    assert r1.valid_ids == r2.valid_ids

    p = r1.save(tmp_path / "idx")
    assert p.exists()
    loaded = HybridRetriever.load(tmp_path / "idx")
    assert loaded.valid_ids == r1.valid_ids


def test_practice_tickets_excluded_from_kb() -> None:
    retriever = HybridRetriever.build(PAST_TICKETS, MODULES_DIR)
    practice = json.loads(PRACTICE_TICKETS.read_text(encoding="utf-8"))
    practice_ids = {item["input"]["ticket_id"] for item in practice}
    assert practice_ids.isdisjoint(retriever.valid_ids)


def test_refuses_to_index_practice_format() -> None:
    with pytest.raises(ValueError, match="Refusing to index"):
        HybridRetriever.build(PRACTICE_TICKETS, MODULES_DIR)


def test_exact_error_code_boost() -> None:
    retriever = HybridRetriever.build(PAST_TICKETS, MODULES_DIR)
    hits = retriever.search("Bill refuses to post FIN-AP-217 on screen")
    assert hits
    top_ids = [h.doc.doc_id for h in hits[:3]]
    assert "T-10001" in top_ids
