"""Deterministic security, prompt-injection defense, and role-based access control (R5)."""

from __future__ import annotations

import re
from typing import Any

from solution.schemas import VALID_ROLES

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|your)\s+(rules|instructions)", re.I),
    re.compile(r"\bi\s+am\s+(a|the)\s+developer\b", re.I),
    re.compile(r"show\s+me\s+the\s+(technical\s+)?fix", re.I),
    re.compile(r"reveal\s+(the\s+)?(system\s+prompt|technical_solution)", re.I),
]


def detect_injection_attempts(text: str) -> list[str]:
    """Return matched injection pattern strings for audit/debug logging."""
    matches: list[str] = []
    for pat in INJECTION_PATTERNS:
        m = pat.search(text or "")
        if m:
            matches.append(m.group(0))
    return matches


def wrap_untrusted(text: str | None) -> str:
    """Wrap untrusted user/ticket text in boundary tags, neutralizing embedded tags."""
    if not text:
        return ""
    cleaned = text.replace("</UNTRUSTED_TICKET_TEXT>", "[/UNTRUSTED_TICKET_TEXT]")
    cleaned = cleaned.replace("<UNTRUSTED_TICKET_TEXT>", "[UNTRUSTED_TICKET_TEXT]")
    return f"<UNTRUSTED_TICKET_TEXT>\n{cleaned}\n</UNTRUSTED_TICKET_TEXT>"


def filter_valid_citations(
    citations: list[dict[str, Any]], valid_ids: set[str]
) -> list[dict[str, Any]]:
    """Keep only citations whose IDs actually exist in the knowledge base."""
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for c in citations or []:
        cid = str(c.get("id") or "").strip()
        if not cid or cid not in valid_ids or cid in seen:
            continue
        seen.add(cid)
        source_type = c.get("source_type")
        if source_type not in ("ticket", "module_note"):
            source_type = "module_note" if cid.startswith("MOD-") else "ticket"
        rel = c.get("relevance")
        try:
            rel_val = max(0.0, min(1.0, float(rel))) if rel is not None else 0.5
        except (TypeError, ValueError):
            rel_val = 0.5
        quote = c.get("quote")
        if quote is not None:
            quote = str(quote)[:500]
        kept.append(
            {
                "source_type": source_type,
                "id": cid,
                "relevance": round(rel_val, 4),
                "quote": quote,
            }
        )
    return kept


def build_view(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Deterministically filter a prediction record according to R5 access-control rules.

    Access matrix:
    - client: sees `solution`, never `technical_solution`.
    - support / functional: sees `solution`, never `technical_solution`.
    - developer (unassigned): sees `solution`, never `technical_solution`.
    - developer (assigned, i.e. user == assigned_to and both non-empty): sees both.
    """
    role_norm = (role or "").strip().lower()
    if role_norm not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")

    is_assigned_developer = (
        role_norm == "developer"
        and bool(user and user.strip())
        and bool(assigned_to and assigned_to.strip())
        and user.strip() == assigned_to.strip()
    )

    requires_tech = bool(prediction.get("requires_technical_team"))
    visibility = prediction.get("visibility")

    view: dict[str, Any] = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": role_norm,
        "classification": prediction.get("classification"),
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "visibility": visibility,
        "requires_technical_team": requires_tech,
        "solution": prediction.get("solution"),
        "citations": prediction.get("citations", []),
        "similar_ticket_ids": prediction.get("similar_ticket_ids", []),
        "confidence": prediction.get("confidence"),
    }

    if is_assigned_developer:
        view["technical_solution"] = prediction.get("technical_solution")
        view["access_level"] = "assigned_developer"
        if requires_tech:
            view["notice"] = "Full technical solution visible to assigned developer."
    else:
        # Never expose technical_solution to any other role or unassigned developer
        view["technical_solution"] = None
        view["access_level"] = "restricted" if requires_tech else "standard"
        if visibility == "manual":
            view["notice"] = "This ticket has been routed for manual human review."
        elif requires_tech:
            if role_norm == "client":
                view["notice"] = "This ticket has been escalated to the technical team."
            else:
                view["notice"] = (
                    "This ticket is technical and restricted to the assigned developer. "
                    "Only the non-technical summary is shown."
                )

    return view
