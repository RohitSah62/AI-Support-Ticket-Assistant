"""CLI entrypoint for `python -m solution <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from solution.config import Settings
from solution.evaluate import run_evaluation
from solution.llm import create_llm_client
from solution.pipeline import TicketAssistant
from solution.retrieval import HybridRetriever
from solution.security import build_view


def _cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    retriever = HybridRetriever.build(
        tickets_path=Path(args.tickets),
        modules_dir=settings.modules_dir,
    )
    out_path = retriever.save(settings.index_dir)
    print(f"Indexed {len(retriever.documents)} documents -> {out_path}")
    return 0


def _cmd_predict(args: argparse.Namespace, settings: Settings) -> int:
    retriever = HybridRetriever.load(settings.index_dir)
    llm = create_llm_client(settings)
    assistant = TicketAssistant(retriever=retriever, llm=llm, settings=settings)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            raw = line.strip()
            if not raw:
                continue
            ticket = json.loads(raw)
            pred = assistant.analyze_ticket(ticket)
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} predictions -> {out_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    retriever = HybridRetriever.load(settings.index_dir)
    llm = create_llm_client(settings)
    assistant = TicketAssistant(retriever=retriever, llm=llm, settings=settings)

    pred_out = Path(args.predictions_out) if args.predictions_out else None
    metrics_obj = run_evaluation(
        assistant=assistant,
        gold_path=Path(args.gold),
        out_path=Path(args.out),
        candidate_name=settings.candidate_name,
        predictions_out_path=pred_out,
    )
    print(json.dumps(metrics_obj, indent=2))
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    preds_path = Path(args.predictions)
    target_id = args.ticket_id.strip()
    found = None
    with preds_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if rec.get("ticket_id") == target_id:
                found = rec
                break

    if found is None:
        print(f"Ticket '{target_id}' not found in {preds_path}", file=sys.stderr)
        return 1

    view_obj = build_view(
        prediction=found,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )
    print(json.dumps(view_obj, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m solution",
        description="AI Support Ticket Assistant CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build the local knowledge-base index.")
    p_idx.add_argument("--tickets", required=True, help="Path to past_tickets.json")

    p_pred = sub.add_parser("predict", help="Run predictions on a JSONL ticket file.")
    p_pred.add_argument("--input", required=True, help="Input JSONL file")
    p_pred.add_argument("--output", required=True, help="Output predictions JSONL file")

    p_eval = sub.add_parser("evaluate", help="Evaluate on gold dataset and write metrics.json.")
    p_eval.add_argument("--gold", required=True, help="Path to practice_tickets.json")
    p_eval.add_argument("--out", required=True, help="Output metrics.json path")
    p_eval.add_argument(
        "--predictions-out",
        required=False,
        default=None,
        help="Optional path to also save raw predictions JSONL.",
    )

    p_view = sub.add_parser("view", help="View a prediction with role-based access control.")
    p_view.add_argument("--predictions", required=True, help="Predictions JSONL file")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to display")
    p_view.add_argument(
        "--role",
        required=True,
        choices=["client", "support", "functional", "developer"],
        help="Viewer role",
    )
    p_view.add_argument("--user", required=False, default=None, help="Viewer user ID")
    p_view.add_argument(
        "--assigned-to", required=False, default=None, help="Assigned developer ID"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "index":
        return _cmd_index(args, settings)
    if args.command == "predict":
        return _cmd_predict(args, settings)
    if args.command == "evaluate":
        return _cmd_evaluate(args, settings)
    if args.command == "view":
        return _cmd_view(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
