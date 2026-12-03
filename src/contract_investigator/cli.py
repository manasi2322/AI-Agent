"""Command-line entry point.

    python -m contract_investigator ask CONTRACT [--category NAME] [--question TEXT] [--system agent|b1|b0] [--mock]
    python -m contract_investigator run-eval [--systems agent b1 b0] [--dataset PATH] [--ids ID ...] [--mock]
    python -m contract_investigator validate-dataset [PATH]
    python -m contract_investigator categories
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .categories import Category, parse_category
from .config import Settings
from .errors import ContractInvestigatorError
from .ingest import load_document
from .llm import make_client
from .logging_setup import EventLog, setup_logging
from .pipeline import SYSTEMS, ask

DEFAULT_DATASET = "eval/seed_cases.jsonl"


def _cmd_ask(args, settings: Settings) -> int:
    events = EventLog(settings.log_dir)
    events.emit("run_start", command="ask", system=args.system, model="mock" if args.mock else settings.model,
                effort=settings.effort, contract=args.contract)
    try:
        category = parse_category(args.category) if args.category else None
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        doc = load_document(args.contract, settings)
        events.emit("document_loaded", doc_id=doc.doc_id, chars=doc.n_chars, warnings=doc.warnings)
        client = None if args.system == "b0" else make_client(settings, events, mock=args.mock)
        finding = ask(doc, client, settings, system=args.system, question=args.question, category=category,
                      events=events)
    except ContractInvestigatorError as e:
        events.emit("run_end", ok=False, error_code=e.code, message=str(e))
        print(f"error [{e.code}]: {e}", file=sys.stderr)
        return 1
    events.emit("run_end", ok=True, status=finding.status.value)
    print(finding.model_dump_json(indent=2))
    print(f"\nlog: {events.path}", file=sys.stderr)
    return 0


def _cmd_run_eval(args, settings: Settings) -> int:
    from .dataset import load_dataset
    from .evaluation import comparison_table, run_evaluation

    events = EventLog(settings.log_dir)
    out_dir = Path("runs") / events.run_id
    systems = list(dict.fromkeys(args.systems))
    events.emit("run_start", command="run-eval", systems=systems, dataset=args.dataset,
                model="mock" if args.mock else settings.model, effort=settings.effort, retrieval=settings.retrieval)
    try:
        cases = load_dataset(args.dataset)
        if args.ids:
            unknown = set(args.ids) - {c.id for c in cases}
            if unknown:
                print(f"error: unknown case ids: {', '.join(sorted(unknown))}", file=sys.stderr)
                return 2
            cases = [c for c in cases if c.id in args.ids]
        client = None if systems == ["b0"] else make_client(settings, events, mock=args.mock)
        summaries = run_evaluation(cases, systems, client, settings, events, out_dir, mock=args.mock)
    except ContractInvestigatorError as e:
        events.emit("run_end", ok=False, error_code=e.code, message=str(e))
        print(f"error [{e.code}]: {e}", file=sys.stderr)
        return 1
    events.emit("run_end", ok=True, out_dir=str(out_dir))
    if args.mock:
        print("MOCK RUN: agent and b1 used the offline keyword mock, not Claude.\n")
    print(comparison_table(summaries))
    print(f"\nresults: {out_dir}\nlog: {events.path}", file=sys.stderr)
    return 0


def _cmd_validate_dataset(args, settings: Settings) -> int:
    from .dataset import load_dataset

    try:
        cases = load_dataset(args.path)
    except ContractInvestigatorError as e:
        print(f"error [{e.code}]: {e}", file=sys.stderr)
        return 1
    by_type: dict[str, int] = {}
    for c in cases:
        by_type[c.type.value] = by_type.get(c.type.value, 0) + 1
    print(f"OK: {len(cases)} cases valid ({', '.join(f'{k}={v}' for k, v in sorted(by_type.items()))})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="contract-investigator", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask one question about one contract")
    p_ask.add_argument("contract", help="Path to a .txt, .md or .pdf contract")
    p_ask.add_argument("--category", "-c", help="Clause category, e.g. 'Renewal Term' or renewal-term")
    p_ask.add_argument("--question", "-q", help="Free-form question (optional if --category is given)")
    p_ask.add_argument("--system", "-s", choices=SYSTEMS, default="agent", help="Which system answers (default: agent)")
    p_ask.add_argument("--mock", action="store_true", help="Use the offline mock model (no API key needed)")

    p_eval = sub.add_parser("run-eval", help="Run and compare systems on a test-case file")
    p_eval.add_argument("--systems", "-s", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    p_eval.add_argument("--dataset", "-d", default=DEFAULT_DATASET)
    p_eval.add_argument("--ids", nargs="+", help="Only run these case ids")
    p_eval.add_argument("--mock", action="store_true", help="Use the offline mock model (no API key needed)")

    p_ds = sub.add_parser("validate-dataset", help="Check a test-case JSONL file")
    p_ds.add_argument("path", nargs="?", default=DEFAULT_DATASET)

    sub.add_parser("categories", help="List the supported clause categories")

    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
    except ContractInvestigatorError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    setup_logging(settings.log_level)

    if args.command == "ask":
        return _cmd_ask(args, settings)
    if args.command == "run-eval":
        return _cmd_run_eval(args, settings)
    if args.command == "validate-dataset":
        return _cmd_validate_dataset(args, settings)
    for c in Category:
        print(c.value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
