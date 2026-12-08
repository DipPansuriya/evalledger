"""Local-only command-line entry points for reconciliation and the fault corpus."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evalledger.adapters.inspect_ai import load_inspect_records
from evalledger.adapters.lm_eval import load_lm_eval_records
from evalledger.corpus import SCENARIOS, scenario_fixture
from evalledger.manifest import load_manifest
from evalledger.models import IntegrityError
from evalledger.reconcile import reconcile
from evalledger.report import format_json, format_text, report_to_dict


class _Arguments(argparse.Namespace):
    command: str
    adapter: str
    manifest: Path
    logs: list[Path]
    metric: str
    filter: str
    format: str


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalledger")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("reconcile", help="audit a fixed external manifest")
    audit.add_argument("--adapter", choices=("inspect", "lm-eval"), required=True)
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--logs", nargs="+", type=Path, required=True)
    audit.add_argument(
        "--metric", required=True, help="Inspect scorer or lm-eval metric"
    )
    audit.add_argument("--filter", default="none", help="lm-eval filter view")
    audit.add_argument("--format", choices=("text", "json"), default="text")
    corpus = commands.add_parser("corpus", help="run synthetic accounting fixtures")
    corpus.add_argument("--run-all", action="store_true", required=True)
    corpus.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _Arguments()
    _parser().parse_args(argv, namespace=args)
    try:
        if args.command == "corpus":
            reports = {name: reconcile(*scenario_fixture(name)) for name in SCENARIOS}
            if args.format == "json":
                print(
                    json.dumps(
                        {
                            name: report_to_dict(report)
                            for name, report in reports.items()
                        },
                        indent=2,
                        allow_nan=False,
                    )
                )
            else:
                print("Synthetic accounting fixtures; no model or HTTP calls.\n")
                print(
                    "\n\n".join(
                        f"Scenario: {name}\n{format_text(report)}"
                        for name, report in reports.items()
                    )
                )
            return 0
        manifest = load_manifest(args.manifest)
        if args.adapter == "inspect":
            if args.filter != "none":
                raise ValueError("--filter applies only to the lm-eval adapter")
            records, completeness = load_inspect_records(
                args.logs, scorer_name=args.metric
            )
        else:
            records, completeness = load_lm_eval_records(
                args.logs, metric_name=args.metric, filter_name=args.filter
            )
        report = reconcile(manifest, records, completeness=completeness)
        print(format_json(report) if args.format == "json" else format_text(report))
        return 0
    except IntegrityError as exc:
        print(f"evalledger: blocking integrity violation: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"evalledger: input error: {exc}", file=sys.stderr)
        return 2
