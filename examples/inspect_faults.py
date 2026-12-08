"""Real Inspect -> local HTTP -> .eval log -> adapter -> ledger demonstration."""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import match
from inspect_ai.solver import generate
from openai import DefaultAsyncHttpxClient

from evalledger import AccountingState, ReconciliationReport, reconcile
from evalledger.adapters.inspect_ai import (
    INSPECT_VERSION,
    load_inspect_records,
    sample_content_hash,
)
from evalledger.fault_server import FaultMode, fault_server
from evalledger.manifest import load_manifest
from evalledger.report import format_json, format_text, report_to_dict
from evalledger.serialization import JSONValue

SCENARIOS = ("clean", "benign_retries", "exhaustion", "export_loss")


def save_json(path: Path, value: JSONValue) -> None:
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_report(report: ReconciliationReport, scenario: str) -> None:
    expected_states = [
        AccountingState.SCORED_CORRECT if i <= 6 else AccountingState.SCORED_INCORRECT
        for i in range(1, 11)
    ]
    accuracy = Fraction(3, 5)
    coverage = Fraction(1)
    upper = Fraction(3, 5)
    if scenario == "exhaustion":
        expected_states[6:] = [AccountingState.FAILED] * 4
        accuracy, coverage, upper = Fraction(1), Fraction(3, 5), Fraction(1)
    elif scenario == "export_loss":
        expected_states[8:] = [AccountingState.UNOBSERVED] * 2
        accuracy, coverage, upper = Fraction(3, 4), Fraction(4, 5), Fraction(4, 5)
    actual = {unit.unit.sample_id: unit.state for unit in report.units}
    expected = {f"s{i}": state for i, state in enumerate(expected_states, 1)}
    if (
        actual != expected
        or report.duplicates_removed != 0
        or report.scored_accuracy != accuracy
        or report.coverage != coverage
        or report.zero_policy_accuracy != Fraction(3, 5)
        or report.missing_outcome_bounds != (Fraction(3, 5), upper)
    ):
        raise RuntimeError(f"{scenario}: accounting differs from the declared oracle")


def check_trace(path: Path, scenario: str) -> int:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {
        f"s{i}": (
            [503, 200]
            if scenario == "benign_retries" and i > 6
            else [503, 503, 503]
            if scenario == "exhaustion" and i > 6
            else [200]
        )
        for i in range(1, 11)
    }
    if {row["sample_id"] for row in rows} != set(expected):
        raise RuntimeError(f"{scenario}: unexpected HTTP sample identities")
    for sample_id, statuses in expected.items():
        attempts = [row for row in rows if row["sample_id"] == sample_id]
        if [row["status"] for row in attempts] != statuses or [
            row["attempt"] for row in attempts
        ] != list(range(1, len(statuses) + 1)):
            raise RuntimeError(f"{scenario}: unexpected HTTP attempts for {sample_id}")
    return len(rows)


def run_scenario(output: Path, scenario: str) -> dict[str, JSONValue]:
    directory = output / scenario
    directory.mkdir()
    samples = [
        Sample(id=f"s{i}", input=f"evalledger sample s{i}", target="A")
        for i in range(1, 11)
    ]
    # Persist the independent intended population before executing the harness.
    manifest_path = directory / "manifest.json"
    save_json(
        manifest_path,
        {
            "schema_version": 1,
            "units": [
                {
                    "sample_id": f"s{i}",
                    "epoch": 1,
                    "content_hash": sample_content_hash(f"evalledger sample s{i}", "A"),
                }
                for i in range(1, 11)
            ],
        },
    )
    mode = {
        "benign_retries": FaultMode.TRANSIENT,
        "exhaustion": FaultMode.EXHAUSTION,
    }.get(scenario, FaultMode.CLEAN)
    trace_path = directory / "http.jsonl"
    with fault_server(mode, trace_path) as endpoint:
        with build_opener(ProxyHandler({})).open(
            endpoint.base_url.removesuffix("/v1") + "/health", timeout=5
        ) as response:
            if response.status != 200:
                raise RuntimeError("local fault server is not ready")
        model = get_model(
            "openai-api/evalledger/fault-model",
            base_url=endpoint.base_url,
            api_key="local-dummy-not-a-credential",
            memoize=False,
            stream=False,
            responses_api=False,
            max_retries=2,  # OpenAI SDK retries; the outer Inspect loop is disabled.
            http_client=DefaultAsyncHttpxClient(trust_env=False),
            config=GenerateConfig(
                max_retries=0,
                timeout=20,
                max_connections=1,
                max_tokens=8,
                temperature=0,
                cache=False,
            ),
        )
        logs = eval(
            Task(
                dataset=MemoryDataset(samples, name="ten-item-oracle"),
                solver=generate(),
                scorer=match(),
                name="evalledger-http-demo",
            ),
            model=model,
            log_dir=str(directory / "logs"),
            log_format="eval",
            display="none",
            fail_on_error=False,
            retry_on_error=0,
            score_on_error=False,
            max_samples=1,
            log_samples=True,
            notification=False,
            acp_server=False,
            ctl_server=False,
            sentinel_proxy="off",
        )
    if len(logs) != 1 or logs[0].status != "success":
        raise RuntimeError(f"{scenario}: Inspect did not finish; inspect saved logs")
    log_path = Path(logs[0].location)
    original_records, original_completeness = load_inspect_records(
        [log_path], scorer_name="match"
    )
    manifest = load_manifest(manifest_path)
    original = reconcile(manifest, original_records, completeness=original_completeness)
    check_report(original, "clean" if scenario == "export_loss" else scenario)
    (directory / "original-report.json").write_text(
        format_json(original) + "\n", encoding="utf-8"
    )
    audit_path = log_path
    if scenario == "export_loss":
        # Deliberately damaged export, never a claim that Inspect lost samples.
        exported = read_eval_log(str(log_path))
        exported.samples = [
            sample
            for sample in exported.samples or []
            if sample.id not in {"s9", "s10"}
        ]
        audit_path = directory / "deliberately-incomplete.json"
        write_eval_log(exported, audit_path, format="json")
    records, completeness = load_inspect_records([audit_path], scorer_name="match")
    report = reconcile(manifest, records, completeness=completeness)
    check_report(report, scenario)
    attempts = check_trace(trace_path, scenario)
    (directory / "report.json").write_text(format_json(report) + "\n", encoding="utf-8")
    (directory / "report.txt").write_text(format_text(report) + "\n", encoding="utf-8")
    return {
        "scenario": scenario,
        "http_requests": attempts,
        "original_log": str(log_path.relative_to(output)),
        "audit_log": str(audit_path.relative_to(output)),
        "report": report_to_dict(report),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new artifact folder"
    )
    args = parser.parse_args()
    if version("inspect-ai") != INSPECT_VERSION:
        parser.error(f"requires inspect-ai=={INSPECT_VERSION}")
    output = args.output.resolve()
    if output.exists():
        parser.error("output already exists; choose a fresh folder (no overwrites)")
    output.mkdir(parents=True)
    save_json(
        output / "protocol.json",
        {
            "schema_version": 1,
            "python": sys.version,
            "packages": {
                name: version(name)
                for name in ("evalledger", "inspect-ai", "openai", "httpx2")
            },
            "scenarios": list(SCENARIOS),
            "oracle": "s1..s6 -> A (correct); s7..s10 -> B (incorrect); target A",
            "sdk_max_retries": 2,
            "inspect_max_retries": 0,
            "sample_retries": 0,
            "transient": "first attempt for s7..s10 returns 503; then returns B",
            "exhaustion": "all attempts for s7..s10 return 503",
            "export_loss": "drop s9/s10 from a COPY of the complete clean log",
            "trace_scope": "server-selected replies, not client-receipt proof",
            "limits": "synthetic answers; no model, timing or statistical bias claims",
        },
    )
    results: list[JSONValue] = []
    for scenario in SCENARIOS:
        result = run_scenario(output, scenario)
        results.append(result)
        print(
            f"{scenario}: accounting verified, {result['http_requests']} HTTP requests"
        )
    save_json(output / "summary.json", {"scenarios": results})
    print(f"Artifacts: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
