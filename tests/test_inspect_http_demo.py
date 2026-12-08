"""Optional real-harness integration; the core suite needs no Inspect install."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from evalledger import AccountingState, reconcile
from evalledger.adapters.inspect_ai import load_inspect_records
from evalledger.manifest import load_manifest
from evalledger.report import report_to_dict


@pytest.mark.skipif(
    importlib.util.find_spec("inspect_ai") is None
    or importlib.util.find_spec("openai") is None,
    reason="optional integration requires .[demo]",
)
def test_real_inspect_http_logs_and_cli_reconcile(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "demo"
    command = [
        sys.executable,
        str(root / "examples" / "inspect_faults.py"),
        "--output",
        str(output),
    ]
    run = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr
    summary = json.loads((output / "summary.json").read_text())
    scenarios = summary["scenarios"]
    assert [item["http_requests"] for item in scenarios] == [10, 14, 18, 10]
    expected_counts = [
        (6, 4, 0, 0, 0),
        (6, 4, 0, 0, 0),
        (6, 0, 4, 0, 0),
        (6, 2, 0, 0, 2),
    ]
    for item, counts in zip(scenarios, expected_counts, strict=True):
        directory = output / item["scenario"]
        manifest = load_manifest(directory / "manifest.json")
        records, completeness = load_inspect_records(
            [output / item["audit_log"]], scorer_name="match"
        )
        report = reconcile(manifest, records, completeness=completeness)
        assert tuple(report.counts[state] for state in AccountingState) == counts
        assert report_to_dict(report) == item["report"]
        cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "evalledger",
                "reconcile",
                "--adapter",
                "inspect",
                "--manifest",
                str(directory / "manifest.json"),
                "--logs",
                str(output / item["audit_log"]),
                "--metric",
                "match",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert cli.returncode == 0, cli.stderr
        assert json.loads(cli.stdout) == item["report"]
    damaged = output / "export_loss"
    original = json.loads((damaged / "original-report.json").read_text())
    assert original["scored"] == 10
    assert original["metrics"]["scored_accuracy"]["decimal"] == 0.6
    assert scenarios[-1]["report"]["metrics"]["scored_accuracy"]["decimal"] == 0.75
    before = (output / "summary.json").read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert repeated.returncode == 2
    assert "output already exists" in repeated.stderr
    assert (output / "summary.json").read_bytes() == before
