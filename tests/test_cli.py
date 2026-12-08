import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from evalledger import CompletenessReport, EvidenceLevel, ObservedRecord, cli
from evalledger.corpus import scenario_fixture


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.json"
    logs = tmp_path / "samples.jsonl"
    content_hash = sha256(b'{"doc":{"question":"Q"},"target":"A"}').hexdigest()
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "units": [
                    {"sample_id": 0, "content_hash": content_hash},
                    {"sample_id": 1, "content_hash": content_hash},
                ],
            }
        ),
        encoding="utf-8",
    )
    logs.write_text(
        json.dumps(
            {
                "doc_id": 0,
                "doc": {"question": "Q"},
                "target": "A",
                "filter": "none",
                "metrics": ["acc"],
                "acc": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest, logs


def arguments(inputs: tuple[Path, Path], format: str = "json") -> list[str]:
    manifest, logs = inputs
    return [
        "reconcile",
        "--adapter",
        "lm-eval",
        "--manifest",
        str(manifest),
        "--logs",
        str(logs),
        "--metric",
        "acc",
        "--format",
        format,
    ]


@pytest.mark.parametrize("format", ["json", "text"])
def test_cli_reconciles_real_jsonl_and_manifest(
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    format: str,
) -> None:
    assert cli.main(arguments(inputs, format)) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    if format == "json":
        report = json.loads(captured.out)
        assert report["total_intended"] == 2
        assert report["counts"]["UNOBSERVED"] == 1
        assert report["metrics"]["coverage"] == {
            "numerator": 1,
            "denominator": 2,
            "decimal": 0.5,
        }
    else:
        assert "coverage: 50.00% (1/2)" in captured.out
        assert "UNOBSERVED: 1" in captured.out


def test_integrity_violation_exits_two_without_a_partial_report(
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, logs = inputs
    original = logs.read_text()
    changed = json.loads(original)
    changed["acc"] = 0
    logs.write_text(original + json.dumps(changed) + "\n")

    assert cli.main(arguments(inputs)) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "blocking integrity violation: conflicting_outcomes:" in captured.err


@pytest.mark.parametrize(
    "failure", ["missing-file", "invalid-json", "invalid-manifest"]
)
def test_input_errors_are_reported_without_tracebacks(
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    manifest, logs = inputs
    if failure == "missing-file":
        logs.unlink()
    elif failure == "invalid-json":
        logs.write_text("{", encoding="utf-8")
    else:
        manifest.write_text("[]", encoding="utf-8")

    assert cli.main(arguments(inputs)) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("evalledger: input error:")
    assert "Traceback" not in captured.err


def test_inspect_dispatch_passes_scorer_and_completeness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest, records = scenario_fixture("clean")
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "units": [
                    {
                        "sample_id": unit.sample_id,
                        "epoch": unit.epoch,
                        "content_hash": unit.content_hash,
                    }
                    for unit in manifest
                ],
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[list[Path], str]] = []

    def loader(
        paths: list[Path],
        *,
        scorer_name: str,
    ) -> tuple[list[ObservedRecord], CompletenessReport]:
        calls.append((paths, scorer_name))
        return records, CompletenessReport(attempt_history=EvidenceLevel.OBSERVED)

    monkeypatch.setattr(cli, "load_inspect_records", loader)
    assert (
        cli.main(
            [
                "reconcile",
                "--adapter",
                "inspect",
                "--manifest",
                str(path),
                "--logs",
                "first.eval",
                "second.eval",
                "--metric",
                "accuracy",
                "--format",
                "json",
            ]
        )
        == 0
    )

    captured = capsys.readouterr()
    assert captured.err == ""
    assert calls == [([Path("first.eval"), Path("second.eval")], "accuracy")]
    assert json.loads(captured.out)["completeness"]["attempt_history"] == "observed"


def test_filter_is_forwarded_to_lm_eval(
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, logs = inputs
    row = json.loads(logs.read_text())
    row["filter"] = "strict-match"
    logs.write_text(json.dumps(row), encoding="utf-8")

    assert cli.main(arguments(inputs) + ["--filter", "strict-match"]) == 0

    assert json.loads(capsys.readouterr().out)["scored"] == 1


def test_inspect_rejects_filter_option(
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = arguments(inputs)
    argv[2] = "inspect"

    assert cli.main(argv + ["--filter", "strict-match"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--filter applies only to the lm-eval adapter" in captured.err


@pytest.mark.parametrize("format", ["text", "json"])
def test_corpus_command_runs_all_ten_scenarios(
    capsys: pytest.CaptureFixture[str],
    format: str,
) -> None:
    assert cli.main(["corpus", "--run-all", "--format", format]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    if format == "text":
        assert captured.out.count("Scenario: ") == 10
        assert "Synthetic accounting fixtures; no model or HTTP calls." in captured.out
    else:
        corpus = json.loads(captured.out)
        assert len(corpus) == 10
        assert corpus["fail_fast"]["counts"]["UNOBSERVED"] == 5
        assert corpus["mixed_cache"]["completeness"]["cache_provenance"] == "unknown"


def test_module_entry_point_works_without_inspect(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "evalledger", "corpus", "--run-all", "--format", "json"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert len(json.loads(result.stdout)) == 10
