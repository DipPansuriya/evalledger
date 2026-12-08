import json
from dataclasses import replace

from evalledger import CompletenessReport, EvidenceLevel, reconcile
from evalledger.corpus import scenario_fixture
from evalledger.report import format_json, format_text, report_to_dict


def test_json_report_has_exact_metrics_counts_and_provenance() -> None:
    report = reconcile(*scenario_fixture("export_loss"))

    data = report_to_dict(report)

    assert data["total_intended"] == 10
    assert data["scored"] == 8
    assert data["duplicates_removed"] == 0
    assert data["counts"] == {
        "SCORED_CORRECT": 6,
        "SCORED_INCORRECT": 2,
        "FAILED": 0,
        "UNSCORED": 0,
        "UNOBSERVED": 2,
    }
    assert data["metrics"] == {
        "scored_accuracy": {"numerator": 3, "denominator": 4, "decimal": 0.75},
        "coverage": {"numerator": 4, "denominator": 5, "decimal": 0.8},
        "zero_policy_accuracy": {"numerator": 3, "denominator": 5, "decimal": 0.6},
        "missing_outcome_bounds": {
            "lower": {"numerator": 3, "denominator": 5, "decimal": 0.6},
            "upper": {"numerator": 4, "denominator": 5, "decimal": 0.8},
        },
    }
    assert data["completeness"] == {
        "manifest": "observed",
        "accounting": "derived",
        "attempt_history": "unknown",
        "cache_provenance": "unknown",
        "run_lineage": "unknown",
    }
    parsed = json.loads(format_json(report))
    assert parsed == data
    assert parsed["units"][0]["records"][0]["source"] == "run-1.jsonl:1"
    assert parsed["units"][8]["state"] == "UNOBSERVED"
    assert parsed["units"][8]["records"] == []


def test_text_report_formats_every_requested_field() -> None:
    report = reconcile(
        *scenario_fixture("resume"),
        completeness=CompletenessReport(attempt_history=EvidenceLevel.OBSERVED),
    )

    lines = format_text(report).splitlines()

    assert lines[:8] == [
        "evalledger accounting report",
        "total_intended: 10",
        "scored: 10",
        "duplicates_removed: 5",
        "SCORED_CORRECT: 6",
        "SCORED_INCORRECT: 4",
        "FAILED: 0",
        "UNSCORED: 0",
    ]
    assert lines[8:14] == [
        "UNOBSERVED: 0",
        "scored_accuracy: 60.00% (3/5)",
        "coverage: 100.00% (1/1)",
        "zero_policy_accuracy: 60.00% (3/5)",
        "missing_outcome_bounds: [60.00% (3/5), 60.00% (3/5)]",
        "completeness:",
    ]
    assert lines[14:19] == [
        "  manifest: observed",
        "  accounting: derived",
        "  attempt_history: observed",
        "  cache_provenance: unknown",
        "  run_lineage: unknown",
    ]


def test_empty_report_serializes_undefined_metrics_as_null() -> None:
    report = reconcile([], [])

    parsed = json.loads(format_json(report))

    assert parsed["metrics"] == {
        "scored_accuracy": None,
        "coverage": None,
        "zero_policy_accuracy": None,
        "missing_outcome_bounds": None,
    }
    assert format_text(report).count("undefined (zero denominator)") == 4
    assert "NaN" not in format_json(report)


def test_json_preserves_typed_ids_and_all_duplicate_sources() -> None:
    manifest, records = scenario_fixture("clean")
    numeric = replace(manifest[0], sample_id=1)
    record = replace(records[0], sample_id=1)
    report = reconcile([numeric], [record, replace(record, source="copy.jsonl:1")])

    parsed = json.loads(format_json(report))

    assert type(parsed["units"][0]["sample_id"]) is int
    assert parsed["units"][0]["sample_id"] == 1
    assert [item["source"] for item in parsed["units"][0]["records"]] == [
        "run-1.jsonl:1",
        "copy.jsonl:1",
    ]
