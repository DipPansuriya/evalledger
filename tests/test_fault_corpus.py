"""Accounting fixtures with predefined outcomes, not simulated provider evidence."""

from dataclasses import replace
from fractions import Fraction

import pytest

from evalledger import (
    AccountingState,
    EvidenceLevel,
    reconcile,
)
from evalledger.corpus import SCENARIOS, clean_fixture, scenario_fixture

C = AccountingState.SCORED_CORRECT
W = AccountingState.SCORED_INCORRECT
F = AccountingState.FAILED
U = AccountingState.UNSCORED
M = AccountingState.UNOBSERVED
STATES = {"C": C, "W": W, "F": F, "U": U, "M": M}


@pytest.mark.parametrize(
    (
        "scenario",
        "expected_states",
        "accuracy",
        "coverage",
        "zero_policy",
        "bounds",
        "denominator_gap",
        "duplicates",
    ),
    [
        pytest.param(
            "clean",
            "CCCCCCWWWW",
            Fraction(3, 5),
            Fraction(1),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(3, 5)),
            Fraction(0),
            0,
            id="clean-control",
        ),
        pytest.param(
            "benign_retries",
            "CCCCCCWWWW",
            Fraction(3, 5),
            Fraction(1),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(3, 5)),
            Fraction(0),
            0,
            id="benign-retries",
        ),
        pytest.param(
            "export_loss",
            "CCCCCCWWMM",
            Fraction(3, 4),
            Fraction(4, 5),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(4, 5)),
            Fraction(3, 20),
            0,
            id="silent-export-loss",
        ),
        pytest.param(
            "timeouts",
            "CCCCCCFFFF",
            Fraction(1),
            Fraction(3, 5),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(1)),
            Fraction(2, 5),
            0,
            id="length-correlated-timeouts",
        ),
        pytest.param(
            "retry_selection",
            "CCCCCCCCCC",
            Fraction(1),
            Fraction(1),
            Fraction(1),
            (Fraction(1), Fraction(1)),
            Fraction(0),
            0,
            id="retry-induced-response-selection",
        ),
        pytest.param(
            "resume",
            "CCCCCCWWWW",
            Fraction(3, 5),
            Fraction(1),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(3, 5)),
            Fraction(0),
            5,
            id="resume-duplication",
        ),
        pytest.param(
            "fail_fast",
            "CCCCFMMMMM",
            Fraction(1),
            Fraction(2, 5),
            Fraction(2, 5),
            (Fraction(2, 5), Fraction(1)),
            Fraction(3, 5),
            0,
            id="exhaustion-and-fail-fast",
        ),
        pytest.param(
            "unscored",
            "CCCCUUWWWW",
            Fraction(1, 2),
            Fraction(4, 5),
            Fraction(2, 5),
            (Fraction(2, 5), Fraction(3, 5)),
            Fraction(1, 10),
            0,
            id="outputs-without-scores",
        ),
        pytest.param(
            "multiplicity",
            "CCCCCCWWWWCCCCCCWWWW",
            Fraction(3, 5),
            Fraction(1),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(3, 5)),
            Fraction(0),
            0,
            id="legitimate-repetitions",
        ),
        pytest.param(
            "mixed_cache",
            "CCCCCCWWWW",
            Fraction(3, 5),
            Fraction(1),
            Fraction(3, 5),
            (Fraction(3, 5), Fraction(3, 5)),
            Fraction(0),
            0,
            id="mixed-cache-control",
        ),
    ],
)
def test_fault_corpus(
    scenario: str,
    expected_states: str,
    accuracy: Fraction,
    coverage: Fraction,
    zero_policy: Fraction,
    bounds: tuple[Fraction, Fraction],
    denominator_gap: Fraction,
    duplicates: int,
) -> None:
    manifest, records = scenario_fixture(scenario)

    report = reconcile(iter(manifest), iter(records))

    assert tuple(unit.unit.key for unit in report.units) == tuple(
        unit.key for unit in manifest
    )
    assert tuple(unit.state for unit in report.units) == tuple(
        STATES[code] for code in expected_states
    )
    assert report.counts == {
        state: expected_states.count(code) for code, state in STATES.items()
    }
    assert sum(report.counts.values()) == report.total == len(expected_states)
    assert report.scored == expected_states.count("C") + expected_states.count("W")
    assert report.scored_accuracy == accuracy
    assert report.coverage == coverage
    assert report.zero_policy_accuracy == zero_policy
    assert report.missing_outcome_bounds == bounds
    assert report.scored_accuracy - report.zero_policy_accuracy == denominator_gap
    assert report.duplicates_removed == duplicates
    assert report.completeness.cache_provenance is EvidenceLevel.UNKNOWN


def test_resume_duplicate_weighting_and_provenance() -> None:
    manifest, records = scenario_fixture("resume")
    naive_accuracy = Fraction(
        sum(record.state is C for record in records), len(records)
    )

    report = reconcile(manifest, records)

    assert naive_accuracy == Fraction(11, 15)
    assert report.scored_accuracy == Fraction(3, 5)
    assert naive_accuracy - report.scored_accuracy == Fraction(2, 15)
    assert tuple(record.source for record in report.units[0].records) == (
        "run-1.jsonl:1",
        "resumed.jsonl:1",
    )
    assert len(report.units[5].records) == 1


def test_full_coverage_does_not_identify_retry_selection() -> None:
    baseline = reconcile(*clean_fixture())
    report = reconcile(*scenario_fixture("retry_selection"))

    assert baseline.scored_accuracy == Fraction(3, 5)
    assert report.scored_accuracy == Fraction(1)
    assert report.scored_accuracy - baseline.scored_accuracy == Fraction(2, 5)
    assert report.coverage == Fraction(1)
    assert report.missing_outcome_bounds == (Fraction(1), Fraction(1))
    assert report.completeness.attempt_history is EvidenceLevel.UNKNOWN
    assert report.completeness.cache_provenance is EvidenceLevel.UNKNOWN
    assert report.completeness.run_lineage is EvidenceLevel.UNKNOWN


def test_filter_views_are_audited_separately() -> None:
    manifest, first_filter = clean_fixture(epochs=2)
    second_filter = [
        replace(record, source=f"second-filter:{i}")
        for i, record in enumerate(first_filter, start=1)
    ]

    first = reconcile(manifest, first_filter)
    second = reconcile(manifest, second_filter)

    assert len(first_filter) + len(second_filter) == 40
    assert first.total == second.total == 20
    assert first.counts[C] == second.counts[C] == 12
    assert first.counts[W] == second.counts[W] == 8
    assert first.scored_accuracy == second.scored_accuracy == Fraction(3, 5)
    assert first.duplicates_removed == second.duplicates_removed == 0


def test_corpus_fixtures_are_fresh_on_each_call() -> None:
    for name in SCENARIOS:
        expected = scenario_fixture(name)
        manifest, records = scenario_fixture(name)
        manifest.clear()
        records.clear()
        assert scenario_fixture(name) == expected


@pytest.mark.parametrize("epochs", [0, -1, True])
def test_invalid_repetition_count_is_rejected(epochs: int) -> None:
    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        clean_fixture(epochs)


def test_unknown_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown fixture"):
        scenario_fixture("not-a-scenario")
