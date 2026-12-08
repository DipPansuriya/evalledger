from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from typing import TypedDict

import pytest

from evalledger import (
    AccountingState,
    CompletenessReport,
    EvidenceLevel,
    IntegrityError,
    ManifestUnit,
    ObservedRecord,
    reconcile,
)


class RecordChange(TypedDict, total=False):
    state: AccountingState
    record_hash: str
    uuid: str


@pytest.fixture
def unit() -> ManifestUnit:
    return ManifestUnit("s1", sha256(b"input-and-target").hexdigest())


@pytest.fixture
def record(unit: ManifestUnit) -> ObservedRecord:
    return ObservedRecord(
        sample_id=unit.sample_id,
        content_hash=unit.content_hash,
        state=AccountingState.SCORED_CORRECT,
        record_hash=sha256(b"execution-content").hexdigest(),
        source="first.jsonl:1",
        uuid="execution-1",
    )


def test_empty_manifest_has_undefined_metrics() -> None:
    report = reconcile([], [])

    assert report.total == report.scored == report.duplicates_removed == 0
    assert report.units == ()
    assert report.counts == dict.fromkeys(AccountingState, 0)
    assert report.scored_accuracy is None
    assert report.coverage is None
    assert report.zero_policy_accuracy is None
    assert report.missing_outcome_bounds is None


@pytest.mark.parametrize(
    ("state", "accuracy", "coverage", "bounds"),
    [
        (None, None, Fraction(0), (Fraction(0), Fraction(1))),
        (AccountingState.FAILED, None, Fraction(0), (Fraction(0), Fraction(1))),
        (AccountingState.UNSCORED, None, Fraction(0), (Fraction(0), Fraction(1))),
        (
            AccountingState.SCORED_INCORRECT,
            Fraction(0),
            Fraction(1),
            (Fraction(0), Fraction(0)),
        ),
    ],
)
def test_single_unit_metric_boundaries(
    unit: ManifestUnit,
    record: ObservedRecord,
    state: AccountingState | None,
    accuracy: Fraction | None,
    coverage: Fraction,
    bounds: tuple[Fraction, Fraction],
) -> None:
    records = [] if state is None else [replace(record, state=state)]

    report = reconcile([unit], records)

    expected_state = state if state is not None else AccountingState.UNOBSERVED
    assert report.units[0].state is expected_state
    assert report.counts[expected_state] == 1
    assert report.scored_accuracy == accuracy
    assert report.coverage == coverage
    assert report.zero_policy_accuracy == Fraction(0)
    assert report.missing_outcome_bounds == bounds
    assert report.units[0].state_evidence is (
        EvidenceLevel.DERIVED if state is None else EvidenceLevel.OBSERVED
    )


@pytest.mark.parametrize("changed_content", [False, True])
def test_duplicate_manifest_is_blocking(
    unit: ManifestUnit, changed_content: bool
) -> None:
    duplicate = (
        replace(unit, content_hash=sha256(b"different-input").hexdigest())
        if changed_content
        else unit
    )

    with pytest.raises(IntegrityError, match="duplicate_manifest_unit:") as error:
        reconcile([unit, duplicate], [])

    assert error.value.code == "duplicate_manifest_unit"
    assert error.value.key == unit.key


@pytest.mark.parametrize("outside_epoch", [False, True])
def test_unexpected_record_is_blocking(
    unit: ManifestUnit, record: ObservedRecord, outside_epoch: bool
) -> None:
    outside = (
        replace(record, epoch=2) if outside_epoch else replace(record, sample_id="s2")
    )

    with pytest.raises(IntegrityError, match="unexpected_record:") as error:
        reconcile([unit], [outside])

    assert error.value.key == outside.key
    assert error.value.sources == (outside.source,)


def test_content_mismatch_is_blocking(
    unit: ManifestUnit, record: ObservedRecord
) -> None:
    changed = replace(record, content_hash=sha256(b"changed-target").hexdigest())

    with pytest.raises(IntegrityError, match="content_mismatch:") as error:
        reconcile([unit], [changed])

    assert error.value.key == unit.key
    assert error.value.sources == (changed.source,)


@pytest.mark.parametrize(
    ("first_uuid", "second_uuid"),
    [
        ("execution-1", "execution-1"),
        (None, None),
        (None, "execution-1"),
        ("execution-1", None),
    ],
)
def test_identical_copies_are_counted_once_without_losing_evidence(
    unit: ManifestUnit,
    record: ObservedRecord,
    first_uuid: str | None,
    second_uuid: str | None,
) -> None:
    first = replace(record, uuid=first_uuid)
    second = replace(
        record,
        uuid=second_uuid,
        source="second.jsonl:4",
        state_evidence=EvidenceLevel.DERIVED,
    )

    report = reconcile([unit], [first, second])

    assert report.total == report.scored == 1
    assert report.counts[AccountingState.SCORED_CORRECT] == 1
    assert report.scored_accuracy == report.coverage == Fraction(1)
    assert report.duplicates_removed == 1
    assert report.units[0].records == (first, second)
    assert report.units[0].state_evidence is EvidenceLevel.OBSERVED
    assert report.completeness.run_lineage is EvidenceLevel.UNKNOWN


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"state": AccountingState.SCORED_INCORRECT}, "conflicting_outcomes"),
        (
            {"record_hash": sha256(b"different-response").hexdigest()},
            "conflicting_outcomes",
        ),
        ({"uuid": "different-execution"}, "ambiguous_duplicates"),
    ],
)
def test_competing_outcomes_block_even_when_one_dimension_matches(
    unit: ManifestUnit,
    record: ObservedRecord,
    change: RecordChange,
    code: str,
) -> None:
    second = replace(record, source="second.jsonl:1", **change)

    with pytest.raises(IntegrityError, match=f"{code}:") as error:
        reconcile([unit], [record, second])

    assert error.value.code == code
    assert error.value.key == unit.key
    assert error.value.sources == (record.source, second.source)


def test_missing_uuid_cannot_bridge_distinct_executions(
    unit: ManifestUnit, record: ObservedRecord
) -> None:
    records = (
        record,
        replace(record, uuid=None, source="copy.jsonl:1"),
        replace(record, uuid="execution-2", source="other.jsonl:1"),
    )

    for ordering in permutations(records):
        with pytest.raises(IntegrityError, match="ambiguous_duplicates:"):
            reconcile([unit], ordering)


@pytest.mark.parametrize("different_epoch", [False, True])
def test_execution_uuid_cannot_identify_two_units(
    unit: ManifestUnit, record: ObservedRecord, different_epoch: bool
) -> None:
    second_unit = (
        replace(unit, epoch=2) if different_epoch else replace(unit, sample_id="s2")
    )
    second_record = replace(
        record,
        sample_id=second_unit.sample_id,
        epoch=second_unit.epoch,
        source="other.jsonl:1",
    )

    with pytest.raises(IntegrityError, match="uuid_reuse:") as error:
        reconcile([unit, second_unit], [record, second_record])

    assert error.value.key == second_unit.key
    assert error.value.sources == (record.source, second_record.source)


def test_integer_and_string_ids_are_distinct(
    unit: ManifestUnit, record: ObservedRecord
) -> None:
    manifest = [replace(unit, sample_id=1), replace(unit, sample_id="1")]
    records = [
        replace(record, sample_id=1),
        replace(
            record,
            sample_id="1",
            uuid="execution-2",
            state=AccountingState.SCORED_INCORRECT,
            record_hash=sha256(b"string-id-response").hexdigest(),
        ),
    ]

    report = reconcile(manifest, reversed(records))

    assert tuple(item.unit.key for item in report.units) == ((1, 1), ("1", 1))
    assert tuple(item.state for item in report.units) == (
        AccountingState.SCORED_CORRECT,
        AccountingState.SCORED_INCORRECT,
    )
    assert report.total == 2
    assert report.scored_accuracy == Fraction(1, 2)


def test_derived_state_is_not_promoted_to_observed(
    unit: ManifestUnit, record: ObservedRecord
) -> None:
    derived = replace(record, state_evidence=EvidenceLevel.DERIVED)

    report = reconcile([unit], [derived])

    assert report.units[0].state_evidence is EvidenceLevel.DERIVED
    assert report.completeness.accounting is EvidenceLevel.DERIVED


def test_failure_then_success_requires_explicit_lineage_resolution(
    unit: ManifestUnit, record: ObservedRecord
) -> None:
    failed = replace(
        record,
        state=AccountingState.FAILED,
        record_hash=sha256(b"earlier-failed-attempt").hexdigest(),
        source="earlier.jsonl:1",
    )

    for ordering in ((failed, record), (record, failed)):
        with pytest.raises(IntegrityError, match="conflicting_outcomes:"):
            reconcile([unit], ordering)


def test_adapter_completeness_is_preserved(
    unit: ManifestUnit, record: ObservedRecord
) -> None:
    completeness = CompletenessReport(attempt_history=EvidenceLevel.OBSERVED)

    report = reconcile([unit], [record], completeness=completeness)

    assert report.completeness is completeness
    assert report.completeness.attempt_history is EvidenceLevel.OBSERVED
    assert report.completeness.cache_provenance is EvidenceLevel.UNKNOWN
