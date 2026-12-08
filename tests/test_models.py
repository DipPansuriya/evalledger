from dataclasses import replace
from hashlib import sha256

import pytest

from evalledger import (
    AccountingState,
    CompletenessReport,
    EvidenceLevel,
    ManifestUnit,
    ObservedRecord,
)

DIGEST = sha256(b"fixture-content").hexdigest()


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("sample_id", True, TypeError, "sample_id must be"),
        ("sample_id", 1.0, TypeError, "sample_id must be"),
        ("sample_id", None, TypeError, "sample_id must be"),
        ("sample_id", [], TypeError, "sample_id must be"),
        ("sample_id", "", ValueError, "sample_id must not be empty"),
        ("epoch", 0, ValueError, "epoch must be a positive integer"),
        ("epoch", -1, ValueError, "epoch must be a positive integer"),
        ("epoch", True, ValueError, "epoch must be a positive integer"),
        ("epoch", 1.0, ValueError, "epoch must be a positive integer"),
        ("content_hash", "not-a-digest", ValueError, "content_hash must be"),
    ],
)
def test_invalid_unit_identity_is_rejected_by_both_input_models(
    field: str, value: object, error: type[Exception], message: str
) -> None:
    unit = ManifestUnit("s1", DIGEST)
    record = ObservedRecord(
        "s1", DIGEST, AccountingState.SCORED_CORRECT, DIGEST, "fixture.jsonl:1"
    )

    for item in (unit, record):
        with pytest.raises(error, match=message):
            # Deliberately violate input types to exercise runtime validation.
            replace(item, **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("state", "SCORED_CORRECT", TypeError, "state must be an AccountingState"),
        (
            "state",
            AccountingState.UNOBSERVED,
            ValueError,
            "UNOBSERVED is derived from absence",
        ),
        (
            "state_evidence",
            "observed",
            TypeError,
            "state_evidence must be an EvidenceLevel",
        ),
        (
            "state_evidence",
            EvidenceLevel.UNKNOWN,
            ValueError,
            "an asserted outcome must have observed or derived evidence",
        ),
        ("record_hash", "", ValueError, "record_hash must be"),
        ("record_hash", DIGEST.upper(), ValueError, "record_hash must be"),
        ("source", " ", ValueError, "source must identify"),
        ("uuid", "", ValueError, "uuid must be a nonempty execution identifier"),
    ],
)
def test_invalid_outcome_or_provenance_is_rejected(
    field: str, value: object, error: type[Exception], message: str
) -> None:
    record = ObservedRecord(
        "s1", DIGEST, AccountingState.SCORED_CORRECT, DIGEST, "fixture.jsonl:1"
    )

    with pytest.raises(error, match=message):
        # Deliberately violate input types to exercise runtime validation.
        replace(record, **{field: value})  # type: ignore[arg-type]


def test_completeness_rejects_untyped_provenance() -> None:
    with pytest.raises(TypeError, match="completeness fields must be EvidenceLevel"):
        CompletenessReport(attempt_history="observed")  # type: ignore[arg-type]
