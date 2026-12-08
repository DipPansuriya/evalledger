"""Immutable normalized evidence for one fixed-population, binary-metric audit."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import TypeAlias

SampleId: TypeAlias = str | int
UnitKey: TypeAlias = tuple[SampleId, int]
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AccountingState(StrEnum):
    SCORED_CORRECT = "SCORED_CORRECT"
    SCORED_INCORRECT = "SCORED_INCORRECT"
    FAILED = "FAILED"
    UNSCORED = "UNSCORED"
    UNOBSERVED = "UNOBSERVED"


class EvidenceLevel(StrEnum):
    OBSERVED = "observed"
    DERIVED = "derived"
    UNKNOWN = "unknown"


def _validate_digest(name: str, value: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def _validate_unit(sample_id: SampleId, epoch: int, content_hash: str) -> None:
    # bool and float keys can alias integer IDs in Python dictionaries.
    if type(sample_id) not in (str, int):
        raise TypeError("sample_id must be a string or integer, not bool or float")
    if isinstance(sample_id, str) and not sample_id.strip():
        raise ValueError("sample_id must not be empty or whitespace-only")
    if type(epoch) is not int or epoch < 1:
        raise ValueError("epoch must be a positive integer, not bool")
    _validate_digest("content_hash", content_hash)


@dataclass(frozen=True, slots=True)
class ManifestUnit:
    """An intended sample/repetition; content_hash binds its input and target."""

    sample_id: SampleId
    content_hash: str
    epoch: int = 1

    def __post_init__(self) -> None:
        _validate_unit(self.sample_id, self.epoch, self.content_hash)

    @property
    def key(self) -> UnitKey:
        return (self.sample_id, self.epoch)


@dataclass(frozen=True, slots=True)
class ObservedRecord:
    """A normalized outcome, not a raw request attempt.

    record_hash fingerprints the underlying execution record, including output,
    score and failure details, but excluding export location and wrapper metadata.
    uuid identifies that execution, not a run, HTTP request or logical sample.
    The adapter must select the experiment's metric and apply score eligibility
    before producing this record.
    """

    sample_id: SampleId
    content_hash: str
    state: AccountingState
    record_hash: str
    source: str
    epoch: int = 1
    uuid: str | None = None
    state_evidence: EvidenceLevel = EvidenceLevel.OBSERVED

    def __post_init__(self) -> None:
        _validate_unit(self.sample_id, self.epoch, self.content_hash)
        _validate_digest("record_hash", self.record_hash)
        if not isinstance(self.state, AccountingState):
            raise TypeError("state must be an AccountingState")
        if self.state is AccountingState.UNOBSERVED:
            raise ValueError(
                "UNOBSERVED is derived from absence, not an observed record"
            )
        if not isinstance(self.state_evidence, EvidenceLevel):
            raise TypeError("state_evidence must be an EvidenceLevel")
        if self.state_evidence is EvidenceLevel.UNKNOWN:
            raise ValueError(
                "an asserted outcome must have observed or derived evidence"
            )
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must identify a nonempty artifact location")
        if self.uuid is not None and (
            not isinstance(self.uuid, str) or not self.uuid.strip()
        ):
            raise ValueError("uuid must be a nonempty execution identifier or None")

    @property
    def key(self) -> UnitKey:
        return (self.sample_id, self.epoch)


@dataclass(frozen=True, slots=True)
class CompletenessReport:
    """Provenance of available evidence, not a guarantee of trace completeness.

    Full sample coverage does not establish attempt, cache or lineage coverage.
    Adapters may supply observed telemetry; this does not establish that every
    HTTP attempt was recorded. Unavailable dimensions remain unknown.
    """

    manifest: EvidenceLevel = EvidenceLevel.OBSERVED
    accounting: EvidenceLevel = EvidenceLevel.DERIVED
    attempt_history: EvidenceLevel = EvidenceLevel.UNKNOWN
    cache_provenance: EvidenceLevel = EvidenceLevel.UNKNOWN
    run_lineage: EvidenceLevel = EvidenceLevel.UNKNOWN

    def __post_init__(self) -> None:
        for value in (
            self.manifest,
            self.accounting,
            self.attempt_history,
            self.cache_provenance,
            self.run_lineage,
        ):
            if not isinstance(value, EvidenceLevel):
                raise TypeError("completeness fields must be EvidenceLevel values")


@dataclass(frozen=True, slots=True)
class ReconciledUnit:
    unit: ManifestUnit
    state: AccountingState
    state_evidence: EvidenceLevel
    records: tuple[ObservedRecord, ...]


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """Exact ratios; None means the metric has a zero denominator."""

    units: tuple[ReconciledUnit, ...]
    counts: Mapping[AccountingState, int]
    duplicates_removed: int
    scored_accuracy: Fraction | None
    coverage: Fraction | None
    zero_policy_accuracy: Fraction | None
    missing_outcome_bounds: tuple[Fraction, Fraction] | None
    completeness: CompletenessReport

    @property
    def total(self) -> int:
        return len(self.units)

    @property
    def scored(self) -> int:
        return (
            self.counts[AccountingState.SCORED_CORRECT]
            + self.counts[AccountingState.SCORED_INCORRECT]
        )


class IntegrityError(ValueError):
    """Blocking violation: no definitive report is returned."""

    def __init__(
        self,
        code: str,
        key: UnitKey,
        message: str,
        sources: tuple[str, ...] = (),
    ) -> None:
        self.code = code
        self.key = key
        self.sources = sources
        super().__init__(f"{code}: {message} (unit={key!r})")
