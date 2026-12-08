"""Reconcile a fixed manifest without guessing retry lineage or missing scores."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from types import MappingProxyType

from evalledger.models import (
    AccountingState,
    CompletenessReport,
    EvidenceLevel,
    IntegrityError,
    ManifestUnit,
    ObservedRecord,
    ReconciledUnit,
    ReconciliationReport,
    UnitKey,
)


def _resolve(unit: ManifestUnit, records: tuple[ObservedRecord, ...]) -> ReconciledUnit:
    if not records:
        return ReconciledUnit(
            unit=unit,
            state=AccountingState.UNOBSERVED,
            state_evidence=EvidenceLevel.DERIVED,
            records=(),
        )

    sources = tuple(record.source for record in records)
    if len({(record.state, record.record_hash) for record in records}) != 1:
        raise IntegrityError(
            "conflicting_outcomes",
            unit.key,
            "records disagree on state or execution content",
            sources,
        )

    # Check the whole group: a UUID-less copy must not bridge two distinct UUIDs.
    if len({record.uuid for record in records if record.uuid is not None}) > 1:
        raise IntegrityError(
            "ambiguous_duplicates",
            unit.key,
            "distinct executions compete for one manifest unit",
            sources,
        )

    evidence = (
        EvidenceLevel.OBSERVED
        if any(record.state_evidence is EvidenceLevel.OBSERVED for record in records)
        else EvidenceLevel.DERIVED
    )
    return ReconciledUnit(
        unit=unit,
        state=records[0].state,
        state_evidence=evidence,
        records=records,
    )


def reconcile(
    manifest: Iterable[ManifestUnit],
    records: Iterable[ObservedRecord],
    *,
    completeness: CompletenessReport | None = None,
) -> ReconciliationReport:
    """Audit one fixed experiment, selected binary metric, and scoring policy.

    Both iterables are consumed once. Manifest order determines report order.
    Exact execution-content copies may be deduplicated when their known UUIDs
    agree. Different UUIDs block even if their scores and content match.
    Attempts requiring successor selection must be resolved by a lineage-aware
    adapter before calling this function; there is no last-write-wins policy.
    """
    intended: dict[UnitKey, ManifestUnit] = {}
    for unit in manifest:
        if unit.key in intended:
            raise IntegrityError(
                "duplicate_manifest_unit",
                unit.key,
                "the manifest declares the same sample/epoch more than once",
            )
        intended[unit.key] = unit

    grouped: dict[UnitKey, list[ObservedRecord]] = {}
    uuid_owners: dict[str, ObservedRecord] = {}
    for record in records:
        matched_unit = intended.get(record.key)
        if matched_unit is None:
            raise IntegrityError(
                "unexpected_record",
                record.key,
                "record is outside the intended population",
                (record.source,),
            )
        if record.content_hash != matched_unit.content_hash:
            raise IntegrityError(
                "content_mismatch",
                record.key,
                "record input/target digest differs from the manifest",
                (record.source,),
            )
        if record.uuid is not None:
            owner = uuid_owners.get(record.uuid)
            if owner is not None and owner.key != record.key:
                raise IntegrityError(
                    "uuid_reuse",
                    record.key,
                    "one execution UUID identifies different manifest units",
                    (owner.source, record.source),
                )
            uuid_owners[record.uuid] = record
        grouped.setdefault(record.key, []).append(record)

    units = tuple(
        _resolve(unit, tuple(grouped.get(key, ()))) for key, unit in intended.items()
    )
    counter = Counter(unit.state for unit in units)
    counts = MappingProxyType({state: counter[state] for state in AccountingState})
    total = len(units)
    correct = counts[AccountingState.SCORED_CORRECT]
    incorrect = counts[AccountingState.SCORED_INCORRECT]
    scored = correct + incorrect
    return ReconciliationReport(
        units=units,
        counts=counts,
        duplicates_removed=sum(len(group) - 1 for group in grouped.values()),
        scored_accuracy=Fraction(correct, scored) if scored else None,
        coverage=Fraction(scored, total) if total else None,
        zero_policy_accuracy=Fraction(correct, total) if total else None,
        missing_outcome_bounds=(
            (Fraction(correct, total), Fraction(total - incorrect, total))
            if total
            else None
        ),
        completeness=completeness if completeness is not None else CompletenessReport(),
    )
