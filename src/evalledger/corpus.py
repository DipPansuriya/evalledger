"""Ten deterministic normalized-evidence fixtures, not a live HTTP simulator."""

from dataclasses import replace
from hashlib import sha256

from evalledger.models import AccountingState, ManifestUnit, ObservedRecord

SCENARIOS = (
    "clean",
    "benign_retries",
    "export_loss",
    "timeouts",
    "retry_selection",
    "fail_fast",
    "resume",
    "unscored",
    "multiplicity",
    "mixed_cache",
)


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def clean_fixture(
    epochs: int = 1,
) -> tuple[list[ManifestUnit], list[ObservedRecord]]:
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    manifest = [
        ManifestUnit(f"s{i}", _digest(f"input-and-target-{i}"), epoch=epoch)
        for epoch in range(1, epochs + 1)
        for i in range(1, 11)
    ]
    records = [
        ObservedRecord(
            sample_id=unit.sample_id,
            content_hash=unit.content_hash,
            epoch=unit.epoch,
            state=(
                AccountingState.SCORED_CORRECT
                if index % 10 < 6
                else AccountingState.SCORED_INCORRECT
            ),
            record_hash=_digest(f"execution-{unit.epoch}-{unit.sample_id}"),
            uuid=f"execution-{unit.epoch}-{unit.sample_id}",
            source=f"run-{unit.epoch}.jsonl:{index % 10 + 1}",
        )
        for index, unit in enumerate(manifest)
    ]
    return manifest, records


def scenario_fixture(
    scenario: str,
) -> tuple[list[ManifestUnit], list[ObservedRecord]]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown fixture: {scenario}")
    manifest, records = clean_fixture(epochs=2 if scenario == "multiplicity" else 1)
    if scenario == "export_loss":
        return manifest, records[:8]
    if scenario == "timeouts":
        records[6:] = [
            replace(
                record,
                state=AccountingState.FAILED,
                record_hash=_digest(f"timeout-{record.sample_id}"),
            )
            for record in records[6:]
        ]
    elif scenario == "retry_selection":
        records[6:] = [
            replace(
                record,
                state=AccountingState.SCORED_CORRECT,
                record_hash=_digest(f"short-correct-retry-{record.sample_id}"),
            )
            for record in records[6:]
        ]
    elif scenario == "resume":
        records = records[:5] + [
            replace(record, source=f"resumed.jsonl:{i}")
            for i, record in enumerate(records, start=1)
        ]
    elif scenario == "unscored":
        records[4:6] = [
            replace(
                record,
                state=AccountingState.UNSCORED,
                record_hash=_digest(f"no-score-{record.sample_id}"),
            )
            for record in records[4:6]
        ]
    elif scenario == "fail_fast":
        records = records[:4] + [
            replace(
                records[4],
                state=AccountingState.FAILED,
                record_hash=_digest("s5-three-attempts-exhausted"),
            )
        ]
    elif scenario in ("benign_retries", "mixed_cache"):
        for index in (0, 6):
            records[index] = replace(
                records[index],
                record_hash=_digest(f"{scenario}-{records[index].sample_id}"),
                source=f"{scenario}.jsonl:{index + 1}",
            )
    return manifest, records
