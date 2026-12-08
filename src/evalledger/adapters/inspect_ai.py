"""Adapter for Inspect 0.3.295's version-2 logs, via its supported reader."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Protocol, runtime_checkable

from evalledger.adapters import AdapterError
from evalledger.adapters._common import binary_state
from evalledger.models import (
    CompletenessReport,
    EvidenceLevel,
    IntegrityError,
    ObservedRecord,
)
from evalledger.serialization import (
    JSONValue,
    canonical_hash,
    json_value,
    parse_epoch,
    parse_sample_id,
    require_list,
    require_object,
    require_string,
)

INSPECT_VERSION = "0.3.295"


@runtime_checkable
class _LogModel(Protocol):
    def model_dump(self, *, mode: str) -> object: ...


def _read_log(path: Path) -> dict[str, JSONValue]:
    try:
        installed = metadata.version("inspect-ai")
    except metadata.PackageNotFoundError as exc:
        raise AdapterError(
            "Inspect adapter requires the optional extra; "
            "from this project's source: pip install '.[inspect]'"
        ) from exc
    if installed != INSPECT_VERSION:
        raise AdapterError(
            f"Inspect adapter requires inspect-ai=={INSPECT_VERSION}; found {installed}"
        )
    try:
        module = importlib.import_module("inspect_ai.log")
    except ImportError as exc:
        raise AdapterError(f"Unable to import the Inspect reader: {exc}") from exc
    reader: object = getattr(module, "read_eval_log", None)
    if not callable(reader):
        raise AdapterError("inspect_ai.log.read_eval_log is not callable")
    log: object = reader(str(path), resolve_attachments=True)
    if not isinstance(log, _LogModel):
        raise AdapterError(f"{path}: Inspect reader did not return an EvalLog model")
    return require_object(json_value(log.model_dump(mode="json")), source=str(path))


def sample_content_hash(
    input: JSONValue, target: JSONValue, choices: JSONValue = None
) -> str:
    """Use this same payload on intended dataset samples before execution."""
    return canonical_hash({"input": input, "target": target, "choices": choices})


def _record(sample: dict[str, JSONValue], source: str, scorer: str) -> ObservedRecord:
    sample_id = parse_sample_id(sample.get("id"), source=source)
    epoch = parse_epoch(sample.get("epoch"), source=source)
    if sample.get("invalidation") is not None:
        raise IntegrityError(
            "invalidated_record",
            (sample_id, epoch),
            "invalidated Inspect sample requires explicit lineage resolution",
            (source,),
        )
    if "input" not in sample or "target" not in sample:
        raise AdapterError(f"{source}: sample requires input and target")
    scores_value = sample.get("scores")
    scores = (
        require_object(scores_value, source=f"{source}:scores")
        if scores_value is not None
        else {}
    )
    selected = scores.get(scorer)
    score = (
        require_object(selected, source=f"{source}:scores[{scorer!r}]").get("value")
        if selected is not None
        else None
    )
    uuid_value = sample.get("uuid")
    uuid = (
        require_string(uuid_value, source=f"{source}:uuid")
        if uuid_value is not None
        else None
    )
    payload = {
        key: value for key, value in sample.items() if key not in {"uuid", "scores"}
    }
    payload["scores"] = {scorer: selected}
    return ObservedRecord(
        sample_id=sample_id,
        content_hash=sample_content_hash(
            sample["input"], sample["target"], sample.get("choices")
        ),
        epoch=epoch,
        state=binary_state(
            score, inspect_labels=True, failed=sample.get("error") is not None
        ),
        record_hash=canonical_hash(payload),
        uuid=uuid,
        source=source,
        state_evidence=EvidenceLevel.DERIVED,
    )


def load_inspect_records(
    log_paths: Iterable[str | Path], *, scorer_name: str
) -> tuple[list[ObservedRecord], CompletenessReport]:
    """Load one metric view; competing retry outcomes remain blocking in the core.

    OBSERVED attempt_history means every supplied sample has recorded events.
    It does not assert that SDK/HTTP retries are exhaustively represented.
    """
    require_string(scorer_name, source="scorer_name")
    paths = tuple(Path(path) for path in log_paths)
    if not paths:
        raise AdapterError("at least one Inspect log path is required")
    records: list[ObservedRecord] = []
    events_present: list[bool] = []
    experiment: str | None = None
    for path in paths:
        log = _read_log(path)
        if type(log.get("version")) is not int or log["version"] != 2:
            raise AdapterError(
                f"{path}: only Inspect log schema version 2 is supported"
            )
        spec = require_object(log.get("eval"), source=f"{path}:eval")
        signature = canonical_hash(
            {
                key: spec.get(key)
                for key in (
                    "task",
                    "task_version",
                    "task_args",
                    "dataset",
                    "model",
                    "model_args",
                    "model_generate_config",
                    "config",
                )
            }
        )
        if experiment is not None and signature != experiment:
            raise AdapterError(
                f"{path}: incompatible Inspect experiment configurations"
            )
        experiment = signature
        samples_value = log.get("samples")
        samples = (
            require_list(samples_value, source=f"{path}:samples")
            if samples_value is not None
            else []
        )
        if not samples:
            events_present.append(False)
        for index, value in enumerate(samples):
            source = f"{path}:samples[{index}]"
            sample = require_object(value, source=source)
            events = sample.get("events")
            events_present.append(
                bool(require_list(events, source=f"{source}:events"))
                if events is not None
                else False
            )
            records.append(_record(sample, source, scorer_name))
    return records, CompletenessReport(
        attempt_history=(
            EvidenceLevel.OBSERVED
            if events_present and all(events_present)
            else EvidenceLevel.UNKNOWN
        )
    )
