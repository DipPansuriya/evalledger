import importlib
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from types import ModuleType

import pytest

from evalledger import (
    AccountingState,
    EvidenceLevel,
    IntegrityError,
    ManifestUnit,
    reconcile,
)
from evalledger.adapters import AdapterError
from evalledger.adapters import inspect_ai as adapter
from evalledger.serialization import JSONValue


@dataclass(slots=True)
class LogModel:
    payload: dict[str, JSONValue]

    def model_dump(self, *, mode: str) -> object:
        assert mode == "json"
        return deepcopy(self.payload)


@dataclass(slots=True)
class Reader:
    logs: dict[str, dict[str, JSONValue]] = field(default_factory=dict)
    calls: list[tuple[str, bool]] = field(default_factory=list)

    def read_eval_log(self, path: str, *, resolve_attachments: bool) -> LogModel:
        self.calls.append((path, resolve_attachments))
        return LogModel(self.logs[path])


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> Reader:
    reader = Reader()
    module = ModuleType("inspect_ai.log")
    monkeypatch.setattr(module, "read_eval_log", reader.read_eval_log, raising=False)
    monkeypatch.setitem(sys.modules, "inspect_ai.log", module)
    original_version = metadata.version

    def version(name: str) -> str:
        return (
            adapter.INSPECT_VERSION if name == "inspect-ai" else original_version(name)
        )

    monkeypatch.setattr(metadata, "version", version)
    return reader


@pytest.fixture
def sample() -> dict[str, JSONValue]:
    return {
        "id": "s1",
        "epoch": 2,
        "input": "Q",
        "target": "A",
        "choices": None,
        "uuid": "sample-execution-1",
        "scores": {"accuracy": {"value": "C"}},
        "output": {"model": "mock", "choices": []},
        "error": None,
        "events": [{"event": "info", "data": "sample started"}],
    }


def log(samples: list[JSONValue] | None) -> dict[str, JSONValue]:
    return {
        "version": 2,
        "eval": {"task": "synthetic", "model": "mock", "config": {"epochs": 2}},
        "samples": samples,
    }


def test_public_reader_is_used_with_attachments_and_identity_preserved(
    reader: Reader,
    sample: dict[str, JSONValue],
) -> None:
    reader.logs["run.eval"] = log([sample])
    expected_hash = sha256(b'{"choices":null,"input":"Q","target":"A"}').hexdigest()

    records, completeness = adapter.load_inspect_records(
        [Path("run.eval")], scorer_name="accuracy"
    )
    report = reconcile(
        [ManifestUnit("s1", expected_hash, epoch=2)], records, completeness=completeness
    )

    assert reader.calls == [("run.eval", True)]
    assert records[0].key == ("s1", 2)
    assert records[0].uuid == "sample-execution-1"
    assert records[0].content_hash == expected_hash
    assert report.scored_accuracy == 1
    assert completeness.attempt_history is EvidenceLevel.OBSERVED
    assert completeness.cache_provenance is EvidenceLevel.UNKNOWN
    assert completeness.run_lineage is EvidenceLevel.UNKNOWN


@pytest.mark.parametrize(
    ("score", "error", "expected"),
    [
        (1, None, AccountingState.SCORED_CORRECT),
        (0.0, None, AccountingState.SCORED_INCORRECT),
        (True, None, AccountingState.SCORED_CORRECT),
        (False, None, AccountingState.SCORED_INCORRECT),
        ("I", None, AccountingState.SCORED_INCORRECT),
        ("P", None, AccountingState.UNSCORED),
        (0.5, None, AccountingState.UNSCORED),
        (None, None, AccountingState.UNSCORED),
        ({"partial": 1}, None, AccountingState.UNSCORED),
        (None, {"message": "timeout"}, AccountingState.FAILED),
        ("C", {"message": "scored after error"}, AccountingState.SCORED_CORRECT),
    ],
)
def test_score_mapping_and_explicit_failure(
    reader: Reader,
    sample: dict[str, JSONValue],
    score: JSONValue,
    error: JSONValue,
    expected: AccountingState,
) -> None:
    reader.logs["run.eval"] = log(
        [
            {
                **sample,
                "scores": {"accuracy": {"value": score}},
                "error": error,
            }
        ]
    )

    records, _ = adapter.load_inspect_records(["run.eval"], scorer_name="accuracy")

    assert records[0].state is expected


@pytest.mark.parametrize("scores", [None, {}, {"other": {"value": 1}}])
def test_absent_selected_score_is_unscored(
    reader: Reader,
    sample: dict[str, JSONValue],
    scores: JSONValue,
) -> None:
    reader.logs["run.eval"] = log([{**sample, "scores": scores}])

    records, _ = adapter.load_inspect_records(["run.eval"], scorer_name="accuracy")

    assert records[0].state is AccountingState.UNSCORED


@pytest.mark.parametrize("events", [None, []])
def test_partial_event_coverage_does_not_claim_observed_history(
    reader: Reader,
    sample: dict[str, JSONValue],
    events: JSONValue,
) -> None:
    reader.logs["run.eval"] = log(
        [
            sample,
            {**sample, "id": "s2", "uuid": "execution-2", "events": events},
        ]
    )

    _, completeness = adapter.load_inspect_records(["run.eval"], scorer_name="accuracy")

    assert completeness.attempt_history is EvidenceLevel.UNKNOWN


@pytest.mark.parametrize("samples", [None, []])
def test_no_logged_samples_remains_unknown(
    reader: Reader,
    samples: list[JSONValue] | None,
) -> None:
    reader.logs["run.eval"] = log(samples)

    records, completeness = adapter.load_inspect_records(
        ["run.eval"], scorer_name="accuracy"
    )

    assert records == []
    assert completeness.attempt_history is EvidenceLevel.UNKNOWN


def test_reused_sample_deduplicates_but_distinct_execution_blocks(
    reader: Reader,
    sample: dict[str, JSONValue],
) -> None:
    reader.logs["first.eval"] = log([sample])
    reader.logs["second.eval"] = log([sample])
    records, _ = adapter.load_inspect_records(
        ["first.eval", "second.eval"], scorer_name="accuracy"
    )
    manifest = [ManifestUnit("s1", records[0].content_hash, epoch=2)]

    assert reconcile(manifest, records).duplicates_removed == 1
    reader.logs["second.eval"] = log([{**sample, "uuid": "other-execution"}])
    records, _ = adapter.load_inspect_records(
        ["first.eval", "second.eval"], scorer_name="accuracy"
    )
    with pytest.raises(IntegrityError, match="ambiguous_duplicates:"):
        reconcile(manifest, records)


def test_changed_response_or_invalidated_sample_is_not_hidden(
    reader: Reader,
    sample: dict[str, JSONValue],
) -> None:
    reader.logs["first.eval"] = log([sample])
    reader.logs["second.eval"] = log([{**sample, "output": {"response": "different"}}])
    records, _ = adapter.load_inspect_records(
        ["first.eval", "second.eval"], scorer_name="accuracy"
    )
    with pytest.raises(IntegrityError, match="conflicting_outcomes:"):
        reconcile([ManifestUnit("s1", records[0].content_hash, epoch=2)], records)
    reader.logs["invalid.eval"] = log(
        [{**sample, "invalidation": {"reason": "bad run"}}]
    )
    with pytest.raises(IntegrityError, match="invalidated_record:"):
        adapter.load_inspect_records(["invalid.eval"], scorer_name="accuracy")


def test_mixed_experiment_configurations_are_rejected(
    reader: Reader,
    sample: dict[str, JSONValue],
) -> None:
    reader.logs["first.eval"] = log([sample])
    reader.logs["second.eval"] = {**log([sample]), "eval": {"model": "different"}}

    with pytest.raises(AdapterError, match="incompatible Inspect experiment"):
        adapter.load_inspect_records(
            ["first.eval", "second.eval"], scorer_name="accuracy"
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", True), ("epoch", 0), ("scores", []), ("events", "missing"), ("uuid", "")],
)
def test_malformed_sample_is_rejected(
    reader: Reader,
    sample: dict[str, JSONValue],
    field: str,
    value: JSONValue,
) -> None:
    reader.logs["bad.eval"] = log([{**sample, field: value}])

    with pytest.raises(ValueError, match="bad.eval"):
        adapter.load_inspect_records(["bad.eval"], scorer_name="accuracy")


def test_missing_input_is_not_hashed_as_null(
    reader: Reader,
    sample: dict[str, JSONValue],
) -> None:
    sample.pop("input")
    reader.logs["bad.eval"] = log([sample])

    with pytest.raises(AdapterError, match="requires input and target"):
        adapter.load_inspect_records(["bad.eval"], scorer_name="accuracy")


def test_unsupported_schema_is_rejected(reader: Reader) -> None:
    reader.logs["bad.eval"] = {**log([]), "version": 99}

    with pytest.raises(AdapterError, match="only Inspect log schema version 2"):
        adapter.load_inspect_records(["bad.eval"], scorer_name="accuracy")


def test_missing_extra_has_an_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    with pytest.raises(AdapterError, match="optional extra"):
        adapter.load_inspect_records(["run.eval"], scorer_name="accuracy")


def test_wrong_reader_version_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metadata, "version", lambda name: "0.3.1")

    with pytest.raises(AdapterError, match="requires inspect-ai==0.3.295"):
        adapter.load_inspect_records(["run.eval"], scorer_name="accuracy")


def test_broken_optional_import_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metadata, "version", lambda name: adapter.INSPECT_VERSION)

    def missing_module(name: str) -> ModuleType:
        raise ImportError("dependency missing")

    monkeypatch.setattr(importlib, "import_module", missing_module)
    with pytest.raises(AdapterError, match="Unable to import the Inspect reader"):
        adapter.load_inspect_records(["run.eval"], scorer_name="accuracy")


def test_empty_paths_are_an_input_error() -> None:
    with pytest.raises(AdapterError, match="at least one"):
        adapter.load_inspect_records([], scorer_name="accuracy")
