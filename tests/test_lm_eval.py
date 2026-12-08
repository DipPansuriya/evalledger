import json
from hashlib import sha256
from pathlib import Path

import pytest

from evalledger import (
    AccountingState,
    EvidenceLevel,
    IntegrityError,
    ManifestUnit,
    reconcile,
)
from evalledger.adapters import AdapterError
from evalledger.adapters.lm_eval import load_lm_eval_records
from evalledger.serialization import JSONValue


@pytest.fixture
def row() -> dict[str, JSONValue]:
    return {
        "doc_id": 0,
        "doc": {"question": "Q"},
        "target": "A",
        "filter": "none",
        "metrics": ["acc"],
        "acc": 1.0,
        "resps": [["A"]],
        "filtered_resps": ["A"],
        "arguments": {"gen_args_0": {"arg_0": "Q", "arg_1": {}}},
    }


def write_rows(path: Path, rows: list[dict[str, JSONValue]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_selected_filter_and_manifest_hash_contract(
    tmp_path: Path, row: dict[str, JSONValue]
) -> None:
    path = write_rows(
        tmp_path / "samples.jsonl",
        [
            {**row, "filter": "strict-match", "acc": 0},
            row,
        ],
    )
    expected_hash = sha256(b'{"doc":{"question":"Q"},"target":"A"}').hexdigest()

    records, completeness = load_lm_eval_records([path], metric_name="acc")
    report = reconcile(
        [ManifestUnit(0, expected_hash)], records, completeness=completeness
    )

    assert len(records) == 1
    assert records[0].source == f"{path}:2"
    assert records[0].key == (0, 1)
    assert records[0].content_hash == expected_hash
    assert records[0].state is AccountingState.SCORED_CORRECT
    assert report.scored_accuracy == 1
    assert completeness.attempt_history is EvidenceLevel.UNKNOWN
    assert completeness.cache_provenance is EvidenceLevel.UNKNOWN
    assert completeness.run_lineage is EvidenceLevel.UNKNOWN
    other, _ = load_lm_eval_records(
        [path], metric_name="acc", filter_name="strict-match"
    )
    assert len(other) == 1
    assert other[0].state is AccountingState.SCORED_INCORRECT


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, AccountingState.SCORED_INCORRECT),
        (True, AccountingState.SCORED_CORRECT),
        (False, AccountingState.SCORED_INCORRECT),
        (0.5, AccountingState.UNSCORED),
        ("1", AccountingState.UNSCORED),
        ([1], AccountingState.UNSCORED),
        (None, AccountingState.UNSCORED),
    ],
)
def test_binary_score_mapping(
    tmp_path: Path,
    row: dict[str, JSONValue],
    score: JSONValue,
    expected: AccountingState,
) -> None:
    path = write_rows(tmp_path / "samples.jsonl", [{**row, "acc": score}])

    records, _ = load_lm_eval_records([path], metric_name="acc")

    assert records[0].state is expected


def test_missing_metric_is_unscored_not_an_error_or_zero(
    tmp_path: Path, row: dict[str, JSONValue]
) -> None:
    row.pop("acc")
    path = write_rows(tmp_path / "samples.jsonl", [row])

    records, _ = load_lm_eval_records([path], metric_name="acc")

    assert records[0].state is AccountingState.UNSCORED


def test_identical_exports_deduplicate_but_different_responses_block(
    tmp_path: Path, row: dict[str, JSONValue]
) -> None:
    first = write_rows(tmp_path / "first.jsonl", [row])
    second = write_rows(tmp_path / "copy.jsonl", [row])
    records, _ = load_lm_eval_records([first, second], metric_name="acc")
    manifest = [ManifestUnit(0, records[0].content_hash)]

    report = reconcile(manifest, records)

    assert report.duplicates_removed == 1
    write_rows(second, [{**row, "resps": [["different answer"]]}])
    changed, _ = load_lm_eval_records([first, second], metric_name="acc")
    with pytest.raises(IntegrityError, match="conflicting_outcomes:"):
        reconcile(manifest, changed)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("filter", None),
        ("doc_id", True),
        ("doc", []),
        ("target", 42),
        ("metrics", "acc"),
    ],
)
def test_invalid_schema_is_not_silently_skipped(
    tmp_path: Path, row: dict[str, JSONValue], field: str, value: JSONValue
) -> None:
    path = write_rows(tmp_path / "bad.jsonl", [{**row, field: value}])

    with pytest.raises(ValueError, match="bad.jsonl:1"):
        load_lm_eval_records([path], metric_name="acc")


@pytest.mark.parametrize("line", ['{"doc_id":0,"doc_id":1}', '{"acc":NaN}', "[1]", "{"])
def test_invalid_json_blocks_import(tmp_path: Path, line: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(line, encoding="utf-8")

    with pytest.raises(ValueError, match="bad.jsonl:1"):
        load_lm_eval_records([path], metric_name="acc")


def test_empty_or_other_filter_logs_preserve_unknown_telemetry(
    tmp_path: Path, row: dict[str, JSONValue]
) -> None:
    path = write_rows(tmp_path / "other.jsonl", [{**row, "filter": "other"}])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")

    records, completeness = load_lm_eval_records([path, empty], metric_name="acc")

    assert records == []
    assert completeness.attempt_history is EvidenceLevel.UNKNOWN


def test_nonselected_metric_changes_do_not_change_record_identity(
    tmp_path: Path, row: dict[str, JSONValue]
) -> None:
    first = write_rows(
        tmp_path / "first.jsonl",
        [
            {**row, "metrics": ["acc", "other"], "other": 0},
        ],
    )
    second = write_rows(
        tmp_path / "second.jsonl",
        [
            {**row, "metrics": ["acc", "other"], "other": 1},
        ],
    )

    records, _ = load_lm_eval_records([first, second], metric_name="acc")

    assert records[0].record_hash == records[1].record_hash


def test_structural_fields_cannot_be_scored(
    tmp_path: Path, row: dict[str, JSONValue]
) -> None:
    path = write_rows(tmp_path / "samples.jsonl", [row])

    with pytest.raises(AdapterError, match="structural field"):
        load_lm_eval_records([path], metric_name="doc_id")
    write_rows(path, [{**row, "metrics": ["doc_id"]}])
    with pytest.raises(AdapterError, match="metrics includes structural fields"):
        load_lm_eval_records([path], metric_name="acc")


def test_empty_path_list_is_an_input_error() -> None:
    with pytest.raises(AdapterError, match="at least one"):
        load_lm_eval_records([], metric_name="acc")
