import importlib.util
import json
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from evalledger import AccountingState, EvidenceLevel, reconcile
from evalledger.adapters.inspect_ai import load_inspect_records
from evalledger.adapters.lm_eval import load_lm_eval_records
from evalledger.manifest import load_manifest


def generate(adapter: str, output: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "adapter_smoke.py"),
            "--adapter",
            adapter,
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_pinned_lm_eval_schema_fixture_reconciles_separate_views(
    tmp_path: Path,
) -> None:
    output = tmp_path / "lm-eval"
    generate("lm-eval", output)
    path = output / "samples_four_sample_2026-12-07T00-00-00.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 8
    manifest = load_manifest(output / "manifest.json")
    for row in rows:
        assert (
            row["doc_hash"]
            == sha256(
                json.dumps(row["doc"], indent=2, ensure_ascii=False).encode()
            ).hexdigest()
        )
        assert row["prompt_hash"] == sha256(row["doc"]["question"].encode()).hexdigest()
        assert row["target_hash"] == sha256(b"A").hexdigest()
        assert row["arguments"]["gen_args_0"]["arg_0"] == row["doc"]["question"]
        assert row["metrics"] == ["exact_match"]
        assert manifest[row["doc_id"]].content_hash != row["doc_hash"]
    for filter_name, correct_ids in (("none", {0}), ("uppercase", {0, 1})):
        records, completeness = load_lm_eval_records(
            [path], metric_name="exact_match", filter_name=filter_name
        )
        report = reconcile(manifest, records, completeness=completeness)
        assert report.scored == 4
        assert report.duplicates_removed == 0
        assert report.coverage == 1
        assert report.scored_accuracy == Fraction(len(correct_ids), 4)
        assert {
            unit.unit.sample_id
            for unit in report.units
            if unit.state is AccountingState.SCORED_CORRECT
        } == correct_ids
        assert completeness.attempt_history is EvidenceLevel.UNKNOWN
        assert completeness.cache_provenance is EvidenceLevel.UNKNOWN
        assert completeness.run_lineage is EvidenceLevel.UNKNOWN


@pytest.mark.skipif(
    importlib.util.find_spec("inspect_ai") is None,
    reason="real mockllm integration requires .[inspect]",
)
def test_real_inspect_archive_structured_inputs_and_copied_uuid_reuse(
    tmp_path: Path,
) -> None:
    output = tmp_path / "inspect"
    generate("inspect", output)
    path = output / "inspect-smoke.eval"
    records, completeness = load_inspect_records([path], scorer_name="match")
    manifest = load_manifest(output / "manifest.json")
    report = reconcile(manifest, records, completeness=completeness)
    assert [unit.key for unit in manifest] == [(1, 1), ("2", 1), (3, 1), ("4", 1)]
    assert {record.sample_id: record.state for record in records} == {
        1: AccountingState.SCORED_CORRECT,
        "2": AccountingState.SCORED_CORRECT,
        3: AccountingState.SCORED_INCORRECT,
        "4": AccountingState.SCORED_INCORRECT,
    }
    assert len({record.uuid for record in records}) == 4
    assert all(record.uuid for record in records)
    assert report.scored_accuracy == Fraction(1, 2)
    assert report.coverage == 1
    assert report.missing_outcome_bounds == (Fraction(1, 2), Fraction(1, 2))
    copied = output / "copied.eval"
    copied.write_bytes(path.read_bytes())
    combined, completeness = load_inspect_records([path, copied], scorer_name="match")
    resumed = reconcile(manifest, combined, completeness=completeness)
    assert resumed.duplicates_removed == 4
    assert resumed.scored_accuracy == report.scored_accuracy
    assert completeness.run_lineage is EvidenceLevel.UNKNOWN
