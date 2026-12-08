"""Generate real mockllm logs or a source-verified lm-eval on-disk schema fixture."""

from __future__ import annotations

import argparse
import json
import shutil
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from evalledger import reconcile
from evalledger.adapters.inspect_ai import INSPECT_VERSION, load_inspect_records
from evalledger.adapters.inspect_ai import sample_content_hash as inspect_hash
from evalledger.adapters.lm_eval import LM_EVAL_SCHEMA_REVISION, load_lm_eval_records
from evalledger.adapters.lm_eval import sample_content_hash as lm_eval_hash
from evalledger.manifest import load_manifest
from evalledger.report import format_json
from evalledger.serialization import JSONValue, json_value


def save(path: Path, value: JSONValue) -> None:
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def inspect_smoke(output: Path) -> None:
    from inspect_ai import Task, eval
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import (
        ChatMessageSystem,
        ChatMessageUser,
        ModelOutput,
        ModelUsage,
        get_model,
    )
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate

    if version("inspect-ai") != INSPECT_VERSION:
        raise RuntimeError(f"requires inspect-ai=={INSPECT_VERSION}")
    samples = [
        Sample(id=1, input="Q1", target="A"),
        Sample(id="2", input="Q2", target="A"),
        Sample(id=3, input=[ChatMessageUser(content="Q3")], target="A"),
        Sample(
            id="4",
            input=[
                ChatMessageSystem(content="Return one letter."),
                ChatMessageUser(content="Q4"),
            ],
            target="A",
        ),
    ]
    save(
        output / "manifest.json",
        {
            "schema_version": 1,
            "units": [
                {
                    "sample_id": sample.id,
                    "epoch": 1,
                    "content_hash": inspect_hash(
                        json_value(sample.model_dump(mode="json")["input"]),
                        json_value(sample.target),
                        json_value(sample.choices),
                    ),
                }
                for sample in samples
            ],
        },
    )
    save(
        output / "provenance.json",
        {
            "kind": "real Inspect evaluation, built-in mockllm/model",
            "inspect_ai_version": INSPECT_VERSION,
            "outputs": ["A", "A", "B", "B"],
            "expected_states": ["correct", "correct", "incorrect", "incorrect"],
            "scope": "one epoch; copied logs, not eval-retry lineage resolution",
        },
    )
    outputs = []
    for answer in ("A", "A", "B", "B"):
        response = ModelOutput.from_content(model="mockllm", content=answer)
        response.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        outputs.append(response)
    logs = eval(
        Task(
            dataset=MemoryDataset(samples, name="four-sample-smoke"),
            solver=generate(),
            scorer=match(),
            name="evalledger-mockllm-smoke",
        ),
        model=get_model("mockllm/model", custom_outputs=outputs, memoize=False),
        max_samples=1,
        epochs=1,
        log_dir=str(output / "logs"),
        log_format="eval",
        log_samples=True,
        display="none",
        notification=False,
        acp_server=False,
        ctl_server=False,
        sentinel_proxy="off",
    )
    if len(logs) != 1 or logs[0].status != "success":
        raise RuntimeError("Inspect evaluation failed; inspect saved logs")
    archive = output / "inspect-smoke.eval"
    shutil.copyfile(logs[0].location, archive)
    records, completeness = load_inspect_records([archive], scorer_name="match")
    report = reconcile(
        load_manifest(output / "manifest.json"),
        records,
        completeness=completeness,
    )
    if report.scored != 4 or report.scored_accuracy != Fraction(1, 2):
        raise RuntimeError("unexpected Inspect smoke results")
    (output / "report.json").write_text(format_json(report) + "\n", encoding="utf-8")
    print("Real Inspect mockllm: 4 scored samples; 50% accuracy; archive saved.")


def lm_eval_schema_smoke(output: Path) -> None:
    # This fixture follows the pinned evaluator and save_results_samples paths;
    # it is intentionally NOT presented as a completed lm-eval model run.
    docs = [{"question": f"Q{i}", "answer": "A"} for i in range(4)]
    save(
        output / "manifest.json",
        {
            "schema_version": 1,
            "units": [
                {
                    "sample_id": index,
                    "epoch": 1,
                    "content_hash": lm_eval_hash(json_value(doc), doc["answer"]),
                }
                for index, doc in enumerate(docs)
            ],
        },
    )
    save(
        output / "provenance.json",
        {
            "kind": "source-verified schema fixture; NOT an lm-eval execution",
            "schema_revision": LM_EVAL_SCHEMA_REVISION,
            "source_urls": [
                "https://github.com/EleutherAI/lm-evaluation-harness/blob/"
                f"{LM_EVAL_SCHEMA_REVISION}/{file}"
                for file in (
                    "lm_eval/result_schema.py",
                    "lm_eval/evaluator.py",
                    "lm_eval/loggers/evaluation_tracker.py",
                    "lm_eval/utils.py",
                )
            ],
            "serialization": (
                "arguments -> gen_args_N/arg_N; target -> str; "
                "resps/filtered_resps recursively stringified; "
                "metric names list plus top-level numeric scores"
            ),
            "hashes": (
                "upstream doc_hash = sha256(indent=2 JSON); prompt/target hashes "
                "= sha256(UTF-8 strings); manifest uses evalledger canonical hash"
            ),
            "filters": ["none", "uppercase"],
            "expected_accuracy": {"none": 0.25, "uppercase": 0.5},
            "filename_timestamp": "fixed synthetic fixture identifier, not run time",
        },
    )
    path = output / "samples_four_sample_2026-12-07T00-00-00.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for index, (doc, response) in enumerate(
            zip(docs, ("A", "a", "B", "b"), strict=True)
        ):
            for filter_name in ("none", "uppercase"):
                filtered = response if filter_name == "none" else response.upper()
                row = {
                    "doc_id": index,
                    "doc": doc,
                    "target": str(doc["answer"]),
                    "arguments": {
                        "gen_args_0": {
                            "arg_0": doc["question"],
                            "arg_1": {"until": ["\n"], "do_sample": False},
                        }
                    },
                    "resps": [[response]],
                    "filtered_resps": [filtered],
                    "filter": filter_name,
                    "metrics": ["exact_match"],
                    "exact_match": float(filtered == doc["answer"]),
                    "doc_hash": sha256(
                        json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")
                    ).hexdigest(),
                    "prompt_hash": sha256(doc["question"].encode("utf-8")).hexdigest(),
                    "target_hash": sha256(doc["answer"].encode("utf-8")).hexdigest(),
                }
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    for filter_name, accuracy in (
        ("none", Fraction(1, 4)),
        ("uppercase", Fraction(1, 2)),
    ):
        records, completeness = load_lm_eval_records(
            [path], metric_name="exact_match", filter_name=filter_name
        )
        report = reconcile(
            load_manifest(output / "manifest.json"),
            records,
            completeness=completeness,
        )
        if (
            report.scored != 4
            or report.duplicates_removed != 0
            or report.scored_accuracy != accuracy
        ):
            raise RuntimeError(f"unexpected lm-eval {filter_name} results")
        (output / f"report-{filter_name}.json").write_text(
            format_json(report) + "\n", encoding="utf-8"
        )
    print("lm-eval schema fixture (not a harness run): 4 documents, 8 filter rows.")
    print("none: 25% accuracy; uppercase: 50%; both: 100% coverage, 0 duplicates.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=("inspect", "lm-eval"), required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="new artifact folder"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a fresh folder")
    args.output.mkdir(parents=True)
    if args.adapter == "inspect":
        inspect_smoke(args.output)
    else:
        lm_eval_schema_smoke(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
