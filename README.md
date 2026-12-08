# evalledger

Independent, manifest-backed accounting for a fixed population and an explicitly
selected binary metric. Python 3.11+, no runtime dependencies in the core.

## v0.1.0 scope

Typed ledger, fail-closed reconciliation, exact JSON/text reports, a local CLI,
two narrow artifact adapters, and ten deterministic accounting scenarios.
This is not a statistical bias detector. The corpus tests normalized evidence
with scripted ground truth, not actual provider behavior or complete harness
execution. A separate optional HTTP demo exercises real Inspect execution
against a loopback-only scripted server.

```text
pyproject.toml
src/evalledger/
    __init__.py
    models.py
    reconcile.py
    serialization.py
    manifest.py
    report.py
    cli.py
    corpus.py
    fault_server.py
    adapters/
        inspect_ai.py
        lm_eval.py
    py.typed
tests/                  # core, corpus, adapters, reporting, parsing, CLI
examples/inspect_faults.py  # optional real-harness HTTP demonstration
LICENSE
CITATION.cff
```

## Install and run

Install the published release from [PyPI](https://pypi.org/project/evalledger/):

```bash
python -m pip install evalledger==0.1.0
evalledger corpus --run-all
```

For the Inspect adapter, install `evalledger[inspect]==0.1.0`.
For development and the source-checkout examples:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
ruff check src tests
ruff format --check src tests
mypy src tests
evalledger corpus --run-all
```

`pip install ".[inspect]"` installs exactly `inspect-ai==0.3.295`. Inspect is
imported only when its adapter runs. Both unit tests and the lm-eval reader work
without this optional dependency. The Inspect adapter uses
`inspect_ai.log.read_eval_log(..., resolve_attachments=True)` for JSON and `.eval`
files; it never implements ZIP/zstd parsing itself.

## CLI and manifest contract

```bash
evalledger reconcile --adapter lm-eval --manifest manifest.json \
  --logs samples_task_run.jsonl --metric acc --filter none --format json

evalledger reconcile --adapter inspect --manifest manifest.json \
  --logs run.eval --metric accuracy --format text

evalledger corpus --run-all --format json
```

Exit status is 0 for valid reconciliation (including failures, missing samples,
or undefined metrics), and 2 for blocking integrity/input errors. Error messages
go to stderr; a failed audit never prints a partial success report to stdout.
`--filter` selects an lm-eval scoring view and cannot select an Inspect view.

Manifests are UTF-8 JSON with exactly `schema_version` and `units`. Each unit
contains `sample_id`, `content_hash`, and an optional `epoch` (default 1).
Declare the intended population independently of result logs. For example, build
this manifest from an intended lm-eval document before running the evaluation:

```python
import json
from pathlib import Path
from evalledger.adapters.lm_eval import sample_content_hash

intended_doc = {"question": "Q"}
manifest = {
    "schema_version": 1,
    "units": [{
        "sample_id": 0,
        "epoch": 1,
        "content_hash": sample_content_hash(intended_doc, "A"),
    }],
}
Path("manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
```

The corresponding lm-eval-shaped sample row would be:

```json
{"doc_id":0,"doc":{"question":"Q"},"target":"A","filter":"none","metrics":["acc"],"acc":1}
```

The adapter hash contract is versioned with this package:

| Adapter | Content hashed for each intended unit |
| --- | --- |
| Inspect | `{"input": input, "target": target, "choices": choices_or_null}` |
| lm-eval | `{"doc": doc, "target": on_disk_string_target}` |

Both use `serialization.canonical_hash`: sorted keys, compact JSON separators,
UTF-8, no ASCII escaping, finite JSON values only. Duplicate JSON object keys and
non-finite numbers are rejected. Do not copy upstream `doc_hash` or a custom
Day 1 fixture digest into a manifest: those use different hashing contracts.
For Inspect, use `evalledger.adapters.inspect_ai.sample_content_hash` on the
intended dataset's input, target and choices. For lm-eval, apply the task's target
conversion before hashing, matching the harness's on-disk string target.

## Adapter boundaries

**Inspect:** reader runtime pinned to 0.3.295; version-2 log schema only. The reader
pin does not authenticate the producer version of a supplied artifact.
Choose an exact scorer name. Numeric 0/1, booleans, and Inspect's `C`/`I` labels
are binary; missing or other values are unscored. An error without an eligible
binary score becomes `FAILED`. A recorded binary score takes precedence over an
error, explicitly permitting scored-on-error results; raw error details remain
bound into the execution hash. Invalidated samples block the audit. Task/model/
dataset/configuration differences across logs also block aggregation.

Copied sample records can deduplicate across compatible logs, but this is not
automatic `eval-retry` chain resolution. An earlier error and later success
still conflict unless an external lineage-aware process selects the authoritative
outcome. Epochs and sample execution UUIDs are preserved.

`attempt_history=observed` means every supplied sample has nonempty events and
no supplied log is sample-empty. It does **not** mean every HTTP/SDK retry was
logged. Mixed or absent event evidence remains unknown. Cache provenance and
run lineage remain unknown.

**lm-eval:** on-disk schema reference pinned to upstream commit
`4490c7bfd2444febf50103c5b607927ae80ea80b` (`lm_eval/result_schema.py` and
`loggers/evaluation_tracker.py`). No lm-eval installation is required. JSONL files
lack a reliable producer-version field, so the reader validates their structure
but cannot attest the generating harness version. Supply files from one task and
experiment; model/task metadata absent from sample files cannot be checked.

Only the selected filter is imported. Numeric 0/1 and booleans are binary;
missing/non-binary metric values are `UNSCORED`. Nested request/repeat responses
are retained in execution hashing, not expanded into additional samples.
There is no native epoch field, so a document belongs to epoch 1. Do not
concatenate separate benchmark repetitions as though they were resume copies.
Ordinary sample files do not establish HTTP attempts, cache hits, or retry
lineage; all three provenance flags remain unknown.

The requested metric is read from its top-level value, not from the `metrics`
list (which names metrics). If the list is present, it must name the selected
metric for its score to be eligible. Structural fields such as `doc_id` cannot
be selected as metrics. Identity binds responses and selected scoring evidence,
not merely the final accounting state.

## Fault corpus

`evalledger corpus --run-all` executes these ten deterministic normalized fixtures:
clean control, benign retries, silent export loss, length-correlated timeouts,
retry-induced response selection, exhaustion/fail-fast, resume duplication,
outputs without scores, legitimate repetition, and mixed cache control.

The independent expected states and exact fractions live in
`tests/test_fault_corpus.py`. The CLI displays the reports; pytest checks the
expected outcomes. No GPU, network call, or API key is used. Cache and attempt
telemetry are not fabricated from the scenario names. The retry-selection fixture
shows why full coverage and zero denominator discrepancy do not rule out a
change in the answer distribution.

## Real Inspect + HTTP fault demo

From the source checkout:

```bash
source .venv/bin/activate
python -m pip install -e ".[dev,demo]"
python examples/inspect_faults.py --output demo-artifacts/first-run
```

The demo extra pins Inspect 0.3.295 and the OpenAI client 3.4.0. It also constrains
the transitive NumPy dependency below 2.4 so its stubs remain compatible with
this project's Python 3.11 type-check target. These dependencies are **not**
added to the core.

The script writes an independent ten-unit manifest **before** each evaluation,
runs real Inspect with `generate()` and the binary `match` scorer, then reads
its `.eval` artifact using the adapter and reconciles it. Every target is `A`;
the local server returns `A` for s1..s6 and `B` for s7..s10.
It refuses an existing output folder and checks each sample's expected state,
all four metrics, and the per-sample HTTP status/attempt sequence. On failure,
partial evidence is retained and the command exits nonzero; `summary.json`
is written only after all four scenarios pass.

| Scenario | Actual HTTP behavior / artifact transformation | Requests | Scored accuracy | Coverage | Zero-policy accuracy |
| --- | --- | --- | --- | --- | --- |
| `clean` | Ten successful responses | 10 | 60% | 100% | 60% |
| `benign_retries` | s7..s10 receive 503 once, then the same incorrect answer | 14 | 60% | 100% | 60% |
| `exhaustion` | s7..s10 receive 503 on all three attempts | 18 | 100% | 60% | 60% |
| `export_loss` | Clean execution; remove s9/s10 from a separate exported copy | 10 | 75% | 80% | 60% |

Retries here are **OpenAI SDK retries inside Inspect's provider**: two allowed
retries, no outer Inspect retries, no sample retries, no cache, serial samples.
There is no monkeypatching of the harness or SDK. Retry exhaustion produces four
explicit `FAILED` samples while Inspect continues processing the dataset.
The export-loss case deliberately damages a copy, preserving the original log
and report. Its copied aggregate metadata is stale; the auditor recomputes from
sample evidence. This does **not** demonstrate an Inspect export bug.

Artifacts under each scenario directory:

- `manifest.json`: intended population, with input/target hashes.
- `logs/*.eval`: original Inspect log, including scored samples and errors.
- `http.jsonl`: server-observed requests and selected responses, including 503s;
  no authorization headers. These are not proof of client receipt.
- `original-report.json`, `report.json`, `report.txt`: original and audited results.
- `deliberately-incomplete.json`: only for the export-loss case.

The top-level `protocol.json` records versions and fault rules before execution;
`summary.json` identifies the original/audited logs and verified request counts.
Logs include timestamps, execution IDs and an ephemeral port, so bytes differ
between runs even though the expected answers, faults and accounting are fixed.

Re-audit an artifact independently:

```bash
evalledger reconcile --adapter inspect \
  --manifest demo-artifacts/first-run/export_loss/manifest.json \
  --logs demo-artifacts/first-run/export_loss/deliberately-incomplete.json \
  --metric match
```

No API key, GPU, model download or paid service is needed. The HTTP client bypasses
environment proxies and uses a dummy key with a server bound only to `127.0.0.1`
on an OS-assigned port. The server stops before the script returns.
This is a local example server, not a production service.

These are real HTTP failures but **synthetic answers**, not measured model bias
or length-correlated timeouts. The adapter does not ingest the server trace or
upgrade its provenance claims because a sidecar exists. Full coverage still
cannot rule out retry-induced answer selection. The ten normalized corpus
fixtures remain separate; this demo does not turn all ten into HTTP scenarios.

`pytest` runs the HTTP integration when the demo dependencies are installed,
and the mockllm integration below when Inspect is installed. Each is skipped
when its optional dependencies are absent. The other tests and core CLI retain
their zero-Inspect requirement.

## Release adapter smoke tests and captured output

[`docs/demo_outputs.txt`](docs/demo_outputs.txt) contains actual commands and
verbatim terminal output, including the synthetic export-loss example
(75% scored, 60% zero-policy, bounds 60% to 80%) and resume example (five duplicates).
It also includes a real four-sample `mockllm/model` Inspect evaluation and
both views of a four-document lm-eval schema fixture.

```bash
python examples/adapter_smoke.py --adapter inspect \
  --output demo-artifacts/my-inspect-smoke
python examples/adapter_smoke.py --adapter lm-eval \
  --output demo-artifacts/my-lm-eval-smoke

# Regenerate the full transcript using fresh paths:
python examples/capture_demo_outputs.py \
  --artifacts demo-artifacts/release-smoke-rerun \
  --output docs/demo_outputs_rerun.txt
```

The Inspect smoke checks actual `.eval` serialization, string and structured
message inputs, integer and string IDs, binary scores, epoch 1, and copied-log
UUID deduplication. It is not an `eval-retry` lineage test.

The lm-eval smoke uses the **schema-fixture alternative, not a harness/model
execution**. Its on-disk fields were checked against `result_schema.py`,
`evaluator.py`, `loggers/evaluation_tracker.py`, and `utils.py` at the pinned
schema revision above. It contains eight rows: four documents in each of two
filter views, with sanitized `arguments`, `resps`, `filtered_resps`, upstream
`doc_hash`/`prompt_hash`/`target_hash`, and numeric top-level metrics.
The `none` view scores 25%; `uppercase` scores 50%; neither double-counts
documents. Each artifact folder includes an independently generated manifest
and a `provenance.json` describing its origin and limits.

## Example: six correct, two incorrect, two missing

```python
from hashlib import sha256

from evalledger import AccountingState, ManifestUnit, ObservedRecord, reconcile

manifest = [
    ManifestUnit(
        sample_id=f"s{i}",
        content_hash=sha256(f"synthetic-input-and-target-{i}".encode()).hexdigest(),
    )
    for i in range(1, 11)
]
records = [
    ObservedRecord(
        sample_id=unit.sample_id,
        content_hash=unit.content_hash,
        state=(
            AccountingState.SCORED_CORRECT
            if i <= 6
            else AccountingState.SCORED_INCORRECT
        ),
        record_hash=sha256(f"synthetic-execution-{i}".encode()).hexdigest(),
        source=f"demo.jsonl:{i}",
        uuid=f"execution-{i}",
    )
    for i, unit in enumerate(manifest[:8], start=1)
]
report = reconcile(manifest, records)
print(report.scored_accuracy)  # 3/4: 75%
print(report.coverage)  # 4/5: 80%
print(report.zero_policy_accuracy)  # 3/5: 60%
print(report.missing_outcome_bounds)  # (Fraction(3, 5), Fraction(4, 5))
```

The strings hashed above are synthetic fixture identities. Real adapters must
hash canonical input/target content and the full relevant execution record, not
just a sample ID, outcome label, or answer text.

## Input and identity contract

Each call covers exactly one experiment/configuration, selected metric/filter,
and scoring policy. Epochs are positive, one-based repetition identifiers.
`1` and `"1"` are different sample IDs; booleans and floating-point IDs are
rejected to avoid Python dictionary-key aliasing. IDs are never coerced or
trimmed. Duplicate manifest keys are blocking errors, even when identical.

`ManifestUnit.content_hash` binds input and target content using a lowercase
SHA-256 digest. The matching `ObservedRecord.content_hash` must agree. Dataset
revision, task, model and scoring-policy selection are the caller's responsibility;
do not mix experiments or filters into a single reconciliation.

An `ObservedRecord` represents one normalized outcome at the audit cutoff.
Its state already reflects the caller's explicit binary mapping and eligibility
policy. In particular, a failed request is not automatically an incorrect answer.
`UNOBSERVED` is created only by reconciliation; it means no outcome evidence was
provided, not that the unit was never executed.

`record_hash` is a digest of canonical execution content, including output,
score and failure details and any available execution-identity evidence. Exclude
export filenames, JSON locations, and enclosing retry-run metadata. Keep the
canonicalization method consistent across the supplied records.

Copies are deduplicated only within the same sample/epoch when their states and
record hashes agree and their non-null execution UUIDs do not conflict. A UUID is
an opaque **sample-execution** identifier, not a request ID or logical sample ID.
If UUIDs are absent, identical execution-content hashes are the reuse evidence;
this is not independently verified lineage. Different known UUIDs block even
when the answers match. All source records remain in the report for inspection.

An earlier failure followed by a later success is not automatically resolved.
A future lineage-aware adapter must establish which outcome is authoritative.
The core deliberately rejects competing outcomes instead of selecting the newest,
most favorable, or first record. Unexpected records and UUID reuse across units
are also blocking `IntegrityError`s; no partial aggregate is returned.

## Metrics and evidence

Let C/W be eligible correct/incorrect units, and N be the manifest size:

| Metric | Definition |
| --- | --- |
| Scored accuracy | C / (C + W) |
| Coverage | (C + W) / N |
| Zero-policy accuracy | C / N, with unresolved outcomes assigned zero |
| Missing-outcome bounds | [C / N, (N - W) / N] |

Metrics use standard-library `Fraction` values for exact arithmetic. Convert
explicitly at presentation boundaries. A zero denominator produces `None`, never
zero, NaN or a success-shaped value. With no scored units and N > 0, scored
accuracy is undefined, coverage/zero-policy accuracy are zero, and bounds are
[0, 1]. With an empty manifest all four metrics are undefined.

The bounds concern unresolved binary outcomes under the selected policy. They
are not confidence intervals and do not recover outcomes hidden by retries.
Zero-policy accuracy is not an unbiased or "corrected" estimate.

`EvidenceLevel` values describe evidence provenance. An outcome may be observed
or derived; absence is derived from the supplied artifacts. The core defaults
attempt histories, cache provenance and run lineage to unknown, even when
coverage is 100%. Adapters can pass a keyword-only `completeness` report without
changing the accounting math. A complete partition is not a complete trace.

JSON represents each ratio as `{"numerator": 3, "denominator": 5, "decimal": 0.6}`.
The decimal is an approximation; the integers are authoritative. Bounds use
`lower` and `upper` ratio objects. Undefined metrics are JSON `null`. Text uses
percentages and reduced fractions, such as `60.00% (3/5)`.

## License and citation

MIT licensed; see `LICENSE`. Source:
[DipPansuriya/evalledger](https://github.com/DipPansuriya/evalledger).
Citation metadata is in `CITATION.cff`. The archived v0.1.0 source is available
at [doi:10.5281/zenodo.24987398](https://doi.org/10.5281/zenodo.24987398).
