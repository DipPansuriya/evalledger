"""Reader for one lm-eval task/metric/filter's on-disk samples JSONL.

Schema reference is pinned to the upstream commit below. Sample files have no
reliable producer-version field, so this is not producer-version attestation.
"""

from collections.abc import Iterable
from pathlib import Path

from evalledger.adapters import AdapterError
from evalledger.adapters._common import binary_state
from evalledger.models import CompletenessReport, EvidenceLevel, ObservedRecord
from evalledger.serialization import (
    JSONValue,
    canonical_hash,
    parse_json,
    parse_sample_id,
    require_list,
    require_object,
    require_string,
)

LM_EVAL_SCHEMA_REVISION = "4490c7bfd2444febf50103c5b607927ae80ea80b"
_STRUCTURAL_FIELDS = {
    "doc_id",
    "doc",
    "target",
    "arguments",
    "resps",
    "filtered_resps",
    "filter",
    "metrics",
    "doc_hash",
    "prompt_hash",
    "target_hash",
}


def sample_content_hash(doc: JSONValue, target: JSONValue) -> str:
    """Hash the intended document and its on-disk, string-valued target."""
    return canonical_hash({"doc": doc, "target": target})


def load_lm_eval_records(
    sample_jsonl_paths: Iterable[str | Path],
    *,
    metric_name: str,
    filter_name: str = "none",
) -> tuple[list[ObservedRecord], CompletenessReport]:
    require_string(metric_name, source="metric_name")
    require_string(filter_name, source="filter_name")
    if metric_name in _STRUCTURAL_FIELDS:
        raise AdapterError(f"{metric_name!r} is a structural field, not a metric")
    paths = tuple(Path(path) for path in sample_jsonl_paths)
    if not paths:
        raise AdapterError("at least one lm-eval sample JSONL path is required")
    records = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                source = f"{path}:{line_number}"
                row = require_object(parse_json(line, source=source), source=source)
                selected_filter = require_string(
                    row.get("filter"), source=f"{source}:filter"
                )
                if selected_filter != filter_name:
                    continue
                sample_id = parse_sample_id(row.get("doc_id"), source=source)
                doc = require_object(row.get("doc"), source=f"{source}:doc")
                target = row.get("target")
                if not isinstance(target, str):
                    raise AdapterError(f"{source}: target must be an on-disk string")
                metrics_value = row.get("metrics")
                metric_names = (
                    [
                        require_string(value, source=f"{source}:metrics")
                        for value in require_list(
                            metrics_value, source=f"{source}:metrics"
                        )
                    ]
                    if metrics_value is not None
                    else []
                )
                if set(metric_names) & _STRUCTURAL_FIELDS:
                    raise AdapterError(f"{source}: metrics includes structural fields")
                score = (
                    row.get(metric_name)
                    if metrics_value is None or metric_name in metric_names
                    else None
                )
                payload: dict[str, JSONValue] = {
                    key: value
                    for key, value in row.items()
                    if key not in metric_names and key != "metrics"
                }
                records.append(
                    ObservedRecord(
                        sample_id=sample_id,
                        content_hash=sample_content_hash(doc, target),
                        state=binary_state(score),
                        record_hash=canonical_hash(
                            {
                                "row": payload,
                                "metric": metric_name,
                                "score": score,
                            }
                        ),
                        source=source,
                        state_evidence=EvidenceLevel.DERIVED,
                    )
                )
    return records, CompletenessReport()
