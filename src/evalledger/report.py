"""JSON and terminal presentation without losing exact metric values."""

import json
from dataclasses import fields
from fractions import Fraction

from evalledger.models import AccountingState, ReconciliationReport
from evalledger.serialization import JSONValue


def _ratio(value: Fraction | None) -> JSONValue:
    if value is None:
        return None
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": float(value),
    }


def report_to_dict(report: ReconciliationReport) -> dict[str, JSONValue]:
    bounds = report.missing_outcome_bounds
    return {
        "total_intended": report.total,
        "scored": report.scored,
        "duplicates_removed": report.duplicates_removed,
        "counts": {state.value: report.counts[state] for state in AccountingState},
        "metrics": {
            "scored_accuracy": _ratio(report.scored_accuracy),
            "coverage": _ratio(report.coverage),
            "zero_policy_accuracy": _ratio(report.zero_policy_accuracy),
            "missing_outcome_bounds": (
                {"lower": _ratio(bounds[0]), "upper": _ratio(bounds[1])}
                if bounds is not None
                else None
            ),
        },
        "completeness": {
            field.name: getattr(report.completeness, field.name).value
            for field in fields(report.completeness)
        },
        "units": [
            {
                "sample_id": item.unit.sample_id,
                "epoch": item.unit.epoch,
                "content_hash": item.unit.content_hash,
                "state": item.state.value,
                "state_evidence": item.state_evidence.value,
                "records": [
                    {
                        "source": record.source,
                        "uuid": record.uuid,
                        "record_hash": record.record_hash,
                        "state_evidence": record.state_evidence.value,
                    }
                    for record in item.records
                ],
            }
            for item in report.units
        ],
    }


def format_json(report: ReconciliationReport) -> str:
    return json.dumps(
        report_to_dict(report), indent=2, ensure_ascii=False, allow_nan=False
    )


def _percent(value: Fraction | None) -> str:
    if value is None:
        return "undefined (zero denominator)"
    return f"{float(value) * 100:.2f}% ({value.numerator}/{value.denominator})"


def format_text(report: ReconciliationReport) -> str:
    bounds = report.missing_outcome_bounds
    lines = [
        "evalledger accounting report",
        f"total_intended: {report.total}",
        f"scored: {report.scored}",
        f"duplicates_removed: {report.duplicates_removed}",
        *[f"{state.value}: {report.counts[state]}" for state in AccountingState],
        f"scored_accuracy: {_percent(report.scored_accuracy)}",
        f"coverage: {_percent(report.coverage)}",
        f"zero_policy_accuracy: {_percent(report.zero_policy_accuracy)}",
        "missing_outcome_bounds: "
        + (
            f"[{_percent(bounds[0])}, {_percent(bounds[1])}]"
            if bounds is not None
            else "undefined (zero denominator)"
        ),
        "completeness:",
        *[
            f"  {field.name}: {getattr(report.completeness, field.name).value}"
            for field in fields(report.completeness)
        ],
        "Zero-policy assigns unresolved outcomes zero; "
        "bounds are not confidence intervals.",
        "Observed telemetry does not establish a complete HTTP attempt history.",
    ]
    return "\n".join(lines)
