"""Strict JSON boundaries and the version 1 canonical SHA-256 representation."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from typing import TypeAlias

from evalledger.models import SampleId

JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


def json_value(value: object) -> JSONValue:
    """Validate unknown input without stringifying unsupported objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            result[key] = json_value(item)
        return result
    raise ValueError("expected finite JSON values, not non-finite or custom objects")


def _unique_object(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_json(text: str, *, source: str) -> JSONValue:
    try:
        value: object = json.loads(text, object_pairs_hook=_unique_object)
        return json_value(value)
    except ValueError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc


def canonical_hash(value: JSONValue) -> str:
    """Hash sorted, compact, UTF-8 JSON with no ASCII escaping or NaN values."""
    encoded = json.dumps(
        json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return sha256(encoded.encode("utf-8")).hexdigest()


def require_object(value: JSONValue, *, source: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return value


def require_list(value: JSONValue, *, source: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise ValueError(f"{source}: expected a JSON array")
    return value


def require_string(value: JSONValue, *, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: expected a nonempty string")
    return value


def parse_sample_id(value: JSONValue, *, source: str) -> SampleId:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{source}: expected a string or integer sample ID")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{source}: sample ID must not be empty")
    return value


def parse_epoch(value: JSONValue, *, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{source}: epoch must be a positive integer")
    return value
