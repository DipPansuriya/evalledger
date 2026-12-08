"""Read a fixed external manifest; never infer its population from result logs."""

from pathlib import Path

from evalledger.models import ManifestUnit
from evalledger.serialization import (
    parse_epoch,
    parse_json,
    parse_sample_id,
    require_list,
    require_object,
    require_string,
)


def load_manifest(path: str | Path) -> list[ManifestUnit]:
    path = Path(path)
    root = require_object(
        parse_json(path.read_text(encoding="utf-8"), source=str(path)),
        source=str(path),
    )
    if (
        type(root.get("schema_version")) is not int
        or root["schema_version"] != 1
        or set(root) != {"schema_version", "units"}
    ):
        raise ValueError(f"{path}: expected schema_version=1 and units")
    units = require_list(root["units"], source=f"{path}:units")
    result = []
    for index, value in enumerate(units):
        source = f"{path}:units[{index}]"
        item = require_object(value, source=source)
        if not {"sample_id", "content_hash"} <= set(item) or set(item) - {
            "sample_id",
            "epoch",
            "content_hash",
        }:
            raise ValueError(
                f"{source}: expected sample_id, content_hash, optional epoch"
            )
        result.append(
            ManifestUnit(
                sample_id=parse_sample_id(item["sample_id"], source=source),
                content_hash=require_string(item["content_hash"], source=source),
                epoch=parse_epoch(item.get("epoch", 1), source=source),
            )
        )
    return result
