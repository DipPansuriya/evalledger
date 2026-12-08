import json
from hashlib import sha256
from pathlib import Path

import pytest

from evalledger import ManifestUnit
from evalledger.manifest import load_manifest
from evalledger.serialization import JSONValue

DIGEST = sha256(b"input-and-target").hexdigest()


def test_manifest_preserves_typed_ids_and_default_epoch(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "units": [
                    {"sample_id": 1, "content_hash": DIGEST},
                    {"sample_id": "1", "content_hash": DIGEST, "epoch": 2},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert load_manifest(path) == [
        ManifestUnit(1, DIGEST),
        ManifestUnit("1", DIGEST, epoch=2),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"schema_version": True, "units": []},
        {"schema_version": 2, "units": []},
        {"schema_version": 1, "units": None},
        {"schema_version": 1, "units": [], "typo": 0},
        {"schema_version": 1, "units": [{"sample_id": 1}]},
        {"schema_version": 1, "units": [42]},
    ],
)
def test_invalid_manifest_shape_is_explicit(tmp_path: Path, payload: JSONValue) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="bad.json"):
        load_manifest(path)
