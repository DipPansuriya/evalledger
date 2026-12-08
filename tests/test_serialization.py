from hashlib import sha256

import pytest

from evalledger.serialization import canonical_hash, json_value, parse_json


def test_canonical_hash_has_a_fixed_independent_encoding_oracle() -> None:
    expected = sha256('{"a":"\u00e9","z":[1,true,null]}'.encode()).hexdigest()

    assert canonical_hash({"z": [1, True, None], "a": "\u00e9"}) == expected


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', "{"])
def test_json_parser_rejects_ambiguous_or_nonfinite_input(text: str) -> None:
    with pytest.raises(ValueError, match="fixture: invalid JSON:"):
        parse_json(text, source="fixture")


@pytest.mark.parametrize("value", [object(), {1: "not-string-key"}, float("inf")])
def test_unknown_objects_cannot_be_stringified_into_identity(value: object) -> None:
    with pytest.raises(ValueError):
        json_value(value)
