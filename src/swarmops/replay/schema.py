"""Writes the JSON schema that the viewer checks every episode against: `python -m swarmops.replay.schema FILE`."""

import json
import sys
from pathlib import Path
from typing import Final

from pydantic import JsonValue
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core.core_schema import DataclassField, ModelField, TypedDictField

from swarmops.contracts.replay import Replay

_FOR_PEOPLE: Final = ("title", "description", "default")  # they check nothing, and would travel in every page


class _Complete(GenerateJsonSchema):
    """What has a default is required too: a file says all that it means."""

    def field_is_required(self, field: ModelField | DataclassField | TypedDictField, total: bool) -> bool:  # noqa: FBT001 - the signature of pydantic
        return True


def schema() -> str:
    return json.dumps(_bare(Replay.model_json_schema(schema_generator=_Complete)), indent=2) + "\n"


def _bare(node: JsonValue, *, names: bool = False) -> JsonValue:
    """Without the words for people. In `properties` and `$defs` the keys are names, and any name is good."""
    if isinstance(node, list):
        return [_bare(inner) for inner in node]
    if not isinstance(node, dict):
        return node
    return {
        key: _bare(value, names=not names and key in {"properties", "$defs"})
        for key, value in node.items()
        if names or key not in _FOR_PEOPLE
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(schema(), encoding="utf-8")
