"""The viewer reads the contract out of a JSON schema, so the schema has to be that of the contract."""

import json
from pathlib import Path

import pytest
from pydantic import JsonValue

from swarmops.replay.schema import schema

STORED = Path(__file__).parents[2] / "viewer" / "schema" / "replay.schema.json"


def test_the_viewer_has_the_schema_of_today() -> None:
    """`uv run python -m swarmops.replay.schema viewer/schema/replay.schema.json` writes it again."""
    assert STORED.read_text(encoding="utf-8") == schema()


def test_nothing_can_be_left_unsaid() -> None:
    """A field with a default would mean one thing here and another one in the next version."""

    def objects(node: JsonValue) -> list[dict[str, JsonValue]]:
        if isinstance(node, dict):
            mine = [node] if "properties" in node else []
            return mine + [found for value in node.values() for found in objects(value)]
        return [found for value in node for found in objects(value)] if isinstance(node, list) else []

    found = objects(json.loads(schema()))
    assert len(found) == 10  # Replay, and what is inside it
    for one in found:
        assert isinstance(one["properties"], dict)
        assert one["required"] == list(one["properties"])
        assert one["additionalProperties"] is False


@pytest.mark.parametrize("word", ["default", "description", "title"])
def test_it_only_says_what_can_be_checked(word: str) -> None:
    assert f'"{word}"' not in schema()
