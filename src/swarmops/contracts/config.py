"""Base of every configuration model, and the choice of a component by name."""

import hashlib
import json
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue

# JavaScript keeps integers exactly up to 2**53, and seeds travel inside replay files.
Seed = Annotated[int, Field(ge=0, lt=2**53)]


class Strict(BaseModel):
    """Immutable, and closed: a misspelt key is an error, because it must not cost a training run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def fingerprint(self) -> str:
        """SHA-256 of the complete configuration, defaults included."""
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


class Component(Strict):
    """A planner, dispatcher, learner or metric chosen in a file: its registered name and its options."""

    name: str
    options: dict[str, JsonValue] = Field(default_factory=dict)
