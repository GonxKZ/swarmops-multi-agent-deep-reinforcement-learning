"""Rows for a test: with the results that it wants, or without those that change from one time to the next."""

from collections.abc import Sequence
from typing import Any

from swarmops.contracts.config import Component
from swarmops.contracts.control import Weights
from swarmops.contracts.evaluation import EpisodeRow, Players, Scenario


def rows(
    values: Sequence[Sequence[float]],
    *,
    maps: str = "aabb",
    name: str = "policy",
    seeds: Sequence[int] | None = None,
    networks: str = "",
    **scenario: Any,
) -> list[EpisodeRow]:
    """`values` has a line for each training seed and a column for each scenario; `maps`, one letter for each scenario.

    A planner has a single line, and no seeds.
    """
    trained = seeds if seeds is not None else range(len(values)) if name == "policy" else [None]
    return [
        EpisodeRow(
            scenario=Scenario.model_validate(
                {
                    "suite": "drawn",
                    "split": "demo",
                    "map": maps[env],
                    "map_fingerprint": f"f{maps[env]}",
                    "seed": 1,
                    "demand_seed": 2,
                    "env": env,
                    "episode": 0,
                }
                | scenario
            ),
            players=Players(
                simulator=Component(name="reference"),
                dispatcher=Component(name="nearest"),
                controller=Component(name=name),
            ),
            weights=None
            if seed is None
            else Weights(sha256=f"{networks or name}-{seed}", run="b2", training_seed=seed, decisions=9, commit="c3"),
            rules_fingerprint="d4",
            metrics={"deliveries": value},
        )
        for seed, line in zip(trained, values, strict=True)
        for env, value in enumerate(line)
    ]


def without_times(rows: list[EpisodeRow]) -> list[EpisodeRow]:
    """How long the controller takes to decide depends on the machine."""
    kept = [{name: value for name, value in row.metrics.items() if "_ms_" not in name} for row in rows]
    return [row.model_copy(update={"metrics": metrics}) for row, metrics in zip(rows, kept, strict=True)]
