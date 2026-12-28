"""Metrics, by family. Each one is a function of an `EpisodeTrace`."""

from typing import Final

from swarmops.contracts.evaluation import Metric
from swarmops.registry import Registry

METRICS: Final[Registry[Metric]] = Registry(__name__)
