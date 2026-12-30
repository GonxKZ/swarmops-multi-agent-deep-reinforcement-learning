"""The arrays that a simulator shows. Whoever fills them gives `StateView` something that nobody can write in."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class State:
    """What each one holds is in `StateView`."""

    episode: NDArray[np.uint32]
    step: NDArray[np.uint32]
    rejected: NDArray[np.uint32]
    cells: NDArray[np.uint16]
    headings: NDArray[np.uint16]
    loads: NDArray[np.uint16]
    busy: NDArray[np.uint16]
    energy: NDArray[np.int32]
    shelf_cells: NDArray[np.uint16]
    shelf_since: NDArray[np.uint32]
    codes: NDArray[np.uint16]
    counters: NDArray[np.uint32]
