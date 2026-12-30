"""Puts the viewer and some episodes in one page that opens from the disk, without a server and without network."""

import base64
from collections.abc import Sequence
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Final

from swarmops.replay.files import pack, read

_PLACE: Final = "<!-- episodes -->"  # where viewer/index.html leaves room for them


def bundle(paths: Sequence[Path]) -> str:
    """Every file is read, checked and packed again: nothing that is not an episode gets into the page."""
    page = (files(__package__) / "viewer.html").read_text(encoding="utf-8")
    before, _, after = page.partition(_PLACE)
    return before + "".join(map(_block, paths)) + after


def _block(path: Path) -> str:
    name = escape(path.name.encode(errors="replace").decode())
    return (
        f'<script type="application/gzip" data-episode="{name}">{base64.b64encode(pack(read(path))).decode()}</script>'
    )
