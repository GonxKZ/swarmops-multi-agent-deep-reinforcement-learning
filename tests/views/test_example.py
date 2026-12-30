"""The programs of `docs/entornos.md` run as they are written, and print what the page says."""

import re
import runpy
from pathlib import Path

import pytest

PAGE = (Path(__file__).parents[2] / "docs" / "entornos.md").read_text(encoding="utf-8")
PROGRAMS = re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", PAGE, re.DOTALL)


def test_every_program_of_the_page_says_what_it_prints() -> None:
    assert len(PROGRAMS) == PAGE.count("```python") > 0


@pytest.mark.parametrize("number", range(len(PROGRAMS)))
def test_it_prints_that(number: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    program, printed = PROGRAMS[number]
    file = tmp_path / "example.py"
    file.write_text(program, encoding="utf-8")
    runpy.run_path(str(file))
    assert capsys.readouterr().out == printed
