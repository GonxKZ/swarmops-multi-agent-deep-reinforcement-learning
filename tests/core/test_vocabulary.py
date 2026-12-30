"""The numbers of the warehouse are written twice, in Python and in C++. They are part of the file formats."""

from swarmops import _core
from swarmops.contracts.grid import HEADING_SHIFT, NONE, Action, Cell, Counter, Event, Heading, Task, Use


def test_both_languages_use_the_same_numbers() -> None:
    kinds = (Cell, Heading, Action, Event, Task, Counter, Use)
    python = {f"{kind.__name__}.{member.name}": int(member) for kind in kinds for member in kind}
    assert _core.vocabulary() == python | {"NONE": NONE, "HEADING_SHIFT": HEADING_SHIFT}


def test_the_compiler_says_who_it_is_and_with_which_options() -> None:
    name, options = _core.compiler().split(" ", 1)
    assert name in {"GNU", "Clang"}
    assert "-ffp-contract=off" in options  # without it, the last bit of a result depends on the compiler
