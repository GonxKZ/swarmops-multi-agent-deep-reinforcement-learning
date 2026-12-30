"""Who may import whom. The reasons are in docs/decisiones/0001-modulos-y-registros.md."""

import ast
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

import swarmops

PACKAGE = Path(swarmops.__file__).parent

# Neither directly nor through another module.
FORBIDDEN = {
    "swarmops.learning": ("swarmops.simulators",),  # it is tested with tensors written by hand
    "swarmops.evaluation": ("swarmops.learning", "swarmops.training"),  # it reads traces, whoever played
    # It judges the native code. Each native module has its types in a file of its own.
    "swarmops.simulators.reference": tuple(f"swarmops.{types.stem}" for types in PACKAGE.glob("_*.pyi")),
}
ALONE = "swarmops.contracts"  # everybody shares it, so it may only import itself


def inside(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def imports(package: Path) -> dict[str, set[str]]:
    """Modules of the project that each module names in an `import`, also inside a function or for the types only."""
    files = {
        ".".join(["swarmops", *path.relative_to(package).with_suffix("").parts]).removesuffix(".__init__"): path
        for path in [*package.rglob("*.py"), *package.rglob("*.pyi")]
    }

    def named(module: str, path: Path) -> Iterator[str]:
        here = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
        for node in ast.walk(ast.parse(path.read_text(), path)):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = here[: len(here) - node.level + 1] if node.level else []
                source = ".".join([*base, *(node.module or "").split(".")]).strip(".")
                yield source
                yield from (f"{source}.{alias.name}" for alias in node.names)  # a module, or a name that is not a file

    return {module: {name for name in named(module, path) if name in files} for module, path in files.items()}


def mistakes(package: Path) -> list[str]:
    """Each forbidden import, with the way that leads to it."""
    graph = imports(package)
    found = [
        f"{module} -> {name}"
        for module in graph
        if inside(module, ALONE)
        for name in graph[module]
        if not inside(name, ALONE)
    ]
    for module in graph:
        forbidden = [name for source, names in FORBIDDEN.items() if inside(module, source) for name in names]
        ways = {module: module}
        queue = [module] if forbidden else []
        for current in queue:
            for name in graph[current] - ways.keys():
                ways[name] = f"{ways[current]} -> {name}"
                queue.append(name)
                if any(inside(name, other) for other in forbidden):
                    found.append(ways[name])
    return sorted(found)


def test_nobody_imports_what_it_should_not() -> None:
    assert len(imports(PACKAGE)) > 20
    assert mistakes(PACKAGE) == []


@pytest.mark.parametrize(
    ("file", "line", "mistake"),
    [
        ("contracts/grid.py", "from swarmops.registry import Registry", "contracts.grid -> swarmops.registry"),
        ("contracts/grid.py", "from ..registry import Registry", "contracts.grid -> swarmops.registry"),
        ("contracts/grid.py", "def late():\n    import swarmops.maps", "contracts.grid -> swarmops.maps"),
        ("learning/types.py", "from swarmops.simulators import SIMULATORS", "learning.types -> swarmops.simulators"),
        ("evaluation/other.py", "from swarmops import learning", "evaluation.other -> swarmops.learning"),
        (
            "simulators/warehouse.py",
            "from swarmops import _core",
            "simulators.reference -> swarmops.simulators.warehouse -> swarmops._core",
        ),
        ("maps/other.py", "import swarmops.learning.types\n", ""),
    ],
)
def test_one_added_on_purpose_is_found(tmp_path: Path, file: str, line: str, mistake: str) -> None:
    copy = tmp_path / "swarmops"
    shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    with (copy / file).open("a") as module:
        module.write(f"\n{line}\n")
    found = mistakes(copy)
    assert f"swarmops.{mistake}" in found if mistake else not found


def test_a_detour_is_found_too(tmp_path: Path) -> None:
    copy = tmp_path / "swarmops"
    shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "detour.py").write_text("from swarmops.simulators import SIMULATORS\n")
    (copy / "learning" / "other.py").write_text("import swarmops.detour\n")
    assert mistakes(copy) == ["swarmops.learning.other -> swarmops.detour -> swarmops.simulators"]
