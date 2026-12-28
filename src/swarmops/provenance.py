"""Where a result comes from: the code, the machine and the libraries."""

import platform
import re
import shutil
import statistics
import subprocess  # nosec B404
import sys
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path
from typing import Final

from swarmops import _core
from swarmops.contracts.config import Strict

# What decides a result, from the root of the repository. The results themselves and the documents do not count.
_CODE: Final = tuple(f":/{path}" for path in ("src", "cpp", "cmake", "CMakeLists.txt", "pyproject.toml", "uv.lock"))


class Environment(Strict):
    """It is written next to every result, as `env.json`."""

    commit: str  # "unknown" outside a clone
    dirty: bool  # uncommitted code, or nobody can tell: `swarmops report` refuses to publish such a result
    package: str
    python: str
    system: str
    cpu: str
    cpu_mhz: int | None  # median clock of the cores when it was written: no time is published from a throttled machine
    gpu: str | None  # name and driver, when PyTorch is in use and sees one
    compiler: str  # of the native modules, with its flags
    versions: dict[str, str]  # of the installed dependencies


def describe() -> Environment:
    commit, dirty = _code()
    cpu, cpu_mhz = _processor()
    return Environment(
        commit=commit,
        dirty=dirty,
        package=version("swarmops"),
        python=platform.python_version(),
        system=platform.platform(),
        cpu=cpu,
        cpu_mhz=cpu_mhz,
        gpu=_graphics_card(),
        compiler=_core.compiler(),
        versions=_dependencies(),
    )


def _code() -> tuple[str, bool]:
    """The commit of this very file, if git has it. An installed package may be inside the clone of something else."""
    here = Path(__file__)
    try:
        _git(here.parent, "ls-files", "--error-unmatch", "--", here.name)
        return _git(here.parent, "rev-parse", "HEAD"), _git(here.parent, "status", "--porcelain", "--", *_CODE) != ""
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


def _git(folder: Path, *arguments: str) -> str:
    """Ask git, without a shell and with nothing that comes from outside."""
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("git")
    order = [git, "-C", str(folder), *arguments]
    run = subprocess.run(order, check=True, capture_output=True, text=True, timeout=30)  # noqa: S603  # nosec B603
    return run.stdout.strip()


def _processor() -> tuple[str, int | None]:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return platform.machine(), None
    name = re.search(r"^model name\s*: (.+)$", text, re.MULTILINE)
    clocks = [float(clock) for clock in re.findall(r"^cpu MHz\s*: ([\d.]+)$", text, re.MULTILINE)]
    return name[1] if name else platform.machine(), round(statistics.median(clocks)) if clocks else None


def _graphics_card() -> str | None:
    """If nobody has loaded PyTorch, no result depends on the card, and loading it here would take seconds."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    try:
        driver = Path("/sys/module/nvidia/version").read_text(encoding="utf-8").strip()
    except OSError:
        driver = "unknown"
    return f"{torch.cuda.get_device_name()}, driver {driver}"


def _dependencies() -> dict[str, str]:
    """Those that the package asks for, extras included, and that are installed."""
    names = {re.split(r"[^\w.-]", requirement, maxsplit=1)[0] for requirement in requires("swarmops") or []}
    installed: dict[str, str] = {}
    for name in sorted(names):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            continue
    return installed
