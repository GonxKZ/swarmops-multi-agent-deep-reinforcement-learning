"""Which hypotheses were written when somebody opened a test suite."""

import subprocess
from pathlib import Path

import pytest

from swarmops.evaluation import hypotheses


def git(folder: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=Somebody", "-c", "user.email=somebody@example.org", "-c", "commit.gpgsign=false")
    options = ("-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=always", *identity)
    order = ["git", *options, *arguments]
    return subprocess.run(order, cwd=folder, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603


def commit(folder: Path, name: str, text: str) -> str:
    """Write a file and put it in a commit of its own."""
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)
    git(folder, "add", "--force", name)
    git(folder, "commit", "--quiet", "--message", f"docs: write {name}")
    return git(folder, "rev-parse", "HEAD")


def use(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As if the package were loaded from this clone."""
    monkeypatch.setattr(hypotheses, "__file__", str(folder / "src" / "swarmops" / "evaluation" / "hypotheses.py"))


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "clone"
    folder.mkdir()
    git(folder, "init", "--quiet")
    commit(folder, "src/swarmops/evaluation/hypotheses.py", "code\n")
    use(folder, monkeypatch)
    return folder


def test_it_is_the_commit_that_wrote_them_last(clone: Path) -> None:
    commit(clone, "experiments/hipotesis.md", "H1\n")
    written = commit(clone, "experiments/hipotesis.md", "H1 and H2\n")
    commit(clone, "README.md", "later\n")
    (clone / "README.md").write_text("and this does not matter\n")
    assert hypotheses.commit() == written


def test_they_have_to_be_written(clone: Path) -> None:
    with pytest.raises(ValueError, match=r"experiments/hipotesis\.md"):
        hypotheses.commit()
    (clone / "experiments").mkdir()
    (clone / "experiments" / "hipotesis.md").write_text("H1\n")
    with pytest.raises(ValueError, match=r"experiments/hipotesis\.md"):
        hypotheses.commit()


@pytest.mark.parametrize("change", ["H1, now that I have seen the results\n", None])
def test_nobody_changes_them_on_the_way(clone: Path, change: str | None) -> None:
    commit(clone, "experiments/hipotesis.md", "H1\n")
    file = clone / "experiments" / "hipotesis.md"
    file.unlink() if change is None else file.write_text(change)
    with pytest.raises(ValueError, match="not in a commit"):
        hypotheses.commit()


def test_somebody_has_deleted_them(clone: Path) -> None:
    """The last commit that touched them is not the one that wrote them, and what there is now is in none."""
    commit(clone, "experiments/hipotesis.md", "H1\n")
    git(clone, "rm", "--quiet", "experiments/hipotesis.md")
    commit(clone, ".gitignore", "experiments/\n")
    with pytest.raises(ValueError, match="not in a commit"):
        hypotheses.commit()
    (clone / "experiments").mkdir()
    (clone / "experiments" / "hipotesis.md").write_text("H1, now that I have seen the results\n")
    with pytest.raises(ValueError, match="not in a commit"):
        hypotheses.commit()


def test_a_clone_without_its_history_does_not_know(
    clone: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There, Git takes the oldest commit that it has for the one that wrote every file."""
    commit(clone, "experiments/hipotesis.md", "H1\n")
    commit(clone, "README.md", "later\n")
    git(tmp_path, "clone", "--quiet", "--depth", "1", clone.as_uri(), "shallow")
    use(tmp_path / "shallow", monkeypatch)
    with pytest.raises(ValueError, match="unshallow"):
        hypotheses.commit()


def test_outside_a_clone_nobody_knows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="clone"):
        hypotheses.commit()


@pytest.mark.usefixtures("clone")
def test_without_git_nobody_knows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(ValueError, match="clone"):
        hypotheses.commit()
