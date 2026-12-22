"""The version is the git tag of the release: the build reads it (hatch-vcs), and ``smorph.__version__`` reads it
from the metadata of the installed package."""

from __future__ import annotations

import re
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import smorph
from smorph import _version

ROOT = Path(__file__).resolve().parents[1]


def test_the_version_is_that_of_the_installed_package():
    from importlib.metadata import version

    assert smorph.__version__ == version("smorph")
    assert re.match(r"\d+(\.\d+)*", smorph.__version__)


def test_the_build_reads_the_git_tag():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["dynamic"] == ["version"] and "version" not in project["project"]
    assert project["tool"]["hatch"]["version"]["source"] == "vcs"
    assert "hatch-vcs" in " ".join(project["build-system"]["requires"])
    assert not (ROOT / ".version").exists()


def test_the_version_is_written_nowhere_else():
    """Nothing else holds the version as a literal, so it cannot get out of step."""
    version = smorph.__version__
    for path in [ROOT / "pyproject.toml", ROOT / "README.md", *(ROOT / "src").rglob("*.py")]:
        assert f'"{version}"' not in path.read_text(), f"{path.relative_to(ROOT)} holds the version {version}"


def test_a_source_tree_that_is_not_installed(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(_version, "version", missing)
    assert _version.read_version() == _version.UNKNOWN_VERSION
