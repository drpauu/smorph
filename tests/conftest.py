from __future__ import annotations

from pathlib import Path

import pytest

import smorph
from _writer import write_morph_file, write_smorph_file, write_spines_file


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    morph = write_morph_file(tmp_path / "cell.morph")
    spines = write_spines_file(tmp_path / "cell.spines")
    container = write_smorph_file(tmp_path / "cell.smorph", morph, spines)
    return {"morph": morph, "spines": spines, "smorph": container, "directory": tmp_path}


@pytest.fixture(params=["smorph", "parts"])
def neuron(request: pytest.FixtureRequest, files: dict[str, Path]):
    """The same neuron, read from the container and from its two parts."""
    if request.param == "smorph":
        n = smorph.load(files["smorph"])
    else:
        n = smorph.load(morph=files["morph"], spines=files["spines"])
    with n:
        yield n
