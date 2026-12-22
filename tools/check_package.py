"""Checks the built distributions of smorph: what a user installs.

    python tools/check_package.py dist/

The wheel holds the package ``smorph``, and nothing else at the top level; the wheel and the
source distribution carry the license; the dependencies of an installation are NumPy and h5py, and
nothing else (MorphIO is the extra ``morphio``).
``tox -e check-packaging`` builds the distributions, runs ``twine check`` and then this script.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

#: The dependencies of an installation of smorph (the extras aside).
DEPENDENCIES = {"h5py", "numpy"}


def _requirement_name(requirement: str) -> str:
    for separator in (";", "[", ">", "<", "=", "!", "~", " "):
        requirement = requirement.split(separator, 1)[0]
    return requirement.strip().lower()


def check_wheel(path: Path) -> list[str]:
    """The problems of a wheel."""
    problems = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = Parser().parsestr(archive.read(metadata_name).decode())
    top = {name.split("/", 1)[0] for name in names}
    info = {name for name in top if name.endswith(".dist-info")}
    if top - info != {"smorph"}:
        problems.append(f"the wheel has the top-level entries {sorted(top - info)}, not only smorph")
    if any(name.endswith("/.version") for name in names):
        problems.append("the wheel has a .version file; the version is the git tag")
    if not any(name.endswith(".dist-info/licenses/LICENSE") for name in names):
        problems.append("the wheel has no LICENSE")
    required = {_requirement_name(r) for r in metadata.get_all("Requires-Dist") or [] if "extra ==" not in r}
    if required != DEPENDENCIES:
        problems.append(f"the dependencies are {sorted(required)}, not {sorted(DEPENDENCIES)}")
    extras = {
        _requirement_name(r)
        for r in metadata.get_all("Requires-Dist") or []
        if r.replace('"', "'").endswith("extra == 'morphio'")
    }
    if extras != {"morphio"}:
        problems.append(f"the extra morphio requires {sorted(extras)}, not ['morphio']")
    if metadata.get("License-Expression") != "Apache-2.0":
        problems.append(f"the license is {metadata.get('License-Expression')!r}, not 'Apache-2.0'")
    return problems


def check_sdist(path: Path) -> list[str]:
    """The problems of a source distribution."""
    with tarfile.open(path) as archive:
        names = archive.getnames()
    return [] if any(name.endswith("/LICENSE") for name in names) else ["the source distribution has no LICENSE"]


def main(directory: str) -> int:
    folder = Path(directory)
    wheels, sdists = sorted(folder.glob("*.whl")), sorted(folder.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        print(f"Expected one wheel and one source distribution in {folder}, found {wheels + sdists}.")
        return 1
    problems = check_wheel(wheels[0]) + check_sdist(sdists[0])
    for problem in problems:
        print(f"error: {problem}")
    if not problems:
        print(
            f"{wheels[0].name} and {sdists[0].name}: the package, the version, the license and the dependencies "
            "are as expected."
        )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "dist"))
