"""The version of smorph: the git tag of the release (``v0.1.0`` is ``0.1.0``), which the build (hatch-vcs) writes
into the metadata of the package. ``__version__`` reads it from there, so it is the version of the installed
distribution, and a development version (``0.1.1.dev3+g1a2b3c4``) between tags.

In an editable install the metadata is written when the package is installed, so reinstall after a new tag to
update it.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

#: The version of a source tree that is not installed (nothing to read it from).
UNKNOWN_VERSION = "0+unknown"


def read_version() -> str:
    """The version of the installed ``smorph`` distribution, or :data:`UNKNOWN_VERSION` when it is not installed."""
    try:
        return version("smorph")
    except PackageNotFoundError:
        return UNKNOWN_VERSION


__version__ = read_version()
