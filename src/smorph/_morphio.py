"""The arbors as a MorphIO morphology: MorphIO reads the group ``/morphology/<neuron>`` of the file.

The group has the layout of an ``.h5`` morphology, so ``morphio.Collection(path).load(f"morphology/{neuron}")``
reads it. For that, ``points`` and ``structure`` are contiguous and uncompressed in the files: the
HDF5 library that MorphIO bundles cannot decode gzip. MorphIO opens the file by its path, so
the neuron may be closed (:meth:`~smorph.Neuron.close`, :meth:`~smorph.Neuron.load_all`). MorphIO is imported here,
the first time a morphology is asked for, and not by ``import smorph``.

How the rows map to MorphIO:

- The soma is the soma contour (row 0 of ``structure``): a ``SOMA_SIMPLE_CONTOUR`` of 3 points or more. MorphIO
  rejects a contour of a single point (a neuron with a single root), as it does for any ``.h5`` morphology.
- The section of row ``r`` of ``structure`` is the MorphIO section ``r - 1``: MorphIO numbers the sections
  from 0 and does not count the soma. A root section (``parent == 0``) has no parent in MorphIO.
- The fourth column of ``points`` is the diameter of every point.
- MorphIO stores the points as float32, so they are rounded.
- MorphIO has only the points and the sections. The details of the samples (profiles, ellipses, the
  diameters) and the soma mesh stay on the smorph objects.
- MorphIO does not check the tree: a section whose parent is not an earlier section gives a wrong morphology
  without an error. :func:`smorph.validate` reports it (``arbors.sections``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._io import FormatError

if TYPE_CHECKING:
    import morphio
    import morphio.mut

    from ._arbors import Arbors

__all__ = ["require_morphio", "to_morphio"]


def require_morphio() -> None:
    """Raises :class:`ImportError`, naming the extra to install, when MorphIO cannot be imported.

    MorphIO is an optional dependency (``pip install "smorph[morphio]"``): only the conversions to a MorphIO
    morphology import it.
    """
    try:
        import morphio
        import morphio.mut  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "MorphIO is needed to build a MorphIO morphology and cannot be imported: "
            'install it with the extra, pip install "smorph[morphio]".'
        ) from error


def to_morphio(arbors: Arbors, mutable: bool = False) -> morphio.Morphology | morphio.mut.Morphology:
    """The morphology that MorphIO reads from the group of the arbors: immutable (``morphio.Morphology``) or,
    with ``mutable=True``, mutable (``morphio.mut.Morphology``).

    Raises:
        ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
        FormatError: MorphIO cannot read the group: ``points`` or ``structure`` is compressed, or the group
            is not in the file. An error of MorphIO about the
            morphology itself (a soma contour of a single point) is raised as it is.
    """
    require_morphio()
    import morphio
    import morphio.mut

    group = arbors._neuron
    try:
        morphology = morphio.Collection(group.filename).load(group.path.lstrip("/"))
    except RuntimeError as error:
        reason = str(error).rstrip(".")
        raise FormatError(
            f"[ {group.filename} ] MorphIO cannot read the group [ {group.path} ]: {reason}. points and structure "
            "must be contiguous and uncompressed: MorphIO's HDF5 cannot decode gzip."
        ) from error
    return morphio.mut.Morphology(morphology) if mutable else morphology
