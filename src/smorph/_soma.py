"""The soma: ``/morphology/detail/soma``.

The soma is its mesh only. Its topology and its measurements (area, volume, bounding boxes, fitted shapes) are not
stored in the file: they are computed from the mesh.
"""

from __future__ import annotations

import numpy as np

from ._group import Group


class Soma:
    """The soma: its surface mesh, in the neuron frame, in micrometers."""

    def __init__(self, group: Group):
        self._group = group

    def __repr__(self) -> str:
        # The sizes of the datasets: the repr reads no data.
        return (
            f"Soma(vertices={self._group.shape('mesh/vertices')[0]}, "
            f"triangles={self._group.shape('mesh/triangles')[0]})"
        )

    @property
    def vertices(self) -> np.ndarray:
        """float32 ``[V, 3]``."""
        return self._group.read("mesh/vertices")

    @property
    def triangles(self) -> np.ndarray:
        """uint32 ``[T, 3]``: vertex indices of every triangle."""
        return self._group.read("mesh/triangles")
