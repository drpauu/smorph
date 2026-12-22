from __future__ import annotations

import numpy as np

import smorph


def test_mesh(neuron):
    soma = neuron.soma
    assert len(soma.vertices) == 4 and len(soma.triangles) == 4
    assert soma.vertices.shape == (4, 3) and soma.vertices.dtype == np.float32
    assert soma.triangles.dtype == np.uint32
    assert repr(soma) == "Soma(vertices=4, triangles=4)"


def test_the_soma_is_its_mesh_only():
    """The topology and the measurements of the soma are computed from the mesh, not read."""
    public = {name for name in vars(smorph.Soma) if not name.startswith("_")}
    assert public == {"vertices", "triangles"}
    assert not hasattr(smorph, "MeshQuality") and not hasattr(smorph, "SomaMeasurements")
