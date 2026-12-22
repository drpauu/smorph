"""The arbors as a MorphIO morphology: MorphIO reads the group ``/morphology/<neuron>`` of the file."""

from __future__ import annotations

import h5py
import morphio
import morphio.mut
import numpy as np
import pytest

import smorph


def test_the_morphology_is_what_morphio_reads_from_the_file(neuron, files):
    read = morphio.Collection(str(files["morph"])).load("morphology/cell")  # named after the neuron
    built = neuron.to_morphio()
    assert isinstance(built, morphio.Morphology)
    assert built.soma_type == read.soma_type
    np.testing.assert_array_equal(built.soma.points, read.soma.points)
    assert len(built.sections) == len(read.sections)
    for a, b in zip(built.sections, read.sections, strict=True):
        assert (a.id, a.type, a.is_root) == (b.id, b.type, b.is_root)
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.diameters, b.diameters)


def test_what_morphio_reads_is_contiguous_and_uncompressed(files):
    """The format: MorphIO's own HDF5 cannot decode gzip, so ``points`` and ``structure`` have no filter."""
    with h5py.File(files["morph"]) as f:
        for name in ("points", "structure"):
            dataset = f[f"morphology/cell/{name}"]
            assert dataset.chunks is None and dataset.compression is None, name
            assert dataset.id.get_create_plist().get_nfilters() == 0, name


def test_how_the_rows_map_to_morphio(neuron):
    """Section ``i`` of smorph is section ``i`` of MorphIO: both number the sections without the soma. The fourth
    column of ``points`` is the diameter, and the soma is the soma contour."""
    morphology = neuron.to_morphio()
    assert len(morphology.sections) == len(neuron.sections)
    for section in neuron.sections:
        built = morphology.section(section.index)
        np.testing.assert_allclose(built.points, section.xyz, rtol=1e-6)
        np.testing.assert_allclose(built.diameters, section.effective_radii * 2, rtol=1e-6)
        assert int(built.type) == int(section.type)
        assert built.is_root == section.is_root
        assert built.is_root or built.parent.id == section.parent
        assert [c.id for c in built.children] == [c.index for c in section.children]
    np.testing.assert_allclose(morphology.soma.points, neuron.arbors.soma_contour, rtol=1e-6)
    # Two roots: two points, fewer than the three of a contour.
    assert morphology.soma_type == morphio.SomaType.SOMA_UNDEFINED


def test_mutable(neuron):
    morphology = neuron.to_morphio(mutable=True)
    assert isinstance(morphology, morphio.mut.Morphology)
    assert len(morphology.root_sections) == 2
    assert isinstance(neuron.arbors.to_morphio(), morphio.Morphology)


def test_a_neuron_without_arbors_has_no_morphology(files):
    with smorph.load(files["spines"]) as n:
        assert n.to_morphio() is None


def test_morphio_opens_the_file_by_its_path_so_the_neuron_may_be_closed(files):
    n = smorph.load(files["smorph"])
    assert n.arbors is not None  # the component is made while the file is open
    n.close()
    assert len(n.to_morphio().sections) == 3
    n = smorph.load(files["smorph"]).load_all()
    assert n.closed and len(n.to_morphio().sections) == 3


def test_a_compressed_points_is_reported_with_what_the_format_requires(files):
    """A file written before: MorphIO cannot decode gzip, and smorph says why."""
    with h5py.File(files["morph"], "r+") as f:
        points = f["morphology/cell/points"][:]
        del f["morphology/cell/points"]
        f.create_dataset("morphology/cell/points", data=points, compression="gzip", chunks=True)
    with smorph.load(files["morph"]) as n:
        assert n.arbors.points.shape == points.shape  # smorph itself reads it
        with pytest.raises(smorph.FormatError, match="contiguous and uncompressed"):
            n.to_morphio()


def test_a_soma_with_a_single_root_is_rejected_by_morphio(files, tmp_path):
    """MorphIO rejects a soma contour of one point, in any ``.h5`` morphology: its own error is raised."""
    target = tmp_path / "single.morph"
    with h5py.File(files["morph"]) as source, h5py.File(target, "w") as f:
        f.attrs.update(source.attrs)
        f.create_group("morphology")
        source.copy("morphology/detail", f["morphology"])
        points = source["morphology/cell/points"][:]
        f.create_group("morphology/cell")
        f["morphology/cell/points"] = np.vstack([points[:1], points[2:9]])  # one contour point, sections 1 and 2
        f["morphology/cell/structure"] = np.array([[0, 1, -1], [1, 3, 0], [5, 3, 1]], dtype=np.int64)
    with smorph.load(target) as n, pytest.raises(morphio.MorphioError, match="single point"):
        n.to_morphio()
