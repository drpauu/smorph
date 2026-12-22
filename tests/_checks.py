"""Checks across the arbors and the spines of a neuron, which no invariant of one component sees."""

from __future__ import annotations

import numpy as np
import pytest

import smorph


def assert_the_attachment_is_on_the_arbors(neuron: smorph.Neuron, spines: list[smorph.Spine] | None = None) -> None:
    """A spine on the morphology is attached to a section of the arbors (``neuron.sections[afferent_section_id - 1]``),
    at ``afferent_segment_offset`` along its segment ``afferent_segment_id``, which is the fraction
    ``afferent_section_pos`` of the length of the section."""
    for spine in neuron.spines if spines is None else spines:
        if spine.afferent_section_id < 1:
            continue
        section = neuron.sections[spine.afferent_section_id - 1]
        xyz = section.xyz.astype(np.float64)
        start, stop = xyz[spine.afferent_segment_id], xyz[spine.afferent_segment_id + 1]
        direction = (stop - start) / np.linalg.norm(stop - start)
        center = [spine.afferent_center_x, spine.afferent_center_y, spine.afferent_center_z]
        np.testing.assert_allclose(center, start + direction * spine.afferent_segment_offset, atol=1e-3)
        lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        along = lengths[: spine.afferent_segment_id].sum() + spine.afferent_segment_offset
        assert spine.afferent_section_pos == pytest.approx(along / lengths.sum(), abs=1e-3)
