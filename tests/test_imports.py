"""smorph is the reader: ``import smorph`` and ``load()`` need numpy and h5py only (MorphIO is imported by
``to_morphio()`` only), and a package that extends
the readers makes smorph build its subclasses through the class attributes of the objects."""

from __future__ import annotations

import ast
import subprocess
import sys

import smorph

#: What the reader must not load: the libraries of the analyses, the plots and the views, and MorphIO until
#: ``to_morphio()``.
OTHERS = ("matplotlib", "anywidget", "pylmesh", "scipy", "morphio")


def _loaded(statement: str) -> list[str]:
    """The names of ``OTHERS`` in ``sys.modules`` after ``statement``, run in a fresh interpreter."""
    code = f"import sys; {statement}; print([m for m in {OTHERS!r} if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return ast.literal_eval(result.stdout.strip().splitlines()[-1])


def test_importing_smorph_loads_nothing_but_numpy_and_h5py():
    assert _loaded("import smorph") == []


def test_loading_and_reading_a_file_loads_nothing_but_numpy_and_h5py(files):
    statement = (
        f"import smorph; n = smorph.load({str(files['smorph'])!r}); "
        "n.soma.vertices, n.arbors.sections[0].diameters, n.spines[0].mesh; n.close()"
    )
    assert _loaded(statement) == []


def test_to_morphio_loads_morphio(files):
    statement = f"import smorph; n = smorph.load({str(files['smorph'])!r}); n.to_morphio(); n.close()"
    assert _loaded(statement) == ["morphio"]


def test_to_morphio_without_morphio_names_the_extra(files):
    """``sys.modules["morphio"] = None`` makes ``import morphio`` fail, as in an installation without the extra."""
    code = (
        "import sys; sys.modules['morphio'] = None; import smorph; "
        f"n = smorph.load({str(files['smorph'])!r})\n"
        "calls = [n.to_morphio, n.arbors.to_morphio, n.spines.to_morphio, n.spines[0].morphology.to_morphio, "
        "n.spines[0].skeleton_reference_frame.to_morphio]\n"
        "for call in calls:\n"
        "    try:\n"
        "        call()\n"
        "    except ImportError as error:\n"
        "        assert 'smorph[morphio]' in str(error), error\n"
        "    else:\n"
        "        raise SystemExit('no ImportError')\n"
        "print('ok')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# The factory hooks ------------------------------------------------------------------------------------
class Section(smorph.Section):
    pass


class Arbors(smorph.Arbors):
    section_class = Section


class Soma(smorph.Soma):
    pass


class Spine(smorph.Spine):
    pass


class Spines(smorph.Spines):
    spine_class = Spine


class Neuron(smorph.Neuron):
    soma_class = Soma
    arbors_class = Arbors
    spines_class = Spines


def test_a_subclass_of_the_neuron_builds_the_subclasses_of_its_components(files):
    with smorph.load(files["smorph"], neuron_class=Neuron) as n:
        assert type(n) is Neuron and type(n.soma) is Soma and type(n.arbors) is Arbors
        assert type(n.spines) is Spines
        sections = n.arbors.sections
        assert type(sections[0]) is Section and all(type(s) is Section for s in sections)
        assert all(type(s) is Section for s in sections[0:2]) and type(sections[0].children[0]) is Section
        assert type(n.spines[0]) is Spine and all(type(s) is Spine for s in n.spines)
        assert all(type(s) is Spine for s in n.spines.filter(has_mesh=True))
        assert isinstance(n.soma, smorph.Soma) and isinstance(n.spines[0], smorph.Spine)


def test_load_prefix_and_validate_take_the_class(files):
    directory = files["directory"]
    with smorph.load_prefix(directory, "cell", neuron_class=Neuron, validate=True) as n:
        assert type(n) is Neuron and type(n.arbors.sections[0]) is Section


def test_by_default_the_classes_are_those_of_smorph(files):
    with smorph.load(files["smorph"]) as n:
        assert type(n) is smorph.Neuron and type(n.soma) is smorph.Soma
        assert type(n.arbors.sections[0]) is smorph.Section and type(n.spines[0]) is smorph.Spine
