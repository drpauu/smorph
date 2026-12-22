"""The code examples of the documentation run: the README and the ``>>>``
examples of the docstrings. A member that is renamed or removed fails here, not in the hands of a user."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import smorph

ROOT = Path(__file__).resolve().parents[1]


def _examples() -> list[tuple[str, str]]:
    found = []
    text = (ROOT / "README.md").read_text()
    found += [(f"README.md #{n}", m.group(1)) for n, m in enumerate(re.finditer(r"```python\n(.*?)```", text, re.S), 1)]
    for path in sorted((ROOT / "src" / "smorph").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                lines = [
                    line for line in (ast.get_docstring(node) or "").splitlines() if line.startswith((">>> ", "... "))
                ]
                if lines:
                    found.append(
                        (f"{path.name}: {getattr(node, 'name', 'module docstring')}", "\n".join(x[4:] for x in lines))
                    )
    return found


EXAMPLES = _examples()


def test_the_examples_are_found():
    assert len(EXAMPLES) >= 2, [name for name, _ in EXAMPLES]


@pytest.mark.parametrize(("name", "code"), EXAMPLES, ids=[name for name, _ in EXAMPLES])
def test_the_example_runs(name, code, files):
    # The files of the tests have 3 spines: the examples read spine 12 of a real neuron.
    code = re.sub(r'smorph\.load\("[^"]*\.smorph"\)', f"smorph.load({str(files['smorph'])!r})", code)
    code = code.replace('load(morph="n.morph", spines="n.spines")', "load()").replace("spines[12]", "spines[0]")
    exec(compile(code, name, "exec"), {"smorph": smorph, "__name__": "__example__"})
