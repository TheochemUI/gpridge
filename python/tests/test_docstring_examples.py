"""The examples in the docstrings of the public modules run as written.

``>>>`` examples run under doctest. ``Example::`` literal blocks are
extracted from the module docstrings and executed in a namespace that
supplies the objects the text leaves to the reader (``reactant``,
``product``, ``initial_atoms``, ...) and a stand-in for the exported
metatomic model that wraps ASE's EMT, a small fast potential. The blocks
name the same constructors and keyword arguments a user types, so a renamed
argument or a removed method fails here.
"""

import doctest
import importlib
import sys
import textwrap
import types

import pytest

ase = pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc100  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402

# The blocks ask for converged searches of ten images with the heaviest
# surrogate chain. The test checks the API they use, not the convergence,
# which the documentation pages assert on small problems, so each search
# stops after this many oracle calls.
SEARCH_STEPS = 3

DOCTEST_MODULES = ["gpr_optim._adapters"]
EXAMPLE_MODULES = ["gpr_optim", "gpr_optim.gp", "gpr_optim.surrogate"]


def literal_block(docstring, marker="Example::"):
    """The indented block that follows ``marker`` in ``docstring``."""
    lines = docstring.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == marker)
    body = []
    for line in lines[start + 1 :]:
        if line.strip() and not line.startswith((" ", "\t")):
            break
        body.append(line)
    return textwrap.dedent("\n".join(body)).strip("\n")


def hop_problem():
    """A hollow-to-hollow hop of a gold adatom on Al(100) with EMT."""
    slab = fcc100("Al", size=(2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Au", 1.9, "hollow")
    slab.pbc = [True, True, False]
    slab.set_constraint(FixAtoms(indices=range(len(slab) - 1)))
    spacing = slab.cell[0, 0] / 2
    product = slab.copy()
    product.positions[-1, 0] += spacing
    return slab, product


@pytest.fixture
def metatomic_stand_in(monkeypatch):
    """``MetatomicCalculator("model.pt")`` returns EMT."""
    calculator = types.ModuleType("metatomic.torch.ase_calculator")
    calculator.MetatomicCalculator = lambda path, **kwargs: EMT()
    torch = types.ModuleType("metatomic.torch")
    torch.ase_calculator = calculator
    package = types.ModuleType("metatomic")
    package.torch = torch
    monkeypatch.setitem(sys.modules, "metatomic", package)
    monkeypatch.setitem(sys.modules, "metatomic.torch", torch)
    monkeypatch.setitem(sys.modules, "metatomic.torch.ase_calculator", calculator)


@pytest.fixture
def bounded_searches(monkeypatch):
    from gpr_optim.dimer import GPDimer
    from gpr_optim.neb import GPNEB

    for driver in (GPDimer, GPNEB):
        run = driver.run

        def bounded(self, *args, __run=run, **kwargs):
            kwargs["steps"] = SEARCH_STEPS
            return __run(self, *args, **kwargs)

        monkeypatch.setattr(driver, "run", bounded)


@pytest.mark.parametrize("name", DOCTEST_MODULES)
def test_doctest_examples(name):
    module = importlib.import_module(name)
    results = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
    assert results.attempted > 0
    assert results.failed == 0


@pytest.mark.parametrize("name", EXAMPLE_MODULES)
def test_example_block_runs(name, metatomic_stand_in, bounded_searches):
    module = importlib.import_module(name)
    source = literal_block(module.__doc__)
    reactant, product = hop_problem()
    initial = reactant.copy()
    test_atoms = reactant.copy()
    test_atoms.positions[-1, 0] += 0.1
    namespace = {
        "reactant": reactant,
        "product": product,
        "initial_atoms": initial,
        "test_atoms": test_atoms,
        "images": [reactant] + [reactant.copy() for _ in range(2)] + [product],
        "Surrogate": importlib.import_module("gpr_optim.surrogate").Surrogate,
    }
    exec(compile(source, f"<{name} docstring>", "exec"), namespace)
