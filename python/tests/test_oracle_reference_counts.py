"""A Python oracle must not change its reference count while the GIL is released.

gp_neb, run_ocineb and gp_minimize release the GIL for the whole search and
reacquire it for each oracle call. A std::function that captured the oracle by
value copies the Python object, and so changes its reference count, whenever
the search copies the function. nanobind built without NDEBUG aborts on that
with "attempted to change the reference count of a Python object while the
GIL was not held". Each case runs in its own interpreter so that an abort is
a test failure and not the end of the pytest session.
"""

import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("gpr_optim._core")

PRELUDE = textwrap.dedent(
    """
    import numpy as np
    import gpr_optim._core as core

    reactant = np.array([-0.558224, 1.441726])
    product = np.array([0.623499, 0.028038])

    def oracle(x):
        return float(np.sum(x**2)), 2.0 * np.asarray(x)
    """
)

# GP-OIE without gp_setup is refused after the search entry point has built
# its oracle function and released the GIL.
GP_NEB = """
config = core.GPNEBConfig()
config.mode = core.NEBMode.GP_OIE
config.verbose = False
try:
    core.gp_neb(oracle, reactant, product, 7, config)
except ValueError as error:
    assert "gp_setup" in str(error), error
else:
    raise SystemExit("gp_neb accepted GP-OIE without gp_setup")
"""

RUN_OCINEB = """
config = core.GPNEBConfig()
config.mode = core.NEBMode.GP_OIE
config.verbose = False
try:
    core.run_ocineb(oracle, reactant, product, 7, config, core.OCINEBConfig())
except ValueError as error:
    assert "gp_setup" in str(error), error
else:
    raise SystemExit("run_ocineb accepted GP-OIE without gp_setup")
"""

GP_MINIMIZE = """
atoms = core.AtomsConfiguration()
atoms.positions = np.zeros((1, 6))
atoms.is_frozen = np.zeros((1, 2), dtype=np.uint8)
atoms.id = np.array([[0, 1]], dtype=np.uint32)
atoms.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
core.initialize_atoms_config(
    atoms, np.array([0, 0], dtype=np.uint32), atoms.positions.copy(), -1.0, 1
)
config = core.MinimizationConfig()
config.verbose = False
config.max_oracle_calls = 3
x0 = np.array([0.0, 0.0, 0.0, 1.35, 0.0, 0.0])
result = core.gp_minimize(oracle, x0, atoms, config)
assert result.oracle_calls >= 1
"""


@pytest.mark.parametrize(
    "body",
    [GP_NEB, RUN_OCINEB, GP_MINIMIZE],
    ids=["gp_neb", "run_ocineb", "gp_minimize"],
)
def test_search_entry_point_does_not_touch_oracle_references_without_gil(body):
    script = PRELUDE + textwrap.dedent(body)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"exit status {result.returncode}\n{result.stdout}\n{result.stderr}"
    )
