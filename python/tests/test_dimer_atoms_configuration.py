"""AtomicDimer.execute and GPDimer.run on an ASE structure."""

import numpy as np
import pytest

ase = pytest.importorskip("ase")


def _cu2():
    from ase import Atoms

    return Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )


def test_execute_rejects_an_uninitialized_atoms_configuration(harmonic_potential):
    from gpr_optim import AtomicDimer, Observation, PotentialWrapper
    from gpr_optim._adapters import atoms_config_from_ase
    from gpr_optim._api import default_parameters

    atoms = _cu2()
    n = 3 * len(atoms)
    params = default_parameters()
    empty = Observation()
    empty.R = np.zeros((0, n))
    empty.E = np.zeros((0, 1))
    empty.G = np.zeros((0, n))
    middle = Observation()
    middle.R = atoms.get_positions().reshape(1, -1)
    middle.E = np.zeros((0, 1))
    middle.G = np.zeros((0, n))
    orient = np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]]) / np.sqrt(2.0)

    dimer = AtomicDimer()
    dimer.initialize(params, empty, middle, orient, atoms_config_from_ase(atoms))
    with pytest.raises(ValueError, match="moving-atom set"):
        dimer.execute(PotentialWrapper(harmonic_potential))


def test_gp_dimer_runs_the_first_tutorial_example():
    from ase.calculators.emt import EMT
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    gp = GaussianProcess(uncertainty="map")
    dimer = GPDimer(_cu2(), oracle=EMT(), gp=gp)
    dimer.run(fmax=0.05, steps=200)
    assert dimer.oracle_calls > 0
    assert gp.n_observations > 0


def test_gp_dimer_forwards_a_model_profile_to_its_gp():
    from ase.calculators.emt import EMT
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    gp = GaussianProcess(uncertainty="map")
    dimer = GPDimer(_cu2(), oracle=EMT(), gp=gp, model_profile="gprd_zbl")
    dimer.run(fmax=0.05, steps=5)
    assert dimer.oracle_calls > 0


class _DoubleWell:
    """Pair energy a (r - 1)^2 (r - 2)^2: minima at 1 and 2, barrier top at 1.5."""

    @staticmethod
    def make():
        from ase.calculators.calculator import Calculator, all_changes

        class DoubleWell(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(
                self, atoms=None, properties=("energy",), system_changes=all_changes
            ):
                super().calculate(atoms, properties, system_changes)
                d = atoms.positions[1] - atoms.positions[0]
                r = np.linalg.norm(d)
                u = (r - 1.0) * (r - 2.0)
                dv = 8.0 * u * (2.0 * r - 3.0)
                f1 = -dv * d / r
                self.results["energy"] = 4.0 * u * u
                forces = np.zeros((len(atoms), 3))
                forces[0], forces[1] = -f1, f1
                self.results["forces"] = forces

        return DoubleWell()


def _h2(separation):
    from ase import Atoms

    return Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [separation, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )


def test_gp_dimer_finds_the_barrier_top_of_a_diatomic():
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    dimer = GPDimer(
        _h2(1.35),
        oracle=_DoubleWell.make(),
        gp=GaussianProcess(uncertainty="map"),
        verbose=False,
    )
    assert dimer.run(fmax=0.05, steps=100) is True
    assert dimer.termination_reason == "force_converged"
    separation = np.linalg.norm(dimer.atoms.positions[1] - dimer.atoms.positions[0])
    assert separation == pytest.approx(1.5, abs=0.05)


def test_gp_dimer_without_a_saddle_stops_at_its_limits():
    """Two Cu atoms under EMT have no first-order saddle: the run must end."""
    from ase.calculators.emt import EMT
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    capped = GPDimer(
        _cu2(), oracle=EMT(), gp=GaussianProcess(uncertainty="map"), verbose=False
    )
    capped.run(fmax=0.05, steps=3)
    assert capped.termination_reason in {"iteration_budget", "force_converged"}

    budget = GPDimer(
        _cu2(), oracle=EMT(), gp=GaussianProcess(uncertainty="map"), verbose=False
    )
    assert budget.run(fmax=1e-9, steps=1000, max_oracle_calls=8) is False
    assert budget.termination_reason == "oracle_budget"
    assert budget.oracle_calls <= 8 + 2


def test_a_zero_dimer_separation_is_an_error_not_a_search(harmonic_potential):
    from gpr_optim import AtomicDimer, Observation
    from gpr_optim._api import default_parameters
    from gpr_optim.ase_bridge import make_atoms_configuration

    atoms = _cu2()
    n = 3 * len(atoms)
    params = default_parameters()
    params["dimer_sep"] = 0.0
    empty = Observation()
    empty.R = np.zeros((0, n))
    empty.E = np.zeros((0, 1))
    empty.G = np.zeros((0, n))
    middle = Observation()
    middle.R = atoms.get_positions().reshape(1, -1)
    middle.E = np.zeros((0, 1))
    middle.G = np.zeros((0, n))
    orient = np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]]) / np.sqrt(2.0)

    dimer = AtomicDimer()
    # A separation that cannot define a dimer is refused at initialization,
    # before any search step or oracle call.
    with pytest.raises(ValueError, match="dimer_sep"):
        dimer.initialize(params, empty, middle, orient, make_atoms_configuration(atoms))


def test_default_parameters_define_a_dimer():
    from gpr_optim._api import default_parameters, preset_parameters

    for params in (default_parameters(), preset_parameters("fast")):
        assert params["dimer_sep"] > 0.0
        assert params["T_dimer"] > 0.0
        assert params["method_rot"] == "LBFGS_alg"
        assert params["num_bigiter"] > 0


def test_default_outer_phases_come_from_the_canonical_parameters():
    """The Python driver does not keep a second outer-phase budget."""
    from gpr_optim._core import canonical_dimer_parameters
    from gpr_optim.dimer._driver import dimer_run_parameters

    for verbose in (False, True):
        canonical = canonical_dimer_parameters(1 if verbose else 0)
        params = dimer_run_parameters(0.0514221, None, verbose=verbose)
        assert params["num_bigiter"] == canonical["num_bigiter"]
        assert params["T_dimer"] == 0.0514221
    assert dimer_run_parameters(0.05, 7, verbose=False)["num_bigiter"] == 7


def test_canonical_dimer_parameters_complete_the_zero_defaults():
    from gpr_optim._api import default_parameters
    from gpr_optim._core import _validate_parameters, canonical_dimer_parameters

    params = default_parameters()
    params.update(canonical_dimer_parameters())
    _validate_parameters(params)
    assert params["dimer_sep"] > 0.0
    assert params["T_dimer"] > 0.0
    assert params["num_bigiter"] > 0
    assert params["method_rot"] == "LBFGS_alg"


def _h2_with_bystander(fixed_index):
    """H2 pair (atoms 0, 1) plus a distant atom 2 the calculator ignores."""
    from ase import Atoms
    from ase.constraints import FixAtoms

    atoms = Atoms(
        "H3",
        positions=[[0.0, 0.0, 0.0], [1.35, 0.0, 0.0], [0.3, 4.1, 0.2]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    atoms.set_constraint(FixAtoms(indices=fixed_index))
    return atoms


def test_gp_dimer_leaves_fixed_atoms_exactly_where_they_were():
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    atoms = _h2_with_bystander([0, 2])
    before = atoms.get_positions().copy()
    dimer = GPDimer(
        atoms,
        oracle=_DoubleWell.make(),
        gp=GaussianProcess(uncertainty="map"),
        verbose=False,
    )
    assert dimer.run(fmax=0.05, steps=100) is True
    after = dimer.atoms.get_positions()
    assert np.array_equal(after[[0, 2]], before[[0, 2]])
    assert not np.array_equal(after[1], before[1])
    assert np.linalg.norm(after[1] - after[0]) == pytest.approx(1.5, abs=0.05)
    # the caller's own Atoms object is not touched
    assert np.array_equal(atoms.get_positions(), before)


def test_resume_after_index_reconstructs_frozen_atoms_for_the_oracle():
    """A frozen bystander stays in the frame the certificate sends to Python.

    The dimer stores moving coordinates only. The search expands them
    before the oracle. The index continuation has to do the same, or
    set_positions rejects the short vector.
    """
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    atoms = _h2_with_bystander([2])
    before = atoms.get_positions().copy()
    dimer = GPDimer(
        atoms,
        oracle=_DoubleWell.make(),
        gp=GaussianProcess(uncertainty="map"),
        verbose=False,
    )
    assert dimer.run(fmax=0.05, steps=30) is True
    frozen = dimer.atoms.get_positions()[2].copy()
    dimer.resume_after_index("higher_order")
    assert np.array_equal(dimer.atoms.get_positions()[2], frozen)
    assert np.array_equal(atoms.get_positions(), before)


def test_resume_after_index_refits_the_observations_it_appends():
    """The certificate callback appends rows. The shared GP has to be refit.

    ``run`` fits after the search. The continuation uses that same callback,
    so a later stage would otherwise train on the pre-certificate set.
    """
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    gp = GaussianProcess(uncertainty="map")
    fits = []
    real_fit = gp.fit

    def counting_fit(*args, **kwargs):
        fits.append(gp.n_observations)
        return real_fit(*args, **kwargs)

    gp.fit = counting_fit
    dimer = GPDimer(
        _h2_with_bystander([2]),
        oracle=_DoubleWell.make(),
        gp=gp,
        verbose=False,
    )
    assert dimer.run(fmax=0.05, steps=30) is True
    fitted = len(fits)
    observed = gp.n_observations
    dimer.resume_after_index("higher_order")
    assert gp.n_observations > observed
    assert len(fits) == fitted + 1
    assert fits[-1] == gp.n_observations


def test_gp_dimer_refuses_a_constraint_it_cannot_honour():
    from ase.constraints import FixBondLength
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    atoms = _h2_with_bystander([2])
    atoms.set_constraint([*atoms.constraints, FixBondLength(0, 1)])
    with pytest.raises(ValueError, match="FixBondLength"):
        GPDimer(
            atoms,
            oracle=_DoubleWell.make(),
            gp=GaussianProcess(uncertainty="map"),
            verbose=False,
        )


def test_gp_dimer_refuses_to_fix_every_atom():
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    with pytest.raises(ValueError, match="not fixed"):
        GPDimer(
            _h2_with_bystander([0, 1, 2]),
            oracle=_DoubleWell.make(),
            gp=GaussianProcess(uncertainty="map"),
            verbose=False,
        )


def test_gp_dimer_finds_the_bridge_saddle_of_an_adatom_on_a_frozen_slab():
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    slab = fcc100("Al", size=(2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Au", 1.9, "hollow")
    slab.pbc = [True, True, False]
    slab.set_constraint(FixAtoms(indices=range(len(slab) - 1)))
    hollow = slab.positions[-1].copy()
    spacing = slab.cell[0, 0] / 2
    slab.positions[-1, 0] += 0.6 * spacing
    fixed_before = slab.get_positions()[:-1].copy()

    dimer = GPDimer(
        slab, oracle=EMT(), gp=GaussianProcess(uncertainty="map"), verbose=False
    )
    assert dimer.run(fmax=0.05, steps=60) is True
    assert dimer.termination_reason == "force_converged"
    assert dimer.oracle_calls <= 30
    after = dimer.atoms.get_positions()
    assert np.array_equal(after[:-1], fixed_before)
    # the bridge site lies half a site spacing from the hollow
    assert (after[-1] - hollow)[0] == pytest.approx(spacing / 2, abs=0.1)
