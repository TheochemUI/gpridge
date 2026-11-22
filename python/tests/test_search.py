# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The one-call searches ``neb``, ``dimer`` and ``minimize``.

The system is the Lennard-Jones pentamer of ``examples/lj-pentamer`` (the
built-in pair potential through ASE's ``LennardJones``), whose barrier is
0.6232 eV, and an Au adatom on a frozen Al(100) slab with EMT. Neither needs
an input download.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pytest

ase = pytest.importorskip("ase")
readcon = pytest.importorskip("readcon")

import gpr_optim  # noqa: E402
from ase import Atoms  # noqa: E402
from ase import io as ase_io  # noqa: E402
from ase.build import add_adsorbate, fcc100  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402
from ase.calculators.lj import LennardJones  # noqa: E402
from ase.constraints import FixAtoms, FixBondLength  # noqa: E402
from gpr_optim import _config, _inputs, search  # noqa: E402
from gpr_optim.errors import InvalidArgumentError  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "lj-pentamer"
LJ_BARRIER = 0.6232
BARRIER_TOL = 0.005
"""The model barrier at the stated epsilon and sigma, and the spread of the
barrier between surrogate profiles and builds (0.6228 to 0.6232 observed)."""


def lj():
    return LennardJones(epsilon=1.0, sigma=1.0, rc=30.0, smooth=False)


def read_con(name):
    # A .con file has no periodicity flags, so readcon marks all axes periodic;
    # the LJ pentamer is an isolated cluster in vacuum.
    atoms = readcon.read_first_frame(str(EXAMPLES / name)).to_ase()
    atoms.pbc = False
    return atoms


@pytest.fixture(scope="module")
def reactant():
    return read_con("reactant.con")


@pytest.fixture(scope="module")
def product():
    return read_con("product.con")


def softest_mode(atoms, calculator, step=1e-3):
    """Unit eigenvector of the lowest eigenvalue of the finite-difference Hessian."""
    n = 3 * len(atoms)
    base = atoms.get_positions().reshape(-1)
    hessian = np.zeros((n, n))
    probe = atoms.copy()
    probe.calc = calculator
    for i in range(n):
        gradients = []
        for sign in (1.0, -1.0):
            x = base.copy()
            x[i] += sign * step
            probe.set_positions(x.reshape(-1, 3))
            gradients.append(-probe.get_forces().reshape(-1))
        hessian[i] = (gradients[0] - gradients[1]) / (2.0 * step)
    _, vectors = np.linalg.eigh(0.5 * (hessian + hessian.T))
    return vectors[:, 0]


@pytest.fixture(scope="module")
def band(reactant, product):
    """One converged band, shared by the tests that only read it."""
    return gpr_optim.neb(reactant, product, lj())


@pytest.fixture(scope="module")
def near_saddle(reactant, product):
    start = reactant.copy()
    start.positions = 0.6 * reactant.positions + 0.4 * product.positions
    return start


class _RawPositionSpy(EMT):
    """EMT calculator recording the raw ``atoms.positions`` buffer on each call."""

    def __init__(self):
        super().__init__()
        self.seen_positions = []

    def calculate(self, atoms=None, properties=None, system_changes=None):
        target = self.atoms if atoms is None else atoms
        self.seen_positions.append(np.array(target.positions, copy=True))
        super().calculate(atoms, properties, system_changes)


def _periodic_slab():
    """Al(100) 3x2x2 slab with an Au hollow adsorbate and partial PBC [T, T, F]."""
    slab = fcc100("Al", size=(3, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Au", 1.9, "hollow")
    slab.pbc = [True, True, False]
    slab.set_constraint(FixAtoms(indices=range(len(slab) - 1)))
    return slab


def _cu_2x2_hop():
    """A relaxed Cu adatom on a frozen Cu(100) 2x2x2 slab, and the same slab
    with the adatom in the next hollow across the x = 0 boundary."""
    from ase.optimize import BFGS

    slab = fcc100("Cu", size=(2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Cu", 1.8, "hollow")
    slab.pbc = [True, True, False]
    slab.set_constraint(FixAtoms(indices=range(len(slab) - 1)))
    slab.calc = EMT()
    BFGS(slab, logfile=None).run(fmax=0.01)
    slab.calc = None
    lx = float(slab.cell[0, 0])
    final = slab.copy()
    final.positions[-1, 0] = (slab.positions[-1, 0] - 0.5 * lx) % lx
    return slab, final


def _assert_oracle_force_at_saddle(result):
    """The band of a 2x2 hop stopped on the EMT force at the saddle it returns.

    A fresh EMT call at the saddle gives the adatom force the search recorded
    there, its norm is the force the band converged on, and it is below fmax.
    """
    i = result.saddle_index
    assert result.convergence_status == "force_tolerance"
    assert result.measured[i]
    probe = result.saddle.copy()
    probe.calc = EMT()
    oracle = probe.get_forces()[-1]
    np.testing.assert_allclose(result.forces[i][-1], oracle, rtol=0, atol=1e-12)
    norm = float(np.linalg.norm(oracle))
    assert result.raw.neb_result.returned_true_force == pytest.approx(norm, rel=1e-12)
    assert norm < result.fmax


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------


def test_default_n_images_is_the_gprn_default():
    assert search.DEFAULT_N_IMAGES == 8
    assert gpr_optim.DEFAULT_N_IMAGES == 8


def test_entry_points_share_argument_names_and_defaults():
    signatures = {
        f.__name__: inspect.signature(f)
        for f in (gpr_optim.search.neb, gpr_optim.search.dimer, gpr_optim.minimize)
    }
    shared = (
        "fmax",
        "steps",
        "gp",
        "seed",
        "verbose",
        "logfile",
        "trajectory",
        "species",
        "cell",
        "pbc",
    )
    for name, sig in signatures.items():
        for argument in shared:
            assert argument in sig.parameters, f"{name} lacks {argument}"
        assert sig.parameters["fmax"].default is None
        assert sig.parameters["steps"].default is None
        assert sig.parameters["seed"].default == search.DEFAULT_SEED
        assert sig.parameters["verbose"].default is False
        assert "calculator" in sig.parameters
    assert "max_oracle_calls" in signatures["dimer"].parameters
    assert "max_oracle_calls" in signatures["minimize"].parameters


class _Stop(Exception):
    pass


def _band_settings(monkeypatch, *args, **kwargs):
    """The engine settings that neb() hands to the C++ search."""
    from gpr_optim.session import GPNEBSession

    seen = {}

    def compute(self, fmax, *rest, prepared=None, **more):
        seen["gpneb"] = _config.attributes(prepared.gpneb_config)
        seen["ocineb"] = _config.attributes(prepared.ocineb_config)
        raise _Stop

    monkeypatch.setattr(GPNEBSession, "compute", compute)
    with pytest.raises(_Stop):
        gpr_optim.neb(*args, **kwargs)
    return seen["gpneb"], seen["ocineb"]


def _changed(settings, library):
    """The settings that differ from the library, NaN equal to NaN."""
    return {
        name: settings[name]
        for name, value in library.items()
        if not (
            settings[name] == value
            or (
                isinstance(value, float)
                and np.isnan(value)
                and np.isnan(settings[name])
            )
        )
    }


def test_a_plain_band_runs_with_the_library_settings(monkeypatch, reactant, product):
    from gpr_optim._core import GPNEBConfig, OCINEBConfig

    gpneb, ocineb = _band_settings(monkeypatch, reactant, product, lj())
    assert _changed(gpneb, _config.attributes(GPNEBConfig())) == {
        "has_initial_path": True,
        "n_atoms": 5,
        "verbose": False,
    }
    assert _changed(ocineb, _config.attributes(OCINEBConfig())) == {}
    assert gpneb["conv_tol"] == ocineb["force_tolerance"] == 0.05
    assert gpneb["max_outer_iter"] == 200
    assert gpneb["inner_conv_tol"] == 0.05
    assert str(gpneb["model_profile"]) == "GPModelProfile.EXTENDED"
    assert str(gpneb["acquisition"]) == "AcquisitionType.TPE"


def test_arguments_and_options_change_only_what_they_name(
    monkeypatch, reactant, product
):
    from gpr_optim._core import GPNEBConfig, OCINEBConfig

    gpneb, ocineb = _band_settings(
        monkeypatch,
        reactant,
        product,
        lj(),
        fmax=0.2,
        steps=7,
        model_profile="gprd_zbl",
        acquisition="max_variance",
        inner_conv_tol=1e-3,
        dimer_max_rot_iter=0,
    )
    changed = _changed(gpneb, _config.attributes(GPNEBConfig()))
    assert sorted(changed) == [
        "acquisition",
        "conv_tol",
        "has_initial_path",
        "inner_conv_tol",
        "max_outer_iter",
        "model_profile",
        "n_atoms",
        "verbose",
    ]
    assert (changed["conv_tol"], changed["max_outer_iter"]) == (0.2, 7)
    assert changed["inner_conv_tol"] == 1e-3
    assert str(changed["model_profile"]) == "GPModelProfile.GPRD_ZBL"
    assert str(changed["acquisition"]) == "AcquisitionType.MaxVariance"
    assert _changed(ocineb, _config.attributes(OCINEBConfig())) == {
        "dimer_max_rot_iter": 0,
        "force_tolerance": 0.2,
    }


def test_a_passed_gp_keeps_the_settings_of_its_chain(monkeypatch, reactant, product):
    from gpr_optim._core import GPNEBConfig

    gp = gpr_optim.GaussianProcess()
    gpneb, _ = _band_settings(monkeypatch, reactant, product, lj(), gp=gp)
    changed = _changed(gpneb, _config.attributes(GPNEBConfig()))
    assert changed.pop("use_hssvd_solver") is gp.chain.use_hssvd_backend is False
    assert changed == {"has_initial_path": True, "n_atoms": 5, "verbose": False}


def test_a_continued_band_keeps_the_settings_of_its_chain(
    monkeypatch, band, reactant, product
):
    import dataclasses

    from gpr_optim._core import (
        GPNEBConfig,
        HyperparameterOptimizationMode,
        UncertaintyMode,
    )

    library = _config.attributes(GPNEBConfig())
    assert library["use_hssvd_solver"] is True
    chain = gpr_optim.GaussianProcess(uncertainty="laplace", hyperparameters="inla")
    earlier = dataclasses.replace(
        band, gp=chain, model_profile="gprd_zbl", acquisition="max_variance"
    )
    reused, _ = _band_settings(monkeypatch, earlier)
    named, _ = _band_settings(
        monkeypatch,
        reactant,
        product,
        lj(),
        gp=chain,
        model_profile="gprd_zbl",
        acquisition="max_variance",
    )
    changed = _changed(reused, library)
    assert changed["use_hssvd_solver"] is chain.chain.use_hssvd_backend is False
    assert changed["uncertainty_mode"] == UncertaintyMode.LAPLACE_SLICE
    assert changed["hyperparameter_mode"] == HyperparameterOptimizationMode.INLA
    assert str(changed["model_profile"]) == "GPModelProfile.GPRD_ZBL"
    assert str(changed["acquisition"]) == "AcquisitionType.MaxVariance"
    skip = {"has_initial_path", "n_atoms"}
    assert {k: v for k, v in reused.items() if k not in skip} == {
        k: v for k, v in named.items() if k not in skip
    }
    other, _ = _band_settings(monkeypatch, earlier, model_profile="extended")
    assert str(other["model_profile"]) == "GPModelProfile.EXTENDED"


def test_the_seed_band_follows_the_band_flags_of_the_library(
    monkeypatch, reactant, product
):
    from gpr_optim import ase_bridge

    seen = []

    def record(r, p, n, *, path_method, spring_constant, sidpp_alpha):
        seen.append((n, path_method, spring_constant, sidpp_alpha))
        raise _Stop

    monkeypatch.setattr(ase_bridge, "images_from_endpoints", record)
    with pytest.raises(_Stop):
        gpr_optim.neb(reactant, product, lj())
    with pytest.raises(_Stop):
        gpr_optim.neb(
            reactant,
            product,
            lj(),
            path_method="idpp",
            spring_constant=2.0,
            sidpp_alpha=0.5,
        )
    assert seen == [(8, "linear", 5.0, 0.33), (8, "idpp", 2.0, 0.5)]
    assert _config.seed_path_method({"use_idpp": True, "use_sidpp": True}) == "sidpp"
    assert _config.seed_path_method({"use_idpp": True, "use_sidpp": False}) == "idpp"
    assert _config.seed_path_method({"use_idpp": False, "use_sidpp": True}) == "linear"


def test_dimer_and_minimize_run_with_the_library_settings(monkeypatch, near_saddle):
    import gpr_optim._core as core
    from gpr_optim.dimer import GPDimer

    runs = []

    def run(self, fmax=None, steps=None, **kwargs):
        runs.append((fmax, steps))
        raise _Stop

    monkeypatch.setattr(GPDimer, "run", run)
    with pytest.raises(_Stop):
        gpr_optim.dimer(near_saddle, lj())
    canonical = core.canonical_dimer_parameters(0)
    assert runs == [(canonical["T_dimer"], canonical["num_bigiter"])] == [(0.1, 300)]

    configs = []

    def gp_minimize(oracle, x0, atoms_config, cfg):
        configs.append((cfg.conv_tol, cfg.max_iter, cfg.max_oracle_calls))
        raise _Stop

    monkeypatch.setattr(core, "gp_minimize", gp_minimize)
    with pytest.raises(_Stop):
        gpr_optim.minimize(near_saddle, lj())
    library = core.MinimizationConfig()
    assert configs == [(library.conv_tol, library.max_iter, 0)] == [(0.005, 500, 0)]


def test_the_paper_preset_sets_the_tolerance_and_the_profile_of_a_band(
    monkeypatch, reactant, product
):
    from gpr_optim._core import GPNEBConfig, OCINEBConfig

    gpneb, ocineb = _band_settings(monkeypatch, reactant, product, lj(), preset="paper")
    assert _changed(gpneb, _config.attributes(GPNEBConfig())) == {
        "conv_tol": 0.0514221,
        "has_initial_path": True,
        "model_profile": gpr_optim.GPModelProfile.GPRD_ZBL,
        "n_atoms": 5,
        "verbose": False,
    }
    assert _changed(ocineb, _config.attributes(OCINEBConfig())) == {
        "force_tolerance": 0.0514221
    }


def test_an_argument_replaces_the_value_of_the_preset(monkeypatch, reactant, product):
    gpneb, ocineb = _band_settings(
        monkeypatch, reactant, product, lj(), preset="paper", fmax=0.2
    )
    assert (gpneb["conv_tol"], ocineb["force_tolerance"]) == (0.2, 0.2)
    assert gpneb["model_profile"] == gpr_optim.GPModelProfile.GPRD_ZBL
    gpneb, ocineb = _band_settings(
        monkeypatch, reactant, product, lj(), preset="paper", model_profile="extended"
    )
    assert (gpneb["conv_tol"], ocineb["force_tolerance"]) == (0.0514221, 0.0514221)
    assert gpneb["model_profile"] == gpr_optim.GPModelProfile.EXTENDED


def test_a_dimer_takes_the_tolerance_of_the_preset_and_keeps_its_profile(
    monkeypatch, near_saddle
):
    from gpr_optim.dimer import GPDimer

    runs = []

    def run(self, fmax=None, steps=None, **kwargs):
        runs.append((fmax, steps, self.model_profile))
        raise _Stop

    monkeypatch.setattr(GPDimer, "run", run)
    for kwargs in ({"preset": "paper"}, {"preset": "paper", "fmax": 0.2}):
        with pytest.raises(_Stop):
            gpr_optim.dimer(near_saddle, lj(), **kwargs)
    assert runs == [(0.0514221, 300, None), (0.2, 300, None)]


@pytest.mark.parametrize(
    ("preset", "message"),
    [
        ("published", "unknown preset 'published'; known presets: paper"),
        ("Paper", "unknown preset 'Paper'; known presets: paper"),
        (1, "preset must be the name of a preset, such as 'paper'; got 1"),
    ],
)
def test_an_unknown_preset_raises_invalid_argument_error(
    reactant, product, near_saddle, preset, message
):
    with pytest.raises(InvalidArgumentError, match=message):
        gpr_optim.neb(reactant, product, lj(), preset=preset)
    with pytest.raises(InvalidArgumentError, match=message):
        gpr_optim.dimer(near_saddle, lj(), preset=preset)


def test_the_name_checks_of_the_library_raise_invalid_argument_error(reactant, product):
    from gpr_optim.ase_bridge import images_from_endpoints
    from gpr_optim.baker_board import resolve_model_profile
    from gpr_optim.session import map_acquisition

    with pytest.raises(InvalidArgumentError, match="unknown model_profile"):
        resolve_model_profile("nope")
    with pytest.raises(InvalidArgumentError, match="unknown acquisition"):
        map_acquisition("nope")
    with pytest.raises(InvalidArgumentError, match="unknown path_method"):
        images_from_endpoints(reactant, product, 3, path_method="nope")


# ---------------------------------------------------------------------------
# callable packages
# ---------------------------------------------------------------------------


def test_neb_and_dimer_stay_packages_and_are_callable():
    import types

    import gpr_optim.dimer as dimer_package
    import gpr_optim.neb as neb_package

    assert isinstance(neb_package, types.ModuleType)
    assert isinstance(dimer_package, types.ModuleType)
    assert gpr_optim.neb is neb_package
    assert gpr_optim.neb.GPNEB is gpr_optim.GPNEB
    assert gpr_optim.dimer.GPDimer is gpr_optim.GPDimer
    assert callable(gpr_optim.neb) and callable(gpr_optim.dimer)
    with pytest.raises(InvalidArgumentError, match="needs a product"):
        gpr_optim.neb(Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]]))


def test_package_call_matches_search_function(reactant, product):
    via_package = gpr_optim.neb(reactant, product, lj(), steps=1)
    via_module = search.neb(reactant, product, lj(), steps=1)
    assert via_package.oracle_calls == via_module.oracle_calls
    assert via_package.stop_reason == via_module.stop_reason


# ---------------------------------------------------------------------------
# starting points
# ---------------------------------------------------------------------------


class TestAsAtoms:
    def test_atoms_are_copied_without_calculator(self, reactant):
        atoms = reactant.copy()
        atoms.calc = lj()
        out = _inputs.as_atoms(atoms)
        assert out is not atoms
        assert out.calc is None
        assert np.array_equal(out.positions, atoms.positions)

    def test_con_file_keeps_cell_and_fixed_atoms(self, tmp_path):
        atoms = Atoms(
            "Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[9, 9, 9], pbc=True
        )
        atoms.set_constraint(FixAtoms([0]))
        frame = readcon.ConFrame.from_ase(atoms)
        readcon.write_con(str(tmp_path / "a.con"), [frame])
        out = _inputs.as_atoms(tmp_path / "a.con")
        assert out.get_chemical_symbols() == ["Cu", "Cu"]
        assert np.allclose(out.cell.array, np.eye(3) * 9)
        assert _inputs.fixed_atom_indices(out) == [0]

    def test_xyz_file(self, tmp_path, reactant):
        ase_io.write(tmp_path / "a.xyz", reactant)
        out = _inputs.as_atoms(str(tmp_path / "a.xyz"))
        assert np.allclose(out.positions, reactant.positions)

    def test_array_with_symbols(self):
        out = _inputs.as_atoms([[0, 0, 0], [0, 0, 1.5]], species=["H", "H"])
        assert out.get_chemical_symbols() == ["H", "H"]
        assert not out.pbc.any()

    def test_flat_array_with_atomic_numbers_cell_and_pbc(self):
        out = _inputs.as_atoms(
            np.arange(6.0), species=[29, 29], cell=[8, 8, 8], pbc=True
        )
        assert out.get_atomic_numbers().tolist() == [29, 29]
        assert out.pbc.all()
        assert out.positions.shape == (2, 3)

    def test_formula_string_species(self):
        out = _inputs.as_atoms(np.zeros((3, 3)) + [[0], [1], [2]], species="H2O")
        assert out.get_chemical_symbols() == ["H", "H", "O"]

    def test_array_without_species_names_the_fix(self):
        with pytest.raises(InvalidArgumentError, match=r"species=\['Cu'"):
            _inputs.as_atoms(np.zeros((2, 3)), argument="reactant")

    def test_array_with_the_wrong_shape(self):
        with pytest.raises(InvalidArgumentError, match=r"shape \(n_atoms, 3\)"):
            _inputs.as_atoms(np.zeros((2, 2)), species=["H", "H"], argument="start")

    def test_species_count_mismatch(self):
        with pytest.raises(InvalidArgumentError, match="lists 3 atoms"):
            _inputs.as_atoms(np.zeros((2, 3)), species=["H", "H", "H"])

    def test_bad_species_symbol(self):
        with pytest.raises(InvalidArgumentError, match="chemical symbols"):
            _inputs.as_atoms(np.zeros((1, 3)), species=["Xx9"])

    def test_missing_file_names_the_argument(self):
        with pytest.raises(FileNotFoundError, match="reactant: the file"):
            _inputs.as_atoms("nowhere.con", argument="reactant")

    def test_unreadable_object(self):
        with pytest.raises(InvalidArgumentError, match="start"):
            _inputs.as_atoms(object(), argument="start")

    def test_unreadable_file_content(self, tmp_path):
        path = tmp_path / "bad.xyz"
        path.write_text("not a structure\n")
        with pytest.raises(InvalidArgumentError, match="ASE could not read"):
            _inputs.as_atoms(path)


class TestStructureFileFormats:
    """The format of a file comes from its content, not only its suffix."""

    def con_text(self):
        return (EXAMPLES / "reactant.con").read_text()

    def test_con_content_under_another_suffix(self, tmp_path, reactant):
        for name in ("start.dat", "start.txt", "start"):
            path = tmp_path / name
            path.write_text(self.con_text())
            out = _inputs.as_atoms(path)
            assert np.allclose(out.positions, reactant.positions)
            assert out.get_chemical_symbols() == reactant.get_chemical_symbols()

    def test_con_content_under_a_misleading_ase_suffix(self, tmp_path, reactant):
        path = tmp_path / "start.xyz"
        path.write_text(self.con_text())
        out = _inputs.as_atoms(path)
        assert np.allclose(out.positions, reactant.positions)

    def test_a_band_in_a_file_with_another_suffix(self, tmp_path):
        frames = list(readcon.read_all_frames(str(EXAMPLES / "reactant.con")))
        frames += list(readcon.read_all_frames(str(EXAMPLES / "product.con")))
        path = tmp_path / "band.con"
        readcon.write_con(str(path), frames)
        renamed = tmp_path / "band.dat"
        renamed.write_text(path.read_text())
        images = _inputs.as_images(renamed)
        assert len(images) == 2

    def test_an_xyz_file_still_goes_to_ase(self, tmp_path, near_saddle):
        ase_io.write(tmp_path / "start.xyz", near_saddle)
        out = _inputs.as_atoms(tmp_path / "start.xyz")
        assert np.allclose(out.positions, near_saddle.positions)

    def test_a_con_file_that_does_not_parse_names_the_file(self, tmp_path):
        path = tmp_path / "bad.con"
        path.write_text("not a structure\nat all\n")
        with pytest.raises(
            InvalidArgumentError, match=r"start: readcon could not read"
        ):
            _inputs.as_atoms(path)
        with pytest.raises(InvalidArgumentError, match="bad.con"):
            _inputs.as_atoms(path)

    def test_a_truncated_con_file_is_an_argument_error(self, tmp_path):
        path = tmp_path / "cut.con"
        path.write_text("".join(self.con_text().splitlines(keepends=True)[:6]))
        with pytest.raises(InvalidArgumentError, match="cut.con"):
            _inputs.as_atoms(path, argument="reactant")

    def test_an_empty_con_file_holds_no_frames(self, tmp_path):
        path = tmp_path / "empty.con"
        path.write_text("")
        with pytest.raises(InvalidArgumentError, match="holds no frames"):
            _inputs.as_atoms(path)

    def test_a_binary_file_goes_to_ase(self, tmp_path):
        path = tmp_path / "blob.dat"
        path.write_bytes(bytes(range(256)) * 20)
        with pytest.raises(InvalidArgumentError, match="ASE could not read"):
            _inputs.as_atoms(path)

    def test_a_file_that_neither_reader_knows(self, tmp_path):
        path = tmp_path / "junk.dat"
        path.write_text("hello\n")
        with pytest.raises(InvalidArgumentError, match="ASE could not read"):
            _inputs.as_atoms(path)

    def test_a_bad_observation_file_is_an_argument_error(self, tmp_path, near_saddle):
        path = tmp_path / "bad.con"
        path.write_text("junk\n")
        with pytest.raises(InvalidArgumentError, match=r"observations: readcon"):
            gpr_optim.dimer(near_saddle, lj(), observations=path)

    def test_observations_from_a_file_with_another_suffix(self, tmp_path, near_saddle):
        first = gpr_optim.dimer(near_saddle, lj(), trajectory=tmp_path / "t.con")
        renamed = tmp_path / "t.dat"
        renamed.write_text((tmp_path / "t.con").read_text())
        again = gpr_optim.dimer(first.saddle, lj(), observations=renamed)
        assert first.oracle_calls == 49
        assert again.oracle_calls == 31
        assert again.gp.n_observations == first.oracle_calls + again.oracle_calls


class TestAsImages:
    def test_single_geometry_is_not_a_band(self, reactant):
        assert _inputs.as_images(reactant) is None
        assert _inputs.as_images(np.zeros((2, 3)), species=["H", "H"]) is None

    def test_list_of_atoms_and_paths(self, reactant, product):
        out = _inputs.as_images([reactant, EXAMPLES / "product.con"])
        assert len(out) == 2
        assert np.allclose(out[1].positions, product.positions)

    def test_multi_frame_file(self, tmp_path, reactant, product):
        ase_io.write(tmp_path / "band.xyz", [reactant, product, reactant])
        assert len(_inputs.as_images(tmp_path / "band.xyz")) == 3

    def test_three_dimensional_array(self):
        array = np.zeros((4, 2, 3))
        array[:, 1, 2] = [1.0, 1.1, 1.2, 1.3]
        out = _inputs.as_images(array, species=["H", "H"])
        assert len(out) == 4

    def test_different_elements_are_refused(self):
        a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
        b = Atoms("HHe", positions=[[0, 0, 0], [0, 0, 1]])
        with pytest.raises(InvalidArgumentError, match=r"endpoint\[1\] orders"):
            _inputs.check_same_system([a, b], "endpoint")
        c = Atoms("H3", positions=[[0, 0, 0], [0, 0, 1], [0, 0, 2]])
        with pytest.raises(InvalidArgumentError, match="3 atoms"):
            _inputs.check_same_system([a, c], "endpoint")


# ---------------------------------------------------------------------------
# neb
# ---------------------------------------------------------------------------


class TestNEB:
    def test_result_of_a_converged_band(self, band):
        assert isinstance(band, gpr_optim.NEBResult)
        assert band.converged
        assert band.stop_reason == "converged"
        assert band.convergence_status == "force_tolerance"
        assert band.barrier == pytest.approx(LJ_BARRIER, abs=BARRIER_TOL)
        assert band.reverse_barrier == pytest.approx(band.barrier, abs=1e-6)
        assert len(band.images) == search.DEFAULT_N_IMAGES + 2
        assert band.energies.shape == (len(band.images),)
        assert band.energies.max() == band.energies[band.saddle_index]
        assert band.fmax == 0.05
        assert band.oracle_calls == 32
        assert band.oracle_calls_to_convergence == 32
        assert band.outer_iterations == 21
        assert band.elapsed_s > 0

    def test_oracle_evaluations_are_recorded_and_train_the_gp(self, band):
        assert len(band.evaluations) == band.oracle_calls
        assert band.gp.n_observations == band.oracle_calls
        assert band.gp.is_fit
        frame = band.evaluations[0]
        assert frame.get_forces().shape == (5, 3)
        assert np.isfinite(frame.get_potential_energy())

    def test_measured_images_carry_oracle_values(self, band):
        assert band.measured[0] and band.measured[-1]
        assert band.measured[band.saddle_index]
        assert not band.measured.all()
        assert np.isfinite(band.forces[band.measured]).all()
        assert np.isnan(band.forces[~band.measured]).all()
        calc = lj()
        for i in np.flatnonzero(band.measured):
            image = band.images[i].copy()
            image.calc = calc
            assert image.get_potential_energy() == pytest.approx(band.energies[i])
            assert np.allclose(image.get_forces(), band.forces[i])

    def test_saddle_and_tangent(self, band):
        saddle = band.saddle
        assert saddle.get_potential_energy() == pytest.approx(
            band.energies[band.saddle_index]
        )
        assert saddle.get_forces().shape == (5, 3)
        assert np.linalg.norm(band.tangent) == pytest.approx(1.0)
        assert band.positions.shape == (len(band.images), 5, 3)

    def test_endpoints_are_the_inputs(self, band, reactant, product):
        assert np.allclose(band.images[0].positions, reactant.positions)
        assert np.allclose(band.images[-1].positions, product.positions)

    def test_n_images_sets_the_band_length(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), n_images=4)
        assert len(result.images) == 6
        assert result.converged

    def test_calculator_defaults_to_the_one_on_reactant(self, reactant, product):
        start = reactant.copy()
        start.calc = lj()
        result = gpr_optim.neb(start, product)
        assert isinstance(result.calculator, LennardJones)
        assert result.converged

    def test_con_paths(self):
        result = gpr_optim.neb(
            EXAMPLES / "reactant.con", str(EXAMPLES / "product.con"), lj()
        )
        assert result.converged
        assert result.barrier == pytest.approx(LJ_BARRIER, abs=BARRIER_TOL)

    def test_xyz_paths(self, tmp_path, reactant, product):
        ase_io.write(tmp_path / "r.xyz", reactant)
        ase_io.write(tmp_path / "p.xyz", product)
        result = gpr_optim.neb(tmp_path / "r.xyz", tmp_path / "p.xyz", lj())
        assert result.converged

    def test_raw_arrays_with_species(self, reactant, product):
        result = gpr_optim.neb(
            reactant.positions,
            product.positions,
            lj(),
            species=reactant.get_chemical_symbols(),
        )
        assert result.converged
        assert result.barrier == pytest.approx(LJ_BARRIER, abs=BARRIER_TOL)

    def test_a_list_of_atoms_is_an_initial_band(self, reactant, product):
        seed = gpr_optim.neb(reactant, product, lj(), steps=1)
        start = [image.copy() for image in seed.images]
        result = gpr_optim.neb(start, calculator=lj())
        assert result.converged
        assert len(result.images) == len(start)

    def test_a_calculator_may_follow_a_band(self, reactant, product):
        seed = gpr_optim.neb(reactant, product, lj(), steps=1)
        start = [image.copy() for image in seed.images]
        result = gpr_optim.neb(start, lj())
        assert result.converged
        assert len(result.images) == len(start)

    def test_a_multi_frame_file_is_an_initial_band(self, tmp_path, band):
        ase_io.write(tmp_path / "band.xyz", band.images)
        result = gpr_optim.neb(tmp_path / "band.xyz", calculator=lj())
        assert result.converged
        assert len(result.images) == len(band.images)

    def test_an_array_band(self, band):
        result = gpr_optim.neb(
            band.positions, calculator=lj(), species=band.images[0].symbols
        )
        assert result.converged

    def test_two_frames_are_endpoints(self, reactant, product):
        result = gpr_optim.neb([reactant, product], calculator=lj(), n_images=3)
        assert len(result.images) == 5

    def test_continue_from_a_result(self, reactant, product):
        # A gprd_zbl band ends on measured forces below the tolerance, so the
        # continuation measures the endpoints and the climbing image only. An
        # extended band is searched again, at a cost that depends on the build.
        first = gpr_optim.neb(reactant, product, lj(), model_profile="gprd_zbl")
        before = list(first.evaluations)
        again = gpr_optim.neb(first, model_profile="gprd_zbl")
        assert again.converged
        assert again.gp is first.gp
        assert again.calculator is first.calculator
        assert len(again.images) == len(first.images)
        assert (first.oracle_calls, again.oracle_calls) == (16, 3)
        assert again.gp.n_observations == first.oracle_calls + again.oracle_calls

        # The continued result keeps the record of the earlier call, and the
        # earlier result keeps its own.
        assert len(before) == first.oracle_calls
        assert len(first.evaluations) == len(before)
        assert len(again.evaluations) == len(before) + again.oracle_calls
        assert all(a is b for a, b in zip(again.evaluations, before))
        seen = {
            np.ascontiguousarray(frame.get_positions()).tobytes()
            for frame in again.evaluations
        }
        for image, flag in zip(again.images, again.measured):
            key = np.ascontiguousarray(image.get_positions()).tobytes()
            assert bool(flag) == (key in seen)
        assert again.measured.sum() >= first.measured.sum()

    def test_climbing_off_reports_the_band_energy(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), climbing=False)
        assert result.barrier == pytest.approx(LJ_BARRIER, abs=0.05)
        assert result.barrier <= LJ_BARRIER + BARRIER_TOL

    def test_path_method_idpp(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), path_method="idpp")
        assert result.converged
        assert result.oracle_calls == 28

    def test_options_reach_the_session(self, reactant, product):
        result = gpr_optim.neb(
            reactant, product, lj(), geometric_spring=True, lbfgs_max_move=0.05
        )
        assert result.converged

    def test_step_budget_stops_the_search(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), steps=1)
        assert not result.converged
        assert result.stop_reason == "iteration_budget"
        assert (result.outer_iterations, result.oracle_calls) == (1, 3)

    def test_logfile_and_trajectory(self, tmp_path, reactant, product):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            logfile=tmp_path / "neb.log",
            trajectory=tmp_path / "neb.con",
        )
        rows = (tmp_path / "neb.log").read_text().splitlines()
        assert len(rows) == result.oracle_calls + 1
        frames = readcon.read_all_frames(str(tmp_path / "neb.con"))
        assert len(frames) == result.oracle_calls

    def test_shared_gp_collects_both_runs(self, reactant, product):
        first = gpr_optim.neb(reactant, product, lj(), steps=1)
        second = gpr_optim.neb(reactant, product, lj(), gp=first.gp, steps=1)
        assert second.gp is first.gp
        assert first.gp.n_observations == first.oracle_calls + second.oracle_calls

    def test_write_con_and_xyz(self, tmp_path, band):
        band.write(tmp_path / "band.con")
        frames = readcon.read_all_frames(str(tmp_path / "band.con"))
        assert len(frames) == len(band.images)
        assert frames[band.saddle_index].energy == pytest.approx(
            band.energies[band.saddle_index]
        )
        band.write(tmp_path / "band.xyz")
        assert len(ase_io.read(tmp_path / "band.xyz", index=":")) == len(band.images)

    def test_write_xyz_keeps_the_energies_and_forces(self, tmp_path, band):
        from ase.calculators.calculator import PropertyNotImplementedError

        band.write(tmp_path / "band.xyz")
        frames = ase_io.read(tmp_path / "band.xyz", index=":")
        assert band.measured.any()
        for i, frame in enumerate(frames):
            assert frame.get_potential_energy() == pytest.approx(
                band.energies[i], abs=1e-6
            )
            if band.measured[i]:
                assert np.allclose(frame.get_forces(), band.forces[i], atol=1e-6)
            else:
                with pytest.raises(PropertyNotImplementedError):
                    frame.get_forces()

    def test_repr_names_the_outcome(self, band):
        text = repr(band)
        assert "converged=True" in text and "barrier=" in text

    def test_fixed_atoms_that_do_not_move_are_accepted(self):
        slab = fcc100("Al", size=(2, 2, 2), vacuum=6.0)
        add_adsorbate(slab, "Au", 1.9, "hollow")
        slab.pbc = [True, True, False]
        slab.set_constraint(FixAtoms(indices=range(len(slab) - 1)))
        spacing = slab.cell[0, 0] / 2
        final = slab.copy()
        final.positions[-1, 0] += spacing
        # From the default linear band this hop converges too slowly for a
        # test; from an IDPP band it converges in seconds.
        result = gpr_optim.neb(slab, final, EMT(), path_method="idpp")
        assert result.converged
        assert result.oracle_calls == 18
        assert result.barrier == pytest.approx(0.344, abs=0.01)
        assert result.saddle_index == 5

    def test_frozen_slab(self):
        slab = _periodic_slab()
        frozen_ref = slab.positions[:-1].copy()
        lx = float(slab.cell[0, 0])
        ly = float(slab.cell[1, 1])
        spacing = lx / 3.0
        final = slab.copy()
        # Adjacent hollow across the x = 0 periodic boundary.
        final.positions[-1, 0] = (slab.positions[-1, 0] - spacing) % lx
        spy = _RawPositionSpy()
        result = gpr_optim.neb(slab, final, spy, n_images=5)
        assert result.converged
        assert result.barrier == pytest.approx(0.344, abs=0.02)

        # The path crossed the x = 0 periodic bridge rather than traversing the cell interior.
        saddle_x = float(result.saddle.positions[-1, 0]) % lx
        assert min(saddle_x, lx - saddle_x) < 0.15

        # The periodic cell (with open z zeroed) and packed moving count reach the engine.
        expected_cell = [lx, 0.0, 0.0, 0.0, ly, 0.0, 0.0, 0.0, 0.0]
        assert result.config.engine["gpneb"]["n_atoms"] == 1
        assert np.allclose(result.raw.prepared.gpneb_config.cell, expected_cell)
        assert np.allclose(result.raw.prepared.atoms_config.cell, expected_cell)
        assert list(result.raw.prepared.gp_params["cell_periodic"]) == [1, 1, 0]

        # Fixed slab atoms stay bitwise unchanged in the engine result, oracle calls, and band
        # without relying on FixAtoms.adjust_positions.
        assert spy.seen_positions
        for pos in spy.seen_positions:
            assert np.array_equal(pos[:-1], frozen_ref)
        for frame in result.evaluations:
            assert np.array_equal(frame.positions[:-1], frozen_ref)
        for i, img in enumerate(result.images):
            raw_img = np.asarray(result.raw.neb_result.image_positions(i))
            assert raw_img.size == 3
            stripped = img.copy()
            stripped.set_constraint()
            assert np.array_equal(stripped.positions[:-1], frozen_ref)

    def test_frozen_2x2_fcc100_slab(self):
        slab, final = _cu_2x2_hop()
        frozen_ref = slab.positions[:-1].copy()
        lx = float(slab.cell[0, 0])

        spy = _RawPositionSpy()
        result = gpr_optim.neb(slab, final, spy, n_images=5)
        assert result.converged
        assert result.oracle_calls == 16
        assert result.barrier == pytest.approx(0.4324, abs=0.02)
        _assert_oracle_force_at_saddle(result)

        saddle_x = float(result.saddle.positions[-1, 0]) % lx
        assert min(saddle_x, lx - saddle_x, abs(saddle_x - 0.5 * lx)) < 0.15
        for pos in spy.seen_positions:
            assert np.array_equal(pos[:-1], frozen_ref)

    def test_gprd_zbl_converges_the_frozen_2x2_fcc100_slab(self):
        slab, final = _cu_2x2_hop()
        result = gpr_optim.neb(slab, final, EMT(), n_images=5, model_profile="gprd_zbl")
        assert result.converged
        assert result.oracle_calls == 12
        assert result.barrier == pytest.approx(0.4324, abs=0.02)
        _assert_oracle_force_at_saddle(result)

    def test_calculators_are_called_once_per_oracle_call(self, reactant, product):
        calls = []

        class Counting(LennardJones):
            def calculate(self, *args, **kwargs):
                calls.append(1)
                super().calculate(*args, **kwargs)

        result = gpr_optim.neb(
            reactant, product, Counting(epsilon=1.0, sigma=1.0, rc=30.0, smooth=False)
        )
        assert len(calls) == result.oracle_calls


class TestNEBErrors:
    def test_missing_product(self, reactant):
        with pytest.raises(InvalidArgumentError, match="needs a product"):
            gpr_optim.neb(reactant, calculator=lj())

    def test_missing_calculator(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="calculator=<ase calculator>"):
            gpr_optim.neb(reactant, product)

    def test_calculator_without_energy(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="must be an ASE calculator"):
            gpr_optim.neb(reactant, product, calculator=object())

    def test_identical_endpoints(self, reactant):
        with pytest.raises(InvalidArgumentError, match="identical positions"):
            gpr_optim.neb(reactant, reactant, lj())

    def test_different_atoms(self, reactant):
        other = Atoms("He5", positions=reactant.positions)
        with pytest.raises(InvalidArgumentError, match="orders its elements"):
            gpr_optim.neb(reactant, other, lj())

    def test_band_and_product_together(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="product must be None"):
            gpr_optim.neb([reactant, reactant, product], product, lj())

    def test_band_with_a_wrong_n_images(self, reactant, product, band):
        with pytest.raises(InvalidArgumentError, match="does not match the band"):
            gpr_optim.neb(band.images, calculator=lj(), n_images=3)

    def test_continuing_with_a_product(self, band, product):
        with pytest.raises(InvalidArgumentError, match="product must be None"):
            gpr_optim.neb(band, product)

    def test_continuing_with_a_wrong_n_images(self, band):
        with pytest.raises(InvalidArgumentError, match="does not match the band"):
            gpr_optim.neb(band, n_images=3)

    def test_n_images_must_be_positive(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="n_images"):
            gpr_optim.neb(reactant, product, lj(), n_images=0)

    @pytest.mark.parametrize("fmax", [0.0, -1.0, float("nan"), "tight"])
    def test_bad_fmax(self, reactant, product, fmax):
        with pytest.raises(InvalidArgumentError, match="fmax must be a positive"):
            gpr_optim.neb(reactant, product, lj(), fmax=fmax)

    @pytest.mark.parametrize("steps", [0, -3, 2.5])
    def test_bad_steps(self, reactant, product, steps):
        with pytest.raises(InvalidArgumentError, match="steps must be"):
            gpr_optim.neb(reactant, product, lj(), steps=steps)

    def test_unknown_option_suggests_a_name(self, reactant, product):
        with pytest.raises(
            InvalidArgumentError, match="did you mean.*geometric_spring"
        ):
            gpr_optim.neb(reactant, product, lj(), geometric_sprin=True)

    def test_oracle_budget_is_not_offered(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="no max_oracle_calls"):
            gpr_optim.neb(reactant, product, lj(), max_oracle_calls=10)

    @pytest.mark.parametrize(
        "old, new", [("climb", "climbing"), ("oracle", "calculator")]
    )
    def test_names_of_the_other_api_name_the_right_one(
        self, reactant, product, old, new
    ):
        with pytest.raises(InvalidArgumentError, match=f"takes {new}="):
            gpr_optim.neb(reactant, product, lj(), **{old: True})

    def test_use_idpp_points_to_path_method(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="path_method"):
            gpr_optim.neb(reactant, product, lj(), use_idpp=False)

    def test_n_intermediate_points_to_n_images(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="n_images"):
            gpr_optim.neb(reactant, product, lj(), n_intermediate=3)

    def test_unknown_path_method(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="unknown path_method 'zigzag'"):
            gpr_optim.neb(reactant, product, lj(), path_method="zigzag")

    def test_unknown_model_profile(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="unknown model_profile 'nope'"):
            gpr_optim.neb(reactant, product, lj(), model_profile="nope")

    def test_unknown_acquisition(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="unknown acquisition 'nope'"):
            gpr_optim.neb(reactant, product, lj(), acquisition="nope")

    def test_moving_fixed_atom(self, reactant, product):
        held = reactant.copy()
        held.set_constraint(FixAtoms([0]))
        with pytest.raises(InvalidArgumentError, match="fixed atom 0"):
            gpr_optim.neb(held, product, lj())

    def test_every_atom_fixed(self, reactant, product):
        r = reactant.copy()
        p = reactant.copy()
        p.positions[-1, 0] += 0.2
        r.set_constraint(FixAtoms(range(len(r))))
        p.set_constraint(FixAtoms(range(len(p))))
        with pytest.raises(
            InvalidArgumentError, match="every atom of reactant is fixed"
        ):
            gpr_optim.neb(r, p, lj())

    def test_other_constraints(self, reactant, product):
        held = reactant.copy()
        held.set_constraint(FixBondLength(0, 1))
        with pytest.raises(InvalidArgumentError, match="FixBondLength"):
            gpr_optim.neb(held, product, lj())

    def test_a_gp_of_the_wrong_type(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="GaussianProcess"):
            gpr_optim.neb(reactant, product, lj(), gp="map")

    def test_one_geometry_and_a_calculator_need_a_product(self, reactant):
        with pytest.raises(InvalidArgumentError, match="product"):
            gpr_optim.neb(reactant, lj())

    def test_a_short_band(self, reactant):
        with pytest.raises(InvalidArgumentError, match="at least 3"):
            gpr_optim.neb([reactant], calculator=lj())


# ---------------------------------------------------------------------------
# dimer
# ---------------------------------------------------------------------------


class TestDimer:
    def test_warm_start_from_a_band(self, band):
        result = gpr_optim.dimer(band)
        assert isinstance(result, gpr_optim.DimerResult)
        assert result.converged
        assert result.stop_reason == "force_converged"
        assert result.certified
        assert np.isnan(result.curvature) or result.curvature < 0.0
        assert result.gp is band.gp
        assert result.calculator is band.calculator
        assert result.energy == pytest.approx(
            band.energies[band.saddle_index], abs=1e-2
        )

    def test_result_fields_match_the_oracle_at_the_saddle(self, band):
        result = gpr_optim.dimer(band)
        check = result.atoms.copy()
        check.calc = lj()
        assert check.get_potential_energy() == pytest.approx(result.energy, abs=1e-9)
        assert np.allclose(check.get_forces(), result.forces)
        assert result.forces.shape == (5, 3)
        assert np.linalg.norm(result.forces) < result.fmax
        assert result.atoms is result.saddle
        assert result.atoms.get_potential_energy() == pytest.approx(result.energy)

    def test_warm_start_extends_the_band_observations(self, band):
        before = band.gp.n_observations
        warm = gpr_optim.dimer(band)
        assert warm.gp.n_observations == before + warm.oracle_calls

    def test_cold_start_from_atoms(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj())
        assert result.converged
        assert result.energy == pytest.approx(-8.4806, abs=1e-3)
        assert result.mode.shape == (5, 3)
        assert np.linalg.norm(result.mode) == pytest.approx(search.DEFAULT_MODE_NORM)

    def test_mode_is_the_final_orientation(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj())
        assert result.converged
        assert result.outer_iterations == 14
        assert np.linalg.norm(result.mode) == pytest.approx(search.DEFAULT_MODE_NORM)
        assert np.linalg.norm(result.initial_mode) == pytest.approx(
            search.DEFAULT_MODE_NORM
        )
        assert not np.allclose(result.mode, result.initial_mode)
        # The final orientation lies along the softest mode of the true Hessian
        # at the saddle; the starting one, drawn at random, does not.
        softest = softest_mode(result.atoms, lj())
        along = abs(np.dot(result.mode.ravel(), softest)) / np.linalg.norm(result.mode)
        assert along > 0.99
        start = abs(np.dot(result.initial_mode.ravel(), softest)) / np.linalg.norm(
            result.initial_mode
        )
        assert start < 0.9

    def test_the_driver_keeps_both_orientations(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj())
        driver = result.raw
        assert np.allclose(result.initial_mode, driver.orient)
        assert np.linalg.norm(driver.final_orient) == pytest.approx(1.0)
        assert not np.allclose(driver.final_orient, driver.orient)

    def test_mode_is_the_initial_one_when_no_rotation_ran(self, band):
        result = gpr_optim.dimer(band)
        assert result.outer_iterations == 0
        assert np.allclose(result.mode, result.initial_mode)

    def test_the_final_mode_starts_a_later_search(self, near_saddle):
        first = gpr_optim.dimer(near_saddle, lj())
        second = gpr_optim.dimer(near_saddle, lj(), mode=first.mode)
        assert second.converged
        assert np.allclose(second.initial_mode, first.mode)

    def test_a_fixed_atom_has_no_orientation(self, near_saddle):
        start = near_saddle.copy()
        start.set_constraint(FixAtoms([0]))
        result = gpr_optim.dimer(start, lj())
        assert np.all(result.mode[0] == 0.0)
        assert np.all(result.initial_mode[0] == 0.0)
        assert np.linalg.norm(result.mode) == pytest.approx(search.DEFAULT_MODE_NORM)

    def test_calculator_on_the_start_is_used(self, near_saddle):
        start = near_saddle.copy()
        start.calc = lj()
        result = gpr_optim.dimer(start)
        assert result.converged

    def test_default_mode_is_reproducible_with_the_seed(self, near_saddle):
        a = gpr_optim.dimer(near_saddle, lj(), seed=7, steps=1)
        b = gpr_optim.dimer(near_saddle, lj(), seed=7, steps=1)
        c = gpr_optim.dimer(near_saddle, lj(), seed=8, steps=1)
        assert np.array_equal(a.initial_mode, b.initial_mode)
        assert not np.array_equal(a.initial_mode, c.initial_mode)

    def test_mode_array_is_rescaled(self, near_saddle, product):
        direction = product.positions - near_saddle.positions
        result = gpr_optim.dimer(near_saddle, lj(), mode=direction * 123.0)
        assert result.converged
        expected = direction / np.linalg.norm(direction) * search.DEFAULT_MODE_NORM
        assert np.allclose(result.initial_mode, expected)

    def test_flat_mode_is_accepted(self, near_saddle, product):
        direction = (product.positions - near_saddle.positions).reshape(-1)
        result = gpr_optim.dimer(near_saddle, lj(), mode=direction)
        assert result.converged

    def test_towards_a_geometry(self, near_saddle, product):
        result = gpr_optim.dimer(near_saddle, lj(), towards=product)
        assert result.converged
        direction = product.positions - near_saddle.positions
        expected = direction / np.linalg.norm(direction) * search.DEFAULT_MODE_NORM
        assert np.allclose(result.initial_mode, expected)

    def test_towards_a_file(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj(), towards=EXAMPLES / "product.con")
        assert result.converged

    def test_con_path_start(self, tmp_path, near_saddle):
        frame = readcon.ConFrame.from_ase(near_saddle)
        readcon.write_con(str(tmp_path / "start.con"), [frame])
        result = gpr_optim.dimer(tmp_path / "start.con", lj())
        assert result.converged

    def test_xyz_path_start(self, tmp_path, near_saddle):
        ase_io.write(tmp_path / "start.xyz", near_saddle)
        result = gpr_optim.dimer(str(tmp_path / "start.xyz"), lj())
        assert result.converged

    def test_array_start_with_species(self, near_saddle):
        result = gpr_optim.dimer(
            near_saddle.positions,
            lj(),
            species=near_saddle.get_chemical_symbols(),
        )
        assert result.converged

    def test_continue_from_a_result(self, near_saddle):
        first = gpr_optim.dimer(near_saddle, lj())
        again = gpr_optim.dimer(first)
        assert again.converged
        assert again.gp is first.gp
        assert again.calculator is first.calculator
        assert np.allclose(again.atoms.positions, first.atoms.positions, atol=1e-2)

    def test_observations_from_a_result_warm_start_a_new_gp(self, band):
        warm = gpr_optim.dimer(band.saddle, lj(), observations=band)
        assert warm.converged
        assert warm.gp is not band.gp
        assert warm.oracle_calls == 31
        assert warm.gp.n_observations == band.oracle_calls + warm.oracle_calls

    def test_observations_from_a_trajectory_file(self, tmp_path, reactant, product):
        first = gpr_optim.neb(
            reactant, product, lj(), trajectory=tmp_path / "oracle.con"
        )
        result = gpr_optim.dimer(
            first.saddle, lj(), observations=tmp_path / "oracle.con"
        )
        assert result.converged
        assert (first.oracle_calls, result.oracle_calls) == (32, 31)
        assert result.gp.n_observations == first.oracle_calls + result.oracle_calls

    def test_observations_without_results_are_refused(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match=r"observations\[0\]"):
            gpr_optim.dimer(near_saddle, lj(), observations=[near_saddle])

    def test_missing_observation_file(self, near_saddle):
        with pytest.raises(FileNotFoundError, match="observations"):
            gpr_optim.dimer(near_saddle, lj(), observations="gone.con")

    def test_oracle_budget(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=3)
        assert not result.converged
        assert result.stop_reason == "oracle_budget"
        assert result.oracle_calls == 3

    def test_step_budget(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj(), steps=1)
        assert not result.converged
        assert result.stop_reason == "iteration_budget"

    def test_wall_clock_limit(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj(), max_wall_seconds=1e-9)
        assert not result.converged

    def test_convergence_force_norm_option(self, near_saddle):
        # Without a budget the max-force-on-atom dimer stops uncertified from
        # this start after a few hundred calls; the budget ends it at five.
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            convergence_force_norm="max_force_on_atom",
            max_oracle_calls=5,
        )
        assert result.raw.convergence_force_norm == 2
        assert result.stop_reason == "oracle_budget"
        assert result.oracle_calls == 5

    def test_logfile_and_trajectory(self, tmp_path, near_saddle):
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            logfile=tmp_path / "dimer.log",
            trajectory=tmp_path / "dimer.con",
        )
        assert len((tmp_path / "dimer.log").read_text().splitlines()) == (
            result.oracle_calls + 1
        )
        assert len(readcon.read_all_frames(str(tmp_path / "dimer.con"))) == (
            result.oracle_calls
        )
        assert len(result.evaluations) == result.oracle_calls

    def test_write_con_and_xyz(self, tmp_path, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj())
        result.write(tmp_path / "saddle.con")
        frame = readcon.read_first_frame(str(tmp_path / "saddle.con"))
        assert frame.energy == pytest.approx(result.energy)
        result.write(tmp_path / "saddle.xyz")
        assert np.allclose(
            ase_io.read(tmp_path / "saddle.xyz").positions,
            result.atoms.positions,
            atol=1e-6,
        )

    def test_write_xyz_keeps_the_energy_and_forces(self, tmp_path, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj())
        result.write(tmp_path / "saddle.xyz")
        frame = ase_io.read(tmp_path / "saddle.xyz")
        assert frame.get_potential_energy() == pytest.approx(result.energy, abs=1e-6)
        assert np.allclose(frame.get_forces(), result.forces, atol=1e-6)

    def test_frozen_slab(self):
        slab = _periodic_slab()
        frozen_ref = slab.positions[:-1].copy()
        lx = float(slab.cell[0, 0])
        ly = float(slab.cell[1, 1])
        spacing = lx / 3.0
        start = slab.copy()
        # Start near x = lx, pointing across the periodic boundary towards the
        # hollow at x = spacing / 2; the two bridge Al atoms sit at x = 0 across
        # the boundary (~2.40 A by minimum image, ~8.58 A unwrapped).
        start.positions[-1, 0] = lx - 0.12 * spacing
        spy = _RawPositionSpy()
        result = gpr_optim.dimer(
            start, spy, towards=slab, parameters={"actdist_fro": 3.0}
        )
        assert result.converged
        saddle_x = float(result.atoms.positions[-1, 0]) % lx
        assert min(saddle_x, lx - saddle_x) < 0.05

        # The periodic cell (with open z zeroed) reached AtomsConfiguration and AtomicDimer,
        # activating the two x = 0 bridge Al neighbours across the periodic boundary.
        ac = gpr_optim.make_atoms_configuration(
            start,
            gp_params={"actdist_fro": 3.0},
            frozen_indices=list(range(len(start) - 1)),
        )
        assert ac.nn_frozen == 2
        expected_cell = [lx, 0.0, 0.0, 0.0, ly, 0.0, 0.0, 0.0, 0.0]
        assert np.allclose(result.raw.atoms_config.cell, expected_cell)
        assert result.raw.atoms_config.nn_frozen == 2
        assert list(result.raw.cell_periodic) == [1, 1, 0]
        assert np.allclose(
            np.asarray(result.raw.cell_dimensions).reshape(3, 3)[[0, 1]],
            slab.cell.array[[0, 1]],
        )

        # Fixed slab atoms stay bitwise unchanged in every oracle call and on the result.
        assert spy.seen_positions
        for pos in spy.seen_positions:
            assert np.array_equal(pos[:-1], frozen_ref)
        for frame in result.evaluations:
            assert np.array_equal(frame.positions[:-1], frozen_ref)
        stripped = result.atoms.copy()
        stripped.set_constraint()
        assert np.array_equal(stripped.positions[:-1], frozen_ref)
        assert np.all(result.forces[:-1] == 0.0)

    def test_repr_names_the_outcome(self, near_saddle):
        text = repr(gpr_optim.dimer(near_saddle, lj(), steps=1))
        assert text.startswith("DimerResult(converged=False")


class TestDimerErrors:
    def test_missing_calculator(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="calculator=<ase calculator>"):
            gpr_optim.dimer(near_saddle)

    def test_unknown_model_profile(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="unknown model_profile 'nope'"):
            gpr_optim.dimer(near_saddle, lj(), model_profile="nope")

    def test_mode_and_towards(self, near_saddle, product):
        with pytest.raises(InvalidArgumentError, match="not both"):
            gpr_optim.dimer(near_saddle, lj(), mode=np.ones((5, 3)), towards=product)

    def test_mode_with_the_wrong_size(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match=r"shape \(5, 3\)"):
            gpr_optim.dimer(near_saddle, lj(), mode=np.ones((4, 3)))

    def test_zero_mode(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="zero length"):
            gpr_optim.dimer(near_saddle, lj(), mode=np.zeros((5, 3)))

    def test_mode_that_is_not_numeric(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="mode must be an array"):
            gpr_optim.dimer(near_saddle, lj(), mode="random")

    def test_towards_with_other_atom_count(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="towards has 2 atoms"):
            gpr_optim.dimer(
                near_saddle,
                lj(),
                towards=Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]]),
            )

    def test_mode_on_fixed_atoms_only(self, near_saddle):
        held = near_saddle.copy()
        held.set_constraint(FixAtoms([0, 1, 2, 3]))
        mode = np.zeros((5, 3))
        mode[:4] = 1.0
        with pytest.raises(InvalidArgumentError, match="moving atoms"):
            gpr_optim.dimer(held, lj(), mode=mode)

    def test_everything_fixed(self, near_saddle):
        held = near_saddle.copy()
        held.set_constraint(FixAtoms(range(5)))
        with pytest.raises(InvalidArgumentError, match="every atom of start is fixed"):
            gpr_optim.dimer(held, lj())

    def test_other_constraints(self, near_saddle):
        held = near_saddle.copy()
        held.set_constraint(FixBondLength(0, 1))
        with pytest.raises(InvalidArgumentError, match="FixBondLength"):
            gpr_optim.dimer(held, lj())

    @pytest.mark.parametrize("budget", [0, -1, True])
    def test_bad_oracle_budget(self, near_saddle, budget):
        with pytest.raises(InvalidArgumentError, match="max_oracle_calls"):
            gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=budget)

    def test_unknown_option_suggests_a_name(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="convergence_force_norm"):
            gpr_optim.dimer(near_saddle, lj(), convergence_force_nrm="l2")

    def test_unknown_option_suggests_a_parameter_of_dimer_itself(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="did you mean max_oracle_calls"):
            gpr_optim.dimer(near_saddle, lj(), max_oracle_call=10)

    @pytest.mark.parametrize("old, new", [("orient", "mode"), ("oracle", "calculator")])
    def test_names_of_the_other_api_name_the_right_one(self, near_saddle, old, new):
        with pytest.raises(InvalidArgumentError, match=f"takes {new}="):
            gpr_optim.dimer(near_saddle, lj(), **{old: np.ones((5, 3))})

    def test_bad_fmax(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="fmax must be a positive"):
            gpr_optim.dimer(near_saddle, lj(), fmax=-0.1)

    def test_array_start_without_species(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="species="):
            gpr_optim.dimer(near_saddle.positions, lj())

    def test_missing_start_file(self):
        with pytest.raises(FileNotFoundError, match="start: the file"):
            gpr_optim.dimer("gone.con", lj())


# ---------------------------------------------------------------------------
# minimize
# ---------------------------------------------------------------------------


class TestMinimize:
    def test_atoms(self, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj())
        assert isinstance(result, gpr_optim.MinimizeResult)
        assert result.converged
        assert result.stop_reason == "converged"
        assert np.linalg.norm(result.forces) < result.fmax
        assert result.fmax == 0.005
        assert result.energy < -9.0
        assert result.oracle_calls == len(result.evaluations) == 21
        # 91 iterations in a meson build with use_openblas=false and shared
        # libraries, 90 in the wheel (use_openblas=true, static, forcefallback).
        assert 90 <= result.iterations <= 91
        assert len(result.energy_trajectory) == 17
        assert result.gp.is_fit
        assert result.gp.n_observations == result.oracle_calls
        assert result.atoms.get_potential_energy() == pytest.approx(result.energy)

    def test_the_minimum_is_the_product_or_reactant_energy(self, band, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj())
        assert result.energy == pytest.approx(band.energies[0], abs=1e-3)

    def test_final_energy_and_forces_are_oracle_values(self, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj())
        check = result.atoms.copy()
        check.calc = lj()
        assert check.get_potential_energy() == pytest.approx(result.energy)
        assert np.allclose(check.get_forces(), result.forces)

    def test_continue_from_a_result(self, near_saddle):
        first = gpr_optim.minimize(near_saddle, lj())
        second = gpr_optim.minimize(first)
        assert isinstance(second, gpr_optim.MinimizeResult)
        assert second.converged
        assert second.gp is first.gp
        assert second.calculator is first.calculator
        assert np.allclose(second.evaluations[0].positions, first.atoms.positions)
        assert first.oracle_calls == 21
        assert second.oracle_calls == 5
        assert second.gp.n_observations == first.oracle_calls + second.oracle_calls

    def test_a_result_start_takes_another_calculator(self, near_saddle):
        first = gpr_optim.minimize(near_saddle, lj())
        other = LennardJones(epsilon=1.0, sigma=1.0, rc=29.0, smooth=False)
        second = gpr_optim.minimize(first, other)
        assert second.calculator is other
        assert second.gp is first.gp

    def test_a_result_start_takes_another_gp(self, near_saddle):
        first = gpr_optim.minimize(near_saddle, lj())
        fresh = gpr_optim.GaussianProcess()
        second = gpr_optim.minimize(first, gp=fresh)
        assert second.gp is fresh

    def test_other_results_are_not_a_minimize_start(self, band):
        with pytest.raises(InvalidArgumentError, match="start"):
            gpr_optim.minimize(band)

    def test_con_path(self):
        result = gpr_optim.minimize(EXAMPLES / "reactant.con", lj())
        assert result.converged
        assert result.oracle_calls == 5

    def test_xyz_path(self, tmp_path, near_saddle):
        ase_io.write(tmp_path / "start.xyz", near_saddle)
        assert gpr_optim.minimize(tmp_path / "start.xyz", lj()).converged

    def test_array_with_species(self, near_saddle):
        result = gpr_optim.minimize(
            near_saddle.positions, lj(), species=near_saddle.get_chemical_symbols()
        )
        assert result.converged

    def test_calculator_on_the_start(self, near_saddle):
        start = near_saddle.copy()
        start.calc = lj()
        assert gpr_optim.minimize(start).converged

    def test_oracle_budget_is_never_exceeded(self, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj(), max_oracle_calls=2)
        assert result.oracle_calls == 2
        assert not result.converged
        assert result.stop_reason == "oracle_budget"

    def test_step_budget(self, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj(), steps=1)
        assert (result.iterations, result.oracle_calls) == (1, 6)
        assert not result.converged
        assert result.stop_reason == "iteration_budget"

    def test_shared_gp_and_files(self, tmp_path, near_saddle):
        first = gpr_optim.minimize(
            near_saddle,
            lj(),
            logfile=tmp_path / "min.log",
            trajectory=tmp_path / "min.con",
        )
        again = gpr_optim.minimize(near_saddle, lj(), gp=first.gp, steps=1)
        assert again.gp is first.gp
        assert len((tmp_path / "min.log").read_text().splitlines()) == (
            first.oracle_calls + 1
        )
        assert len(readcon.read_all_frames(str(tmp_path / "min.con"))) == (
            first.oracle_calls
        )

    def test_write(self, tmp_path, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj())
        result.write(tmp_path / "min.con")
        assert readcon.read_first_frame(str(tmp_path / "min.con")).energy == (
            pytest.approx(result.energy)
        )
        result.write(tmp_path / "min.xyz")
        frame = ase_io.read(tmp_path / "min.xyz")
        assert frame.get_potential_energy() == pytest.approx(result.energy, abs=1e-6)
        assert np.allclose(frame.get_forces(), result.forces, atol=1e-6)

    def test_frozen_slab(self):
        slab = _periodic_slab()
        frozen_ref = slab.positions[:-1].copy()
        lx = float(slab.cell[0, 0])
        ly = float(slab.cell[1, 1])
        spacing = lx / 3.0
        start = slab.copy()
        # Start near x = 0 on the side descending across the periodic boundary into
        # the hollow at x = lx - 0.5 * spacing; two bridge Al neighbours sit across x = 0.
        start.positions[-1, 0] = (-0.12 * spacing) % lx
        spy = _RawPositionSpy()
        result = gpr_optim.minimize(start, spy)
        assert result.converged

        # Raw engine coordinates and gradients keep fixed slab atoms bitwise unchanged
        # without relying on Atoms.set_positions / FixAtoms.adjust_positions.
        raw_final = np.asarray(result.raw.x_final, dtype=float).reshape(-1, 3)
        raw_grad = np.asarray(result.raw.g_final, dtype=float).reshape(-1, 3)
        assert np.array_equal(raw_final[:-1], frozen_ref)
        assert np.all(raw_grad[:-1] == 0.0)
        assert np.linalg.norm(raw_grad[-1]) < result.fmax
        assert spy.seen_positions
        for pos in spy.seen_positions:
            assert np.array_equal(pos[:-1], frozen_ref)
        for frame in result.evaluations:
            assert np.array_equal(frame.positions[:-1], frozen_ref)
        stripped = result.atoms.copy()
        stripped.set_constraint()
        assert np.array_equal(stripped.positions[:-1], frozen_ref)
        assert np.all(result.forces[:-1] == 0.0)

        # The periodic cell (with open z zeroed) and frozen mask reached AtomsConfiguration.
        expected_cell = [lx, 0.0, 0.0, 0.0, ly, 0.0, 0.0, 0.0, 0.0]
        ac = gpr_optim.make_atoms_configuration(start)
        assert ac.count_moving_atoms() == 1
        assert np.allclose(ac.cell, expected_cell)
        target_x = (slab.positions[-1, 0] - spacing) % lx
        min_x = float(raw_final[-1, 0]) % lx
        dx = abs(min_x - target_x)
        assert min(dx, lx - dx) < 0.05

    def test_repr(self, near_saddle):
        assert repr(gpr_optim.minimize(near_saddle, lj())).startswith(
            "MinimizeResult(converged=True"
        )

    def test_missing_calculator(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="calculator=<ase calculator>"):
            gpr_optim.minimize(near_saddle)

    @pytest.mark.parametrize("budget", [0, True])
    def test_bad_oracle_budget(self, near_saddle, budget):
        with pytest.raises(InvalidArgumentError, match="max_oracle_calls"):
            gpr_optim.minimize(near_saddle, lj(), max_oracle_calls=budget)

    def test_bad_fmax(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="fmax must be a positive"):
            gpr_optim.minimize(near_saddle, lj(), fmax=0.0)

    def test_other_constraints(self, near_saddle):
        held = near_saddle.copy()
        held.set_constraint(FixBondLength(0, 1))
        with pytest.raises(InvalidArgumentError, match="FixBondLength"):
            gpr_optim.minimize(held, lj())

    def test_every_atom_fixed(self, near_saddle):
        held = near_saddle.copy()
        held.set_constraint(FixAtoms(range(len(held))))
        with pytest.raises(InvalidArgumentError, match="every atom of start is fixed"):
            gpr_optim.minimize(held, lj())


def test_errors_are_value_errors_and_gpridge_errors(near_saddle):
    with pytest.raises(ValueError):
        gpr_optim.dimer(near_saddle)
    with pytest.raises(gpr_optim.GPRidgeError):
        gpr_optim.dimer(near_saddle)


def test_no_stray_files_are_written(tmp_path, monkeypatch, near_saddle):
    monkeypatch.chdir(tmp_path)
    gpr_optim.minimize(near_saddle, lj())
    assert os.listdir(tmp_path) == []
