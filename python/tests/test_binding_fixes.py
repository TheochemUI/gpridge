# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Regression tests for the binding fixes found by the documentation audit.

Each test fails on the code before the fix it covers.
"""

from __future__ import annotations

import ctypes
import io
import json
import os
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path
from typing import ClassVar

import gpridge
import gpridge._core as core
import numpy as np
import pytest
from gpridge._core import _validate_parameters
from gpridge.errors import InvalidArgumentError, NullHandleError

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Item 2: os.PathLike logfile
# ---------------------------------------------------------------------------


def _cu2(bond=2.4):
    from ase import Atoms

    return Atoms("Cu2", positions=[[0, 0, 0], [bond, 0, 0]], cell=[12.0] * 3)


def test_a_pathlike_logfile_opens_a_file(tmp_path):
    pytest.importorskip("ase")
    from ase.calculators.emt import EMT
    from gpridge._observers import OracleObservers

    log = tmp_path / "oracle.log"
    observers = OracleObservers("GPNEB", logfile=log)
    atoms = _cu2()
    atoms.calc = EMT()
    observers.notify(atoms, atoms.get_potential_energy(), atoms.get_forces())
    observers.close()
    lines = log.read_text().splitlines()
    assert lines[0].split() == ["Call", "Time", "Energy", "fmax"]
    assert lines[1].split()[:2] == ["GPNEB:", "1"]


def test_a_file_like_logfile_is_still_used_as_is():
    from gpridge._observers import OracleObservers

    stream = io.StringIO()
    observers = OracleObservers("GPNEB", logfile=stream)
    observers.close()
    assert not stream.closed


# ---------------------------------------------------------------------------
# Item 4: verbose=False / report_level=0 silence the C++ report
# ---------------------------------------------------------------------------


def _double_well_atoms():
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes

    class DoubleWell(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=all_changes
        ):
            super().calculate(atoms, properties, system_changes)
            d = atoms.positions[1] - atoms.positions[0]
            r = np.linalg.norm(d)
            u = (1.0 - r) * (2.0 - r)
            dv = 8.0 * u * (2.0 * r - 3.0)
            f1 = -dv * d / r
            self.results["energy"] = 4.0 * u * u
            self.results["forces"] = np.array([-f1, f1])

    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.35, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    atoms.calc = DoubleWell()
    return atoms


def _run_functional_dimer(report_level=None, **extra):
    """The functional-interface dimer of the tutorial, on the double well."""
    atoms = _double_well_atoms()
    pot_fn = gpridge.ase_potential(atoms)
    params = gpridge.default_parameters()
    params["T_dimer"] = 0.05
    params["sigma2"] = 1e-7
    params["jitter_sigma2"] = 0.0
    if report_level is not None:
        params["report_level"] = report_level
    params.update(extra)

    init_middle = gpridge.Observation()
    init_middle.R = atoms.get_positions().reshape(1, -1)
    init_middle.E = np.array([[atoms.get_potential_energy()]])
    init_middle.G = -atoms.get_forces().reshape(1, -1)
    init_obs = gpridge.Observation()
    init_obs.clear()
    orient = np.array([[-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    orient /= np.linalg.norm(orient)
    atoms_config = gpridge.make_atoms_configuration(atoms)
    dimer = gpridge.run_dimer(
        params, init_obs, init_middle, orient, atoms_config, pot_fn
    )
    return dimer


def _report_lines(err):
    """Stderr without the one-shot ``[hssvd]`` diagnostic (written with fprintf)."""
    return [line for line in err.splitlines() if not line.startswith("[hssvd]")]


def test_report_level_zero_writes_no_report_to_stderr(capfd):
    pytest.importorskip("ase")
    capfd.readouterr()
    dimer = _run_functional_dimer(report_level=0)
    assert dimer.get_converged()
    assert _report_lines(capfd.readouterr().err) == []


def test_report_level_one_still_reports(capfd):
    pytest.importorskip("ase")
    capfd.readouterr()
    _run_functional_dimer(report_level=1)
    assert _report_lines(capfd.readouterr().err) != []


def test_gp_dimer_verbose_false_is_silent(capfd):
    pytest.importorskip("ase")
    from gpridge import GaussianProcess
    from gpridge.dimer import GPDimer

    capfd.readouterr()
    dimer = GPDimer(
        _double_well_atoms(),
        oracle=_double_well_atoms().calc,
        gp=GaussianProcess(uncertainty="map"),
        verbose=False,
    )
    dimer.run(fmax=0.05, steps=20)
    assert _report_lines(capfd.readouterr().err) == []


# ---------------------------------------------------------------------------
# Item 5: PotentialWrapper.from_rgpot(None)
# ---------------------------------------------------------------------------


def test_from_rgpot_none_is_a_null_handle_error():
    with pytest.raises(NullHandleError, match="must not be None"):
        gpridge.PotentialWrapper.from_rgpot(None)


# ---------------------------------------------------------------------------
# Item 6: the module retains the GIL
# ---------------------------------------------------------------------------


def _header_sha256(include):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "resolve_nanobind", ROOT / "python" / "resolve_nanobind.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.header_sha256(include)


def _nanobind_linked_into_core():
    """The nanobind _core was compiled against. Fail if the import differs."""
    imported = pytest.importorskip("nanobind")
    linked_version = getattr(core, "_nanobind_version", None)
    linked_headers = getattr(core, "_nanobind_header_sha256", None)
    imported_headers = _header_sha256(imported.include_dir())
    if linked_version != imported.__version__ or linked_headers != imported_headers:
        pytest.fail(
            "probe nanobind "
            f"{imported.__version__} headers {imported_headers} differ from "
            f"_core nanobind {linked_version} headers {linked_headers}"
        )
    return imported


def test_the_probe_nanobind_matches_the_one_linked_into_core():
    _nanobind_linked_into_core()


# Slot ids and values from CPython's moduleobject.h; they are ABI-stable.
PY_MOD_EXEC = 2
PY_MOD_GIL = 4
PY_MOD_GIL_USED = 0
PY_MOD_GIL_NOT_USED = 1


def _module_def_slots(module):
    """Name and slots of the PyModuleDef the interpreter loaded ``module`` from."""

    class ModuleDefSlot(ctypes.Structure):
        _fields_ = (("slot", ctypes.c_int), ("value", ctypes.c_void_p))

    get_def = ctypes.pythonapi.PyModule_GetDef
    get_def.argtypes = [ctypes.py_object]
    get_def.restype = ctypes.c_void_p
    address = get_def(module)
    assert address, f"{module.__name__} has no PyModuleDef"
    pointer = ctypes.sizeof(ctypes.c_void_p)
    # PyModuleDef_Base is PyObject_HEAD (sizeof(PyObject), which differs on
    # free-threaded builds) plus m_init, m_index and m_copy. PyModuleDef then
    # holds m_name, m_doc, m_size, m_methods and m_slots.
    fields = address + object.__basicsize__ + 3 * pointer
    name = ctypes.c_char_p.from_address(fields).value.decode()
    slots_address = ctypes.c_void_p.from_address(fields + 4 * pointer).value
    slots = []
    if slots_address:
        entry = ModuleDefSlot.from_address(slots_address)
        while entry.slot != 0:
            slots.append((entry.slot, entry.value or 0))
            slots_address += ctypes.sizeof(ModuleDefSlot)
            entry = ModuleDefSlot.from_address(slots_address)
    return name, slots


def test_core_build_does_not_request_nanobind_free_threaded_mode():
    """_core was compiled without NB_FREE_THREADED."""
    assert core._nanobind_free_threaded is False


def test_the_module_def_reader_sees_a_known_gil_declaration():
    """Control: stdlib math declares Py_MOD_GIL_NOT_USED from CPython 3.13."""
    import math

    name, slots = _module_def_slots(math)
    assert name == "math"
    expected = PY_MOD_GIL_NOT_USED if sys.version_info >= (3, 13) else None
    assert dict(slots).get(PY_MOD_GIL) == expected


def test_core_module_def_does_not_declare_the_gil_unused():
    """The slots CPython reads at import must not opt _core out of the GIL."""
    name, slots = _module_def_slots(core)
    assert name == "_core"
    slot_ids = [slot for slot, _ in slots]
    assert slot_ids.count(PY_MOD_EXEC) == 1
    assert dict(slots).get(PY_MOD_GIL, PY_MOD_GIL_USED) == PY_MOD_GIL_USED


_GIL_PROBE = """
import json, re, sys, sysconfig, warnings
probe = getattr(sys, "_is_gil_enabled", None)
before = probe() if probe else None
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import gpridge._core
after = probe() if probe else None
enabled_for = []
for warning in caught:
    found = re.fullmatch(
        r"The global interpreter lock \\(GIL\\) has been enabled to load "
        r"module '([^']+)', .*",
        str(warning.message),
        flags=re.DOTALL,
    )
    if issubclass(warning.category, RuntimeWarning) and found:
        enabled_for.append(found.group(1))
print(json.dumps({
    "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    "has_probe": probe is not None,
    "gil_before": before,
    "gil_after": after,
    "enabled_for": enabled_for,
}))
"""


def _expected_gil_state(free_threaded, version_info):
    """GIL state around ``import gpridge._core`` for one kind of interpreter."""
    has_probe = version_info >= (3, 13)
    if free_threaded:
        # The interpreter starts without the GIL and must turn it on for the
        # first module that does not declare Py_MOD_GIL_NOT_USED.
        return {
            "free_threaded": True,
            "has_probe": True,
            "gil_before": False,
            "gil_after": True,
            "enabled_for": ["gpridge._core"],
        }
    return {
        "free_threaded": False,
        "has_probe": has_probe,
        "gil_before": True if has_probe else None,
        "gil_after": True if has_probe else None,
        "enabled_for": [],
    }


def test_importing_core_leaves_the_gil_enabled():
    """A fresh interpreter has the GIL after importing _core, on every build."""
    env = os.environ.copy()
    env.pop("PYTHON_GIL", None)
    done = subprocess.run(
        [sys.executable, "-c", _GIL_PROBE],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    observed = json.loads(done.stdout.splitlines()[-1])
    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    assert observed == _expected_gil_state(free_threaded, sys.version_info)


# ---------------------------------------------------------------------------
# Item 7: use_idpp
# ---------------------------------------------------------------------------


class _FakeGP:
    chain = type(
        "C", (), {"label": "test", "_apply_to_neb_config": lambda *a, **k: None}
    )()

    def add_evaluated_observation(self, *a, **k):
        pass

    def fit(self):
        pass

    @property
    def n_observations(self):
        return 0

    is_fit = False


def _crossing_endpoints():
    """Atom 2 swings past the line joining atoms 0 and 1."""
    from ase import Atoms

    reactant = Atoms(
        "Cu3", positions=[[0, 0, 0], [3.0, 0, 0], [1.5, 1.2, 0]], cell=[12.0] * 3
    )
    product = Atoms(
        "Cu3", positions=[[0, 0, 0], [3.0, 0, 0], [1.5, -1.2, 0]], cell=[12.0] * 3
    )
    return reactant, product


def _linear_midpoint():
    reactant, product = _crossing_endpoints()
    return 0.5 * (reactant.get_positions() + product.get_positions())


def test_use_idpp_false_seeds_a_linear_band():
    pytest.importorskip("ase")
    from gpridge.session import GPNEBSession

    reactant, product = _crossing_endpoints()
    session = GPNEBSession.from_endpoints(
        reactant,
        product,
        3,
        oracle=object(),
        gp=_FakeGP(),
        use_idpp=False,
        verbose=False,
    )
    np.testing.assert_allclose(
        session.images[2].get_positions(), _linear_midpoint(), atol=1e-12
    )


def test_use_idpp_true_seeds_an_idpp_band():
    pytest.importorskip("ase")
    from gpridge.session import GPNEBSession

    reactant, product = _crossing_endpoints()
    session = GPNEBSession.from_endpoints(
        reactant,
        product,
        3,
        oracle=object(),
        gp=_FakeGP(),
        use_idpp=True,
        verbose=False,
    )
    assert not np.allclose(
        session.images[2].get_positions(), _linear_midpoint(), atol=1e-3
    )


def test_use_idpp_false_with_an_idpp_method_is_a_contradiction():
    pytest.importorskip("ase")
    from gpridge.session import GPNEBSession

    reactant, product = _crossing_endpoints()
    with pytest.raises(ValueError, match="use_idpp=False"):
        GPNEBSession.from_endpoints(
            reactant,
            product,
            3,
            oracle=object(),
            gp=_FakeGP(),
            path_method="idpp",
            use_idpp=False,
        )


def test_path_method_idpp_seeds_an_idpp_band_without_use_idpp():
    pytest.importorskip("ase")
    from gpridge.neb import GPNEB
    from gpridge.session import GPNEBSession

    reactant, product = _crossing_endpoints()
    session = GPNEBSession.from_endpoints(
        reactant,
        product,
        3,
        oracle=object(),
        gp=_FakeGP(),
        path_method="idpp",
        verbose=False,
    )
    assert not np.allclose(
        session.images[2].get_positions(), _linear_midpoint(), atol=1e-3
    )
    neb = GPNEB.from_endpoints(
        reactant,
        product,
        3,
        oracle=object(),
        gp=_FakeGP(),
        path_method="idpp",
        verbose=False,
    )
    assert not np.allclose(neb.images[2].get_positions(), _linear_midpoint(), atol=1e-3)


def test_linear_path_with_use_idpp_true_is_a_contradiction():
    pytest.importorskip("ase")
    from gpridge.neb import GPNEB
    from gpridge.session import GPNEBSession

    reactant, product = _crossing_endpoints()
    with pytest.raises(ValueError, match="use_idpp=True"):
        GPNEBSession.from_endpoints(
            reactant,
            product,
            3,
            oracle=object(),
            gp=_FakeGP(),
            path_method="linear",
            use_idpp=True,
        )
    with pytest.raises(ValueError, match="use_idpp=True"):
        GPNEB.from_endpoints(
            reactant,
            product,
            3,
            oracle=object(),
            gp=_FakeGP(),
            path_method="linear",
            use_idpp=True,
            verbose=False,
        )


def test_omitted_path_method_follows_the_use_idpp_default():
    pytest.importorskip("ase")
    from gpridge.session import GPNEBSession

    reactant, product = _crossing_endpoints()
    session = GPNEBSession.from_endpoints(
        reactant,
        product,
        3,
        oracle=object(),
        gp=_FakeGP(),
        verbose=False,
    )
    np.testing.assert_allclose(
        session.images[2].get_positions(), _linear_midpoint(), atol=1e-12
    )


def test_gpneb_interpolate_follows_use_idpp():
    pytest.importorskip("ase")
    from gpridge.neb import GPNEB

    reactant, product = _crossing_endpoints()
    images = [reactant] + [reactant.copy() for _ in range(3)] + [product]
    neb = GPNEB(images, oracle=object(), gp=_FakeGP(), use_idpp=False, verbose=False)
    neb.interpolate()
    np.testing.assert_allclose(
        neb.images[2].get_positions(), _linear_midpoint(), atol=1e-12
    )
    # An explicit method wins over use_idpp. The crossing endpoints make
    # an IDPP midpoint different from the linear one.
    neb.interpolate("idpp")
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            neb.images[2].get_positions(), _linear_midpoint(), atol=1e-8
        )
    neb.use_idpp = True
    neb.interpolate("linear")
    np.testing.assert_allclose(
        neb.images[2].get_positions(), _linear_midpoint(), atol=1e-12
    )


# ---------------------------------------------------------------------------
# Item 8: gradient accessor and the deprecated force alias
# ---------------------------------------------------------------------------


def test_the_final_gradient_accessor_is_minus_the_force():
    pytest.importorskip("ase")
    dimer = _run_functional_dimer(report_level=0)
    midpoint = np.asarray(dimer.get_final_coord_of_mid_point()).reshape(2, 3)
    atoms = _double_well_atoms()
    atoms.set_positions(midpoint)
    gradient = np.asarray(dimer.get_final_gradient_at_mid_point()).reshape(2, 3)
    np.testing.assert_allclose(gradient, -atoms.get_forces(), atol=1e-6)


def test_the_force_named_accessor_is_a_deprecated_alias():
    pytest.importorskip("ase")
    dimer = _run_functional_dimer(report_level=0)
    gradient = np.asarray(dimer.get_final_gradient_at_mid_point())
    with pytest.warns(DeprecationWarning, match="get_final_gradient_at_mid_point"):
        legacy = np.asarray(dimer.get_final_force_at_mid_point())
    np.testing.assert_array_equal(legacy, gradient)


def test_the_gradient_accessor_does_not_warn():
    pytest.importorskip("ase")
    dimer = _run_functional_dimer(report_level=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dimer.get_final_gradient_at_mid_point()


# ---------------------------------------------------------------------------
# Item 9: index checks
# ---------------------------------------------------------------------------


def _path():
    return core.NEBPath(
        np.array([0.0, 0, 0, 1, 0, 0]), np.array([0.0, 0, 0, 2, 0, 0]), 3, 0.1
    )


@pytest.mark.parametrize("index", [-1, 5, 100])
def test_neb_path_image_out_of_range_raises_index_error(index):
    with pytest.raises(IndexError, match="out of range"):
        _path().image(index)


@pytest.mark.parametrize("index", [-1, 5])
def test_neb_path_force_and_tangent_out_of_range_raise_index_error(index):
    path = _path()
    path.compute_neb_forces()
    with pytest.raises(IndexError):
        path.neb_force(index)
    with pytest.raises(IndexError):
        path.tangent_at(index)


def test_neb_path_image_in_range_still_works():
    path = _path()
    for i in range(path.num_images()):
        assert path.image(i).positions.shape == (6,)


_BAND_SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
import gpridge._core as core
import test_runtime_bindings as t
result = core.gp_neb(t.muller_brown, t.REACTANT, t.PRODUCT, 7, t.standard_config())
n = len(result.image_energies())
assert result.image_positions(n - 1).shape == (2,)
for index in (-1, n, 1000):
    try:
        result.image_positions(index)
    except IndexError:
        continue
    raise SystemExit("no IndexError for %d" % index)
"""


def test_result_image_positions_out_of_range_raises_index_error():
    """Runs in a subprocess: the unchecked read used to crash the process."""
    script = _BAND_SCRIPT.format(tests=str(Path(__file__).parent))
    done = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-500:] or done.returncode


# ---------------------------------------------------------------------------
# Items 10 and 11: parameter dict errors name the key; actdist_fro is a float
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, value",
    [
        ("T_dimer", "tight"),
        ("i_dist", "two"),
        ("i_dist", 2.7),
        ("use_prune", "yes"),
        ("method_rot", 3),
        ("actdist_fro", "far"),
    ],
)
def test_a_wrongly_typed_parameter_names_its_key(key, value):
    with pytest.raises(InvalidArgumentError, match=f"parameter '{key}'"):
        _validate_parameters({key: value})


def test_a_wrongly_typed_array_parameter_names_its_key():
    with pytest.raises(InvalidArgumentError, match="parameter 'R_init'"):
        _validate_parameters({"R_init": "not an array"})
    with pytest.raises(InvalidArgumentError, match="parameter 'dist_sp'"):
        _validate_parameters({"dist_sp": np.zeros(3)})


def test_a_non_string_parameter_key_is_refused():
    with pytest.raises(InvalidArgumentError, match="keys must be str"):
        _validate_parameters({1: 2})


def test_a_type_error_is_not_an_internal_error():
    with pytest.raises(ValueError):
        _validate_parameters({"T_dimer": "tight"})


def test_actdist_fro_takes_a_fractional_distance():
    _validate_parameters({"actdist_fro": 2.5})
    _validate_parameters({"actdist_fro": 5})


def test_the_canonical_dimer_actdist_fro_is_not_truncated():
    value = core.canonical_dimer_parameters(1)["actdist_fro"]
    assert isinstance(value, float)
    assert value == pytest.approx(30.3)


# ---------------------------------------------------------------------------
# Item 12: convergence_force_norm
# ---------------------------------------------------------------------------


def test_default_parameters_accept_convergence_force_norm():
    params = gpridge.default_parameters()
    params["convergence_force_norm"] = 1
    _validate_parameters(params)


@pytest.mark.parametrize("norm", [-1, 3, 7])
def test_an_unknown_convergence_force_norm_is_refused(norm):
    with pytest.raises(InvalidArgumentError, match=r"expected 0 \(L2\)"):
        _validate_parameters({"convergence_force_norm": norm})


def test_the_functional_dimer_honours_convergence_force_norm():
    pytest.importorskip("ase")
    dimer = _run_functional_dimer(report_level=0, convergence_force_norm=1)
    assert dimer.get_converged()
    gradient = np.asarray(dimer.get_final_gradient_at_mid_point())
    assert np.max(np.abs(gradient)) < 0.05


@pytest.mark.parametrize(
    "norm, expected",
    [(None, None), ("l2", 0), ("LINF", 1), ("max_force_on_atom", 2), (1, 1)],
)
def test_gp_dimer_resolves_the_force_norm(norm, expected):
    pytest.importorskip("ase")
    from gpridge import GaussianProcess
    from gpridge.dimer import GPDimer

    dimer = GPDimer(
        _double_well_atoms(),
        oracle=_double_well_atoms().calc,
        gp=GaussianProcess(uncertainty="map"),
        convergence_force_norm=norm,
        verbose=False,
    )
    assert dimer.convergence_force_norm == expected


def test_gp_dimer_refuses_an_unknown_force_norm():
    pytest.importorskip("ase")
    from gpridge import GaussianProcess
    from gpridge.dimer import GPDimer

    with pytest.raises(ValueError, match="convergence_force_norm"):
        GPDimer(
            _double_well_atoms(),
            oracle=_double_well_atoms().calc,
            gp=GaussianProcess(uncertainty="map"),
            convergence_force_norm="l3",
        )


# ---------------------------------------------------------------------------
# Item 14: PotentialWrapper::from_rpc_client is gone
# ---------------------------------------------------------------------------


def test_the_undefined_rpc_client_factory_is_not_declared():
    header = (ROOT / "gpr/potentials/PotentialWrapper.h").read_text()
    assert "from_rpc_client" not in header
    assert "PotClient" not in header


# ---------------------------------------------------------------------------
# Item 15: the ForceFn third slot is a noise RMS, not a variance
# ---------------------------------------------------------------------------


def test_the_force_fn_slot_is_named_for_what_it_holds():
    header = (ROOT / "gpr/potentials/PotentialWrapper.h").read_text()
    assert "energy_noise_rms" in header
    assert "variance" not in header.split("ForceFn", 1)[1][:600]
    c_header = (ROOT / "gpr/capi/gpridge_c.h").read_text()
    fn_typedef = c_header.split("gpr_force_fn", 1)[1][:700]
    assert "energy_noise_rms" in fn_typedef
    assert "variance" not in fn_typedef


# ---------------------------------------------------------------------------
# Item 16: GP modes without gp_setup fail loudly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["GP_OIE", "GP_AIE"])
def test_gp_neb_modes_without_gp_setup_raise(mode):
    sys.path.insert(0, str(Path(__file__).parent))
    import test_runtime_bindings as t

    config = core.GPNEBConfig()
    config.mode = getattr(core.NEBMode, mode)
    config.verbose = False
    assert config.gp_setup is None
    with pytest.raises(ValueError, match="gp_setup"):
        core.gp_neb(t.muller_brown, t.REACTANT, t.PRODUCT, 7, config)


def test_the_default_config_without_gp_setup_raises():
    sys.path.insert(0, str(Path(__file__).parent))
    import test_runtime_bindings as t

    config = core.GPNEBConfig()
    config.verbose = False
    with pytest.raises(ValueError, match="gp_setup"):
        core.gp_neb(t.muller_brown, t.REACTANT, t.PRODUCT, 7, config)


def test_a_mode_that_needs_no_gp_still_runs_without_gp_setup():
    sys.path.insert(0, str(Path(__file__).parent))
    import test_runtime_bindings as t

    result = core.gp_neb(t.muller_brown, t.REACTANT, t.PRODUCT, 7, t.standard_config())
    assert result.converged


# ---------------------------------------------------------------------------
# Item 17: atom types beyond the declared count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("types", [[0, 1], [7, 0]])
def test_an_atom_type_beyond_the_declared_count_is_refused(types):
    config = core.AtomsConfiguration()
    config.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    config.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    config.id = np.array([[0, 1]], dtype=np.uint32)
    config.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    with pytest.raises(InvalidArgumentError, match="n_atom_types is 1"):
        core.initialize_atoms_config(
            config, np.array(types, dtype=np.uint32), config.positions.copy(), -1.0, 1
        )
