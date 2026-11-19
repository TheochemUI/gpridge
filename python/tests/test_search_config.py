# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The ``config=`` argument of the one-call searches.

Reading a file or a mapping needs the loader of gprn and gprd, which only a
build with Cap'n Proto support has (``gpr_optim._core.HAS_CONFIG_LOADER``).
Those tests skip in a build without it. The tests of native configuration
objects, of the record and of the error for a missing loader run in every
build.
"""

from __future__ import annotations

import inspect
import json
import re
import tomllib
from pathlib import Path
from typing import ClassVar

import pytest

ase = pytest.importorskip("ase")
readcon = pytest.importorskip("readcon")

import gpr_optim  # noqa: E402
from ase.calculators.lj import LennardJones  # noqa: E402
from gpr_optim import _config, _core, search  # noqa: E402
from gpr_optim.errors import InvalidArgumentError, UnsupportedError  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "lj-pentamer"

needs_loader = pytest.mark.skipif(
    not _core.HAS_CONFIG_LOADER,
    reason="this build has no Cap'n Proto configuration loader",
)

NO_LOADER = (
    "config= with a file or a mapping reads the configuration with the loader "
    "of gprn and gprd, which this build of gpr_optim does not have. Build it "
    "with -Duse_capnp=true."
)


def _engine_json(result):
    return json.dumps(result.config.engine, sort_keys=True)


def lj():
    return LennardJones(epsilon=1.0, sigma=1.0, rc=30.0, smooth=False)


def read_con(name):
    return readcon.read_first_frame(str(EXAMPLES / name)).to_ase()


@pytest.fixture(scope="module")
def reactant():
    return read_con("reactant.con")


@pytest.fixture(scope="module")
def product():
    return read_con("product.con")


@pytest.fixture(scope="module")
def near_saddle(reactant, product):
    start = reactant.copy()
    start.positions = 0.6 * reactant.positions + 0.4 * product.positions
    return start


@pytest.fixture(scope="module")
def plain_band(reactant, product):
    return gpr_optim.neb(reactant, product, lj())


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def test_loader_flag_is_a_bool():
    assert isinstance(_core.HAS_CONFIG_LOADER, bool)
    assert callable(_core.load_config)
    if not _core.HAS_CONFIG_LOADER:
        with pytest.raises(
            UnsupportedError,
            match=re.escape(
                "load_config needs Cap'n Proto support; rebuild gpr_optim with "
                "-Duse_capnp=true"
            ),
        ):
            _core.load_config("run.toml")


def test_config_is_a_keyword_only_argument_with_a_none_default():
    for func in (search.neb, search.dimer, search.minimize):
        parameter = inspect.signature(func).parameters["config"]
        assert parameter.kind is parameter.KEYWORD_ONLY
        assert parameter.default is None


def test_the_wrapper_keeps_the_signature_defaults():
    parameters = inspect.signature(search.neb).parameters
    assert parameters["fmax"].default is None
    assert parameters["preset"].default is None
    assert parameters["seed"].default == search.DEFAULT_SEED


def test_the_package_exports_the_record():
    assert gpr_optim.ResolvedConfig is _config.ResolvedConfig


def test_tracks_given_sees_positional_keyword_and_option_names():
    seen = {}

    @_config.tracks_given
    def probe(a, b=1, *, c=2, **options):
        seen["names"] = _config.given()

    probe(0, c=3, extra=4)
    assert seen["names"] == {"a", "c", "extra"}
    probe(0, 5)
    assert seen["names"] == {"a", "b"}
    assert _config.given() == frozenset()


def test_a_value_equal_to_the_default_still_counts_as_given():
    seen = {}

    @_config.tracks_given
    def probe(seed=search.DEFAULT_SEED):
        seen["given"] = "seed" in _config.given()

    probe()
    assert seen["given"] is False
    probe(seed=search.DEFAULT_SEED)
    assert seen["given"] is True


# ---------------------------------------------------------------------------
# the TOML writer
# ---------------------------------------------------------------------------


def test_toml_text_round_trips_nested_mappings():
    data = {
        "top": 1,
        "band": {"nimages": 8, "converged_force": 0.0514221, "flag": True},
        "oracle": {"potential": 'l"j', "values": [1, 2.5]},
        "a-b": {"c d": "x"},
    }
    assert tomllib.loads(_config.toml_text(data)) == data


def test_toml_text_refuses_a_value_that_toml_cannot_hold():
    with pytest.raises(InvalidArgumentError, match="band.*object|'x'.*type"):
        _config.toml_text({"band": {"x": object()}})


# ---------------------------------------------------------------------------
# kwargs only, a configuration and a preset
# ---------------------------------------------------------------------------


def _band_summary(result):
    arguments = result.config.arguments
    gpneb = result.config.engine["gpneb"]
    return {
        "fmax": arguments["fmax"],
        "steps": arguments["steps"],
        "seed": arguments["seed"],
        "n_images": arguments["n_images"],
        "path_method": arguments["path_method"],
        "conv_tol": gpneb["conv_tol"],
        "force_tolerance": result.config.engine["ocineb"]["force_tolerance"],
        "model_profile": gpneb["model_profile"],
        "acquisition": gpneb["acquisition"],
    }


LIBRARY_BAND = {
    "fmax": 0.05,
    "steps": 1,
    "seed": 42,
    "n_images": 8,
    "path_method": "linear",
    "conv_tol": 0.05,
    "force_tolerance": 0.05,
    "model_profile": "EXTENDED",
    "acquisition": "TPE",
}

PAPER_BAND = {
    **LIBRARY_BAND,
    "fmax": 0.0514221,
    "conv_tol": 0.0514221,
    "force_tolerance": 0.0514221,
    "model_profile": "GPRD_ZBL",
}


class TestResolution:
    """Keyword arguments, ``config=`` and ``preset=`` resolve to one set of
    settings: the argument, else the preset, else the configuration, else
    the library default."""

    def test_keyword_arguments_alone_take_the_library_defaults(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), steps=1)
        assert _band_summary(result) == LIBRARY_BAND

    def test_a_default_gpneb_config_runs_as_no_configuration(self, reactant, product):
        plain = gpr_optim.neb(reactant, product, lj(), steps=1)
        native = gpr_optim.neb(
            reactant, product, lj(), config=_core.GPNEBConfig(), steps=1
        )
        assert _band_summary(native) == LIBRARY_BAND
        assert _engine_json(native) == _engine_json(plain)
        assert native.oracle_calls == plain.oracle_calls

    @needs_loader
    def test_an_empty_mapping_runs_as_no_configuration(self, reactant, product):
        plain = gpr_optim.neb(reactant, product, lj(), steps=1)
        empty = gpr_optim.neb(reactant, product, lj(), config={}, steps=1)
        assert _band_summary(empty) == LIBRARY_BAND
        assert _engine_json(empty) == _engine_json(plain)
        assert empty.config.arguments == plain.config.arguments
        assert empty.oracle_calls == plain.oracle_calls

    def test_the_preset_takes_the_paper_values(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), steps=1, preset="paper")
        assert _band_summary(result) == PAPER_BAND

    @needs_loader
    def test_the_preset_replaces_the_values_of_the_configuration(
        self, reactant, product
    ):
        tables = {"band": {"converged_force": 0.03}, "gp": {"model_profile": "chemgp"}}
        configured = gpr_optim.neb(reactant, product, lj(), config=tables, steps=1)
        assert _band_summary(configured) == {
            **LIBRARY_BAND,
            "fmax": 0.03,
            "conv_tol": 0.03,
            "force_tolerance": 0.03,
            "model_profile": "CHEMGP",
        }
        both = gpr_optim.neb(
            reactant, product, lj(), config=tables, steps=1, preset="paper"
        )
        assert _band_summary(both) == PAPER_BAND

    @needs_loader
    def test_an_argument_replaces_the_preset_and_the_configuration(
        self, reactant, product
    ):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config={"band": {"converged_force": 0.03}},
            preset="paper",
            fmax=0.2,
            model_profile="chemgp",
            steps=1,
        )
        assert _band_summary(result) == {
            **LIBRARY_BAND,
            "fmax": 0.2,
            "conv_tol": 0.2,
            "force_tolerance": 0.2,
            "model_profile": "CHEMGP",
        }

    def test_a_dimer_takes_the_library_values_without_a_configuration(
        self, near_saddle
    ):
        result = gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=3)
        assert result.config.arguments["fmax"] == 0.1
        assert result.config.arguments["steps"] == 300
        assert result.config.arguments["model_profile"] is None
        assert result.config.engine["parameters"]["T_dimer"] == 0.1
        assert result.config.engine["parameters"]["islarge_num_iter"] == 2

    @needs_loader
    def test_an_empty_mapping_runs_the_dimer_as_no_configuration(self, near_saddle):
        plain = gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=3)
        empty = gpr_optim.dimer(near_saddle, lj(), config={}, max_oracle_calls=3)
        assert _engine_json(empty) == _engine_json(plain)
        assert empty.config.arguments == plain.config.arguments
        assert empty.energy == plain.energy

    def test_the_preset_sets_the_tolerance_of_the_dimer(self, near_saddle):
        result = gpr_optim.dimer(near_saddle, lj(), preset="paper", max_oracle_calls=3)
        assert result.config.arguments["fmax"] == 0.0514221
        assert result.config.arguments["model_profile"] is None
        assert result.config.engine["parameters"]["T_dimer"] == 0.0514221

    def test_an_empty_mapping_runs_minimize_as_no_configuration(self, near_saddle):
        plain = gpr_optim.minimize(near_saddle, lj(), steps=3)
        empty = gpr_optim.minimize(near_saddle, lj(), config={}, steps=3)
        default = gpr_optim.minimize(
            near_saddle, lj(), config=_core.MinimizationConfig(), steps=3
        )
        assert plain.config.arguments == {
            "fmax": 0.005,
            "steps": 3,
            "seed": 42,
            "max_oracle_calls": None,
        }
        assert empty.config.arguments == plain.config.arguments
        assert default.config.arguments == plain.config.arguments
        assert _engine_json(empty) == _engine_json(plain)
        assert _engine_json(default) == _engine_json(plain)


# ---------------------------------------------------------------------------
# reading a file or a mapping
# ---------------------------------------------------------------------------


@needs_loader
class TestNebFromTheLoader:
    TABLES: ClassVar[dict] = {"band": {"nimages": 5, "converged_force": 0.03}}

    def test_the_configuration_replaces_the_library_defaults(self, reactant, product):
        result = gpr_optim.neb(reactant, product, lj(), config=self.TABLES)
        assert len(result.images) == 5 + 2
        assert result.fmax == 0.03
        assert result.config.arguments["fmax"] == 0.03
        assert result.config.engine["gpneb"]["conv_tol"] == 0.03
        assert result.config.engine["ocineb"]["force_tolerance"] == 0.03

    def test_a_keyword_argument_beats_the_configuration(self, reactant, product):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config=self.TABLES,
            n_images=6,
            fmax=0.04,
            seed=7,
        )
        assert len(result.images) == 6 + 2
        assert result.fmax == 0.04
        assert result.config.engine["gpneb"]["conv_tol"] == 0.04
        assert result.config.arguments["seed"] == 7

    def test_a_keyword_equal_to_the_default_still_beats_the_configuration(
        self, reactant, product
    ):
        library = _core.GPNEBConfig().conv_tol
        assert library == 0.05
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config=self.TABLES,
            fmax=library,
            steps=3,
        )
        assert result.fmax == library
        assert result.config.engine["gpneb"]["max_outer_iter"] == 3

    def test_an_option_keyword_beats_the_configuration(self, reactant, product):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config={"band": {"nimages": 5}, "uncertainty": {}},
            lbfgs_max_move=0.2,
            steps=2,
        )
        assert result.config.engine["gpneb"]["lbfgs_max_move"] == 0.2

    def test_a_key_the_file_leaves_out_takes_the_library_default(
        self, reactant, product
    ):
        plain = gpr_optim.neb(reactant, product, lj(), steps=2)
        result = gpr_optim.neb(
            reactant, product, lj(), config={"band": {"nimages": 8}}, steps=2
        )
        assert result.config.engine["gpneb"]["acquisition"] == "TPE"
        assert _engine_json(result) == _engine_json(plain)

    @pytest.mark.parametrize(
        ("band", "path_method"),
        [({"idpp": True}, "sidpp"), ({"idpp": True, "sidpp": False}, "idpp")],
    )
    def test_the_band_flags_of_the_file_select_the_seed_path(
        self, reactant, product, band, path_method
    ):
        # As in gprn, sidpp is on by default, so idpp alone selects the
        # sequential IDPP band.
        result = gpr_optim.neb(reactant, product, lj(), config={"band": band}, steps=1)
        assert result.config.arguments["path_method"] == path_method
        assert result.config.engine["gpneb"]["use_sidpp"] is band.get("sidpp", True)

    def test_the_gp_table_reaches_the_engine(self, reactant, product):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config={"band": {"nimages": 5}, "gp": {"gp_sigma2": 3e-4}},
            steps=2,
        )
        assert result.config.engine["gp_init"]["gp_sigma2"] == 3e-4

    def test_the_model_profile_key_is_read(self, reactant, product):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config={"band": {"nimages": 5}, "gp": {"model_profile": "chemgp"}},
            steps=2,
        )
        assert result.config.engine["gpneb"]["model_profile"] == "CHEMGP"
        override = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config={"gp": {"model_profile": "chemgp"}},
            model_profile="gprd_zbl",
            n_images=5,
            steps=2,
        )
        assert override.config.engine["gpneb"]["model_profile"] == "GPRD_ZBL"

    def test_an_unknown_profile_name_raises(self, reactant, product):
        with pytest.raises(
            InvalidArgumentError,
            match=re.escape(
                "configuration '<mapping>': Unknown gp.model_profile: typo "
                "(expected chemgp, gprd_zbl or extended)"
            ),
        ):
            gpr_optim.neb(
                reactant, product, lj(), config={"gp": {"model_profile": "typo"}}
            )

    def test_a_toml_file_and_the_same_mapping_give_the_same_record(
        self, tmp_path, reactant, product
    ):
        path = tmp_path / "run.toml"
        path.write_text(_config.toml_text(self.TABLES))
        from_file = gpr_optim.neb(reactant, product, lj(), config=path, steps=2)
        from_text = gpr_optim.neb(reactant, product, lj(), config=str(path), steps=2)
        from_map = gpr_optim.neb(reactant, product, lj(), config=self.TABLES, steps=2)
        assert _engine_json(from_file) == _engine_json(from_map)
        assert _engine_json(from_text) == _engine_json(from_map)
        assert from_file.config.base["source"] == str(path)
        assert tomllib.loads(from_file.config.base["toml"]) == self.TABLES

    def test_the_files_named_in_the_run_table_are_not_read(self, reactant, product):
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config={"run": {"reactant": "missing.con", "product": "missing.con"}},
            n_images=4,
            steps=2,
        )
        assert len(result.images) == 4 + 2

    def test_a_band_passed_whole_ignores_the_image_count_of_the_file(self, plain_band):
        result = gpr_optim.neb(
            plain_band.images,
            lj(),
            config={"band": {"nimages": 3}},
            steps=2,
        )
        assert len(result.images) == len(plain_band.images)

    def test_unknown_keys_raise_with_a_suggestion(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="nimages"):
            gpr_optim.neb(reactant, product, lj(), config={"band": {"nimagez": 8}})

    def test_the_error_names_the_mapping_not_a_temporary_file(self, reactant, product):
        with pytest.raises(InvalidArgumentError) as info:
            gpr_optim.neb(reactant, product, lj(), config={"band": {"nimagez": 8}})
        assert "<mapping>" in str(info.value)
        assert "gpr_optim_config" not in str(info.value)

    def test_a_missing_file_raises(self, reactant, product, tmp_path):
        with pytest.raises(InvalidArgumentError, match="not found"):
            gpr_optim.neb(reactant, product, lj(), config=tmp_path / "missing.toml")

    def test_another_band_mode_conflicts_with_the_search(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="Standard.*GP-OIE"):
            gpr_optim.neb(
                reactant, product, lj(), config={"band": {"mode": "standard"}}
            )

    def test_a_wrong_type_is_the_loader_error(self, reactant, product):
        with pytest.raises(InvalidArgumentError, match="nimages"):
            gpr_optim.neb(reactant, product, lj(), config={"band": {"nimages": "many"}})


@needs_loader
class TestDimerFromTheLoader:
    def test_the_gp_table_reaches_the_dimer(self, near_saddle):
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            config={"gp": {"gp_sigma2": 3e-4}},
            max_oracle_calls=6,
        )
        used = result.config.engine["parameters"]
        assert used["gp_sigma2"] == 3e-4
        assert result.raw.parameters["gp_sigma2"] == 3e-4

    def test_every_gp_key_that_gprd_applies_reaches_the_dimer(self, near_saddle):
        tables = {
            "gp": {
                "gp_sigma2": 3e-4,
                "jitter_sigma2": 2e-8,
                "noise_sigma2": 1e-7,
                "profile_predict_mean": True,
                "profile_energy_split": True,
                "profile_gradient_split": True,
                "max_iter": 40,
                "tol_func": 1e-5,
                "tol_sol": 2e-5,
                "scalapack_block_size": 32,
                "scalapack_nprow": 1,
            }
        }
        result = gpr_optim.dimer(near_saddle, lj(), config=tables, max_oracle_calls=3)
        used = result.config.engine["parameters"]
        assert {
            name: used[name] for name in _config.DIMER_KEYS.values() if name is not None
        } == {
            "gp_sigma2": 3e-4,
            "jitter_sigma2": 2e-8,
            "sigma2": 1e-7,
            "profile_predict_mean": True,
            "profile_energy_split": True,
            "profile_gradient_split": True,
            "max_iter": 40,
            "tolerance_func": 1e-5,
            "tolerance_sol": 2e-5,
            "scalapack_block_size": 32,
            "scalapack_nprow": 1,
        }

    @pytest.mark.parametrize(
        ("tables", "keys"),
        [
            ({"band": {"converged_force": 0.03}}, "band.converged_force"),
            ({"gp": {"zbl_prior_mean": True}}, "gp.zbl_prior_mean"),
            (
                {
                    "gp": {"gp_sigma2": 3e-4},
                    "linalg": {"threads": 1},
                    "run": {"seed": 3},
                },
                "linalg.threads, run.seed",
            ),
        ],
    )
    def test_a_key_that_the_dimer_does_not_apply_raises(
        self, near_saddle, tables, keys
    ):
        with pytest.raises(
            InvalidArgumentError,
            match=re.escape(
                f"dimer() does not apply the configuration keys {keys}. It "
                f"applies {', '.join(_config.DIMER_KEYS)}; set the other "
                "settings of the dimer with its arguments"
            ),
        ):
            gpr_optim.dimer(near_saddle, lj(), config=tables, max_oracle_calls=3)

    def test_a_capnp_file_raises(self, near_saddle, tmp_path):
        path = tmp_path / "params.bin"
        with pytest.raises(
            InvalidArgumentError,
            match=re.escape(f"dimer() reads no Cap'n Proto file ({path})"),
        ):
            gpr_optim.dimer(near_saddle, lj(), config=path)

    def test_a_key_left_out_keeps_the_library_value(self, near_saddle):
        plain = gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=6)
        result = gpr_optim.dimer(
            near_saddle, lj(), config={"band": {}}, max_oracle_calls=6
        )
        default = _core.canonical_dimer_parameters(0)["T_dimer"]
        assert default == 0.1
        assert result.config.engine["parameters"]["T_dimer"] == default
        assert result.fmax == default
        assert result.config.arguments["steps"] == 300
        assert _engine_json(result) == _engine_json(plain)

    def test_keyword_arguments_beat_the_configuration(self, near_saddle):
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            config={"gp": {"gp_sigma2": 3e-4}},
            fmax=0.07,
            steps=11,
            convergence_force_norm="linf",
            max_oracle_calls=6,
        )
        assert result.fmax == 0.07
        assert result.config.engine["parameters"]["T_dimer"] == 0.07
        assert result.config.engine["parameters"]["num_bigiter"] == 11
        assert result.config.engine["parameters"]["convergence_force_norm"] == 1

    def test_a_parameters_option_replaces_single_values_of_the_configuration(
        self, near_saddle
    ):
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            config={"gp": {"gp_sigma2": 3e-4, "jitter_sigma2": 2e-8}},
            parameters={"gp_sigma2": 5e-4, "T_anglerot_gp": 0.02},
            max_oracle_calls=3,
        )
        used = result.config.engine["parameters"]
        assert used["gp_sigma2"] == 5e-4
        assert used["jitter_sigma2"] == 2e-8
        assert used["T_anglerot_gp"] == 0.02

    def test_the_model_profile_of_a_mapping_reaches_the_dimer(self, near_saddle):
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            config={"gp": {"model_profile": "chemgp"}},
            max_oracle_calls=6,
        )
        assert result.config.arguments["model_profile"] == "chemgp"
        assert result.raw.model_profile == "chemgp"

    def test_the_model_profile_of_a_file_reaches_the_dimer(self, tmp_path, near_saddle):
        path = tmp_path / "dimer.toml"
        path.write_text('[gp]\nmodel_profile = "gprd_zbl"\n')
        result = gpr_optim.dimer(near_saddle, lj(), config=path, max_oracle_calls=6)
        assert result.config.arguments["model_profile"] == "gprd_zbl"
        assert result.raw.model_profile == "gprd_zbl"

    def test_a_key_left_out_keeps_the_library_profile(self, near_saddle):
        result = gpr_optim.dimer(
            near_saddle, lj(), config={"gp": {"gp_sigma2": 3e-4}}, max_oracle_calls=6
        )
        assert result.config.arguments["model_profile"] is None
        assert result.raw.model_profile is None

    def test_the_profile_argument_beats_the_configuration(self, near_saddle):
        result = gpr_optim.dimer(
            near_saddle,
            lj(),
            config={"gp": {"model_profile": "chemgp"}},
            model_profile="gprd_zbl",
            max_oracle_calls=6,
        )
        assert result.config.arguments["model_profile"] == "gprd_zbl"
        assert result.raw.model_profile == "gprd_zbl"

    def test_a_mapping_profile_runs_as_the_profile_argument_does(self, near_saddle):
        by_config = gpr_optim.dimer(
            near_saddle,
            lj(),
            config={"gp": {"model_profile": "gprd_zbl"}},
            max_oracle_calls=8,
        )
        by_argument = gpr_optim.dimer(
            near_saddle, lj(), model_profile="gprd_zbl", max_oracle_calls=8
        )
        by_default = gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=8)
        # Eight is the budget, which the search spends and never exceeds. The
        # two profiles end on different midpoints, so a profile that the
        # configuration dropped would give the energy of the default run.
        assert by_config.oracle_calls == by_argument.oracle_calls == 8
        assert by_default.oracle_calls == 8
        assert by_config.energy == pytest.approx(by_argument.energy, abs=1e-9)
        assert by_config.energy == pytest.approx(-7.5361, abs=1e-3)
        assert by_default.energy == pytest.approx(-8.4963, abs=1e-3)

    def test_an_unknown_profile_name_raises(self, near_saddle):
        with pytest.raises(
            InvalidArgumentError,
            match=re.escape(
                "Unknown gp.model_profile: typo (expected chemgp, gprd_zbl or extended)"
            ),
        ):
            gpr_optim.dimer(
                near_saddle,
                lj(),
                config={"gp": {"model_profile": "typo"}},
                max_oracle_calls=6,
            )

    def test_a_misspelled_profile_key_raises(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="model_profile"):
            gpr_optim.dimer(
                near_saddle,
                lj(),
                config={"gp": {"model_profil": "gprd_zbl"}},
                max_oracle_calls=6,
            )

    def test_a_file_with_unknown_keys_raises(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="gp_sigma2"):
            gpr_optim.dimer(near_saddle, lj(), config={"gp": {"gp_sigmaa": 1.0}})


# ---------------------------------------------------------------------------
# native objects
# ---------------------------------------------------------------------------


class TestNativeObjects:
    def test_a_gpneb_config_sets_the_band(self, reactant, product):
        cfg = _core.GPNEBConfig()
        cfg.max_outer_iter = 4
        cfg.conv_tol = 0.06
        cfg.lbfgs_memory = 7
        cfg.spring_constant = 3.0
        result = gpr_optim.neb(reactant, product, lj(), config=cfg, n_images=4)
        engine = result.config.engine["gpneb"]
        assert engine["max_outer_iter"] == 4
        assert engine["conv_tol"] == 0.06
        assert engine["lbfgs_memory"] == 7
        assert result.fmax == 0.06
        assert result.config.arguments["spring_constant"] == 3.0
        assert result.config.base == {"engine": "GPNEBConfig"}

    def test_a_keyword_argument_beats_the_gpneb_config(self, reactant, product):
        cfg = _core.GPNEBConfig()
        cfg.conv_tol = 0.06
        cfg.lbfgs_memory = 7
        result = gpr_optim.neb(
            reactant,
            product,
            lj(),
            config=cfg,
            n_images=4,
            steps=2,
            fmax=0.07,
            lbfgs_memory=9,
        )
        engine = result.config.engine["gpneb"]
        assert engine["conv_tol"] == 0.07
        assert engine["lbfgs_memory"] == 9

    def test_a_gpneb_config_for_another_mode_conflicts(self, reactant, product):
        cfg = _core.GPNEBConfig()
        cfg.mode = _core.NEBMode.Standard
        with pytest.raises(InvalidArgumentError, match="Standard.*GP-OIE"):
            gpr_optim.neb(reactant, product, lj(), config=cfg)

    def test_a_minimization_config_is_the_whole_configuration(self, near_saddle):
        cfg = _core.MinimizationConfig()
        cfg.max_iter = 6
        cfg.conv_tol = 0.2
        result = gpr_optim.minimize(near_saddle, lj(), config=cfg)
        assert result.fmax == 0.2
        assert result.config.engine["minimization"]["max_iter"] == 6
        assert result.config.arguments["steps"] == 6

    def test_a_flat_mapping_sets_minimization_settings(self, near_saddle):
        result = gpr_optim.minimize(near_saddle, lj(), config={"max_iter": 5})
        assert result.config.engine["minimization"]["max_iter"] == 5
        assert result.fmax == _core.MinimizationConfig().conv_tol
        assert result.config.base == {"mapping": {"max_iter": 5}}

    def test_a_keyword_argument_beats_the_minimization_config(self, near_saddle):
        result = gpr_optim.minimize(
            near_saddle, lj(), config={"max_iter": 5}, steps=3, fmax=0.3
        )
        assert result.config.engine["minimization"]["max_iter"] == 3
        assert result.fmax == 0.3

    def test_an_unknown_minimization_setting_raises_with_a_suggestion(
        self, near_saddle
    ):
        with pytest.raises(InvalidArgumentError, match="max_iter"):
            gpr_optim.minimize(near_saddle, lj(), config={"max_itr": 5})

    def test_a_table_in_a_minimization_mapping_raises(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="flat mapping"):
            gpr_optim.minimize(near_saddle, lj(), config={"max_iter": {"a": 1}})

    def test_a_file_for_minimize_raises(self, near_saddle, tmp_path):
        path = tmp_path / "run.toml"
        path.write_text("[band]\nnimages = 8\n")
        with pytest.raises(InvalidArgumentError, match="no minimisation"):
            gpr_optim.minimize(near_saddle, lj(), config=path)

    def test_an_object_for_another_search_raises(self, reactant, product, near_saddle):
        with pytest.raises(InvalidArgumentError, match="configures minimize"):
            gpr_optim.neb(reactant, product, lj(), config=_core.MinimizationConfig())
        with pytest.raises(InvalidArgumentError, match="configures neb"):
            gpr_optim.minimize(near_saddle, lj(), config=_core.GPNEBConfig())

    def test_an_unsupported_type_names_the_accepted_forms(self, near_saddle):
        with pytest.raises(InvalidArgumentError, match="MinimizationConfig.*int"):
            gpr_optim.minimize(near_saddle, lj(), config=3)


# ---------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------


class TestResolvedConfig:
    def test_every_result_carries_a_record(self, plain_band, near_saddle):
        assert plain_band.config.kind == "neb"
        assert plain_band.config.base is None
        assert plain_band.config.arguments["n_images"] == 8
        assert plain_band.config.engine["gpneb"]["model_profile"] == "EXTENDED"
        dimer = gpr_optim.dimer(near_saddle, lj(), max_oracle_calls=6)
        assert dimer.config.kind == "dimer"
        assert dimer.config.arguments["fmax"] == 0.1
        assert dimer.config.engine["parameters"]["T_dimer"] == 0.1
        assert "report_level" not in dimer.config.engine["parameters"]
        minimum = gpr_optim.minimize(near_saddle, lj(), steps=3)
        assert minimum.config.kind == "minimize"
        assert minimum.config.engine["minimization"]["max_iter"] == 3

    def test_the_record_is_json_ready(self, plain_band):
        text = plain_band.config.to_json()
        data = json.loads(text)
        assert data["format"] == _config.RECORD_FORMAT
        assert data["version"]
        again = gpr_optim.ResolvedConfig.from_json(text)
        assert json.dumps(again.engine, sort_keys=True) == _engine_json(plain_band)
        assert again.arguments == plain_band.config.arguments

    def test_a_neb_run_repeats_from_its_record(self, reactant, product, plain_band):
        again = gpr_optim.neb(reactant, product, lj(), config=plain_band.config)
        assert again.oracle_calls == plain_band.oracle_calls
        assert again.barrier == pytest.approx(plain_band.barrier, abs=1e-9)
        assert _engine_json(again) == _engine_json(plain_band)
        assert again.config.arguments == plain_band.config.arguments

    def test_a_neb_run_repeats_from_the_record_in_a_file(
        self, reactant, product, plain_band, tmp_path
    ):
        path = tmp_path / "resolved.json"
        path.write_text(plain_band.config.to_json())
        record = gpr_optim.ResolvedConfig.from_json(path.read_text())
        again = gpr_optim.neb(reactant, product, lj(), config=record)
        assert again.oracle_calls == plain_band.oracle_calls

    def test_an_edited_record_changes_the_engine(self, reactant, product, plain_band):
        data = plain_band.config.to_dict()
        data["engine"]["gpneb"]["lbfgs_memory"] = 11
        edited = gpr_optim.ResolvedConfig.from_dict(data)
        result = gpr_optim.neb(reactant, product, lj(), config=edited, steps=2)
        assert result.config.engine["gpneb"]["lbfgs_memory"] == 11

    def test_a_keyword_argument_beats_the_record(self, reactant, product, plain_band):
        result = gpr_optim.neb(
            reactant, product, lj(), config=plain_band.config, steps=2, fmax=0.08
        )
        assert result.fmax == 0.08
        assert result.config.engine["gpneb"]["conv_tol"] == 0.08
        assert result.config.engine["gpneb"]["max_outer_iter"] == 2

    def test_a_dimer_run_repeats_from_its_record(self, near_saddle):
        first = gpr_optim.dimer(near_saddle, lj())
        again = gpr_optim.dimer(near_saddle, lj(), config=first.config)
        assert again.oracle_calls == first.oracle_calls
        assert again.energy == pytest.approx(first.energy, abs=1e-9)
        assert again.config.engine == first.config.engine
        assert again.config.arguments == first.config.arguments

    def test_a_minimize_run_repeats_from_its_record(self, near_saddle):
        first = gpr_optim.minimize(near_saddle, lj())
        again = gpr_optim.minimize(near_saddle, lj(), config=first.config)
        assert again.oracle_calls == first.oracle_calls
        assert again.config.engine == first.config.engine

    def test_a_record_for_another_search_raises(self, plain_band, near_saddle):
        with pytest.raises(InvalidArgumentError, match="neb\\(\\) run"):
            gpr_optim.dimer(near_saddle, lj(), config=plain_band.config)

    def test_a_record_of_another_format_raises(self, plain_band):
        data = plain_band.config.to_dict()
        data["format"] = 99
        with pytest.raises(InvalidArgumentError, match="format 99"):
            gpr_optim.ResolvedConfig.from_dict(data)

    def test_a_malformed_record_raises(self):
        with pytest.raises(InvalidArgumentError, match="not a ResolvedConfig"):
            gpr_optim.ResolvedConfig.from_dict({"kind": "neb"})

    @needs_loader
    def test_the_record_of_a_mapping_run_keeps_the_toml_text(self, reactant, product):
        tables = {"band": {"nimages": 5, "converged_force": 0.03}}
        first = gpr_optim.neb(reactant, product, lj(), config=tables)
        assert tomllib.loads(first.config.base["toml"]) == tables
        again = gpr_optim.neb(reactant, product, lj(), config=first.config)
        assert again.oracle_calls == first.oracle_calls
        assert again.config.base == first.config.base


# ---------------------------------------------------------------------------
# a build without the loader
# ---------------------------------------------------------------------------


class TestWithoutTheLoader:
    @pytest.fixture(autouse=True)
    def no_loader(self, monkeypatch):
        monkeypatch.setattr(_core, "HAS_CONFIG_LOADER", False)

    @pytest.mark.parametrize(
        "config", [{"band": {"nimages": 8}}, "run.toml", Path("run.toml")]
    )
    def test_a_file_or_mapping_names_the_build_option(self, reactant, product, config):
        with pytest.raises(UnsupportedError, match=re.escape(NO_LOADER)):
            gpr_optim.neb(reactant, product, lj(), config=config)

    def test_a_dimer_mapping_names_the_build_option(self, near_saddle):
        with pytest.raises(UnsupportedError, match=re.escape(NO_LOADER)):
            gpr_optim.dimer(near_saddle, lj(), config={"gp": {"gp_sigma2": 1e-4}})

    def test_native_objects_and_records_still_work(
        self, reactant, product, near_saddle, plain_band
    ):
        cfg = _core.GPNEBConfig()
        cfg.max_outer_iter = 3
        result = gpr_optim.neb(reactant, product, lj(), config=cfg, n_images=4)
        assert result.config.engine["gpneb"]["max_outer_iter"] == 3
        again = gpr_optim.neb(
            reactant, product, lj(), config=plain_band.config, steps=2
        )
        assert again.config.engine["gpneb"]["max_outer_iter"] == 2
        mapping = gpr_optim.minimize(near_saddle, lj(), config={"max_iter": 4})
        assert mapping.config.engine["minimization"]["max_iter"] == 4
