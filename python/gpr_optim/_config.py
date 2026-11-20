# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The ``config=`` argument of :func:`~gpr_optim.neb`, :func:`~gpr_optim.dimer`
and :func:`~gpr_optim.minimize`, and the engine settings they start from.

A one-call search sets the engine settings that its arguments name and
leaves every other setting at the library default of the engine
configuration (``GPNEBConfig`` and ``OCINEBConfig`` for a band, the canonical
dimer parameters for a dimer, ``MinimizationConfig`` for a minimisation).
The defaults of :class:`~gpr_optim.session.GPNEBSession`, which differ from
the library in a few settings, do not apply to :func:`~gpr_optim.neb`.

Every read of a configuration goes through :func:`load`. It is the one place
that knows where a configuration comes from, so a shared configuration
library can replace it without a change to the searches. :func:`load` does
not define a schema. A TOML file, a Cap'n Proto file and a mapping go to the
loader that ``gprn`` and ``gprd`` use (``_core.load_config``), which owns the
keys, the types and the error messages. A native configuration object
(``GPNEBConfig``, ``MinimizationConfig``) is read attribute by attribute.

What a search does with the loaded values is in ``search.py``. A setting
takes the first of:

1. the keyword argument that the caller passed;
2. the value of the named preset (``preset="paper"``);
3. the value of the configuration;
4. the library default.

A key that the configuration leaves out takes the schema default, and the
schema defaults are the library defaults, so ``config={}`` runs as no
configuration does. A dimer applies the keys of :data:`DIMER_KEYS` and
raises for any other key.
"""

from __future__ import annotations

import contextvars
import enum
import functools
import inspect
import json
import math
import os
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gpr_optim.errors import InvalidArgumentError, UnsupportedError

RECORD_FORMAT = 1
"""Version of the :class:`ResolvedConfig` record layout."""

KINDS = ("neb", "dimer", "minimize")

_GIVEN: contextvars.ContextVar[frozenset] = contextvars.ContextVar(
    "gpr_optim_given_arguments", default=frozenset()
)

# Attributes of GPNEBConfig that the one-call function sets itself, whatever
# a configuration says: the band, its seed path and the progress report.
NEB_OWNED = frozenset({"mode", "has_initial_path", "n_atoms", "use_idpp", "verbose"})

MINIMIZE_OWNED = frozenset({"verbose"})

# GPNEBConfig attributes that the Gaussian process object of the call sets.
# They follow a gp= argument that the caller passed.
GP_CHAIN_ATTRIBUTES = frozenset(
    {
        "uncertainty_mode",
        "use_psis_laplace",
        "use_psis_deterministic",
        "use_delta_method",
        "rff_features",
        "rff_force_tol_fraction",
        "use_hssvd_solver",
        "disable_output_normalization",
        "hyperparameter_mode",
    }
)

DIMER_KEYS = {
    "gp.gp_sigma2": "gp_sigma2",
    "gp.jitter_sigma2": "jitter_sigma2",
    "gp.noise_sigma2": "sigma2",
    "gp.profile_predict_mean": "profile_predict_mean",
    "gp.profile_energy_split": "profile_energy_split",
    "gp.profile_gradient_split": "profile_gradient_split",
    "gp.max_iter": "max_iter",
    "gp.tol_func": "tolerance_func",
    "gp.tol_sol": "tolerance_sol",
    "gp.scalapack_block_size": "scalapack_block_size",
    "gp.scalapack_nprow": "scalapack_nprow",
    "gp.model_profile": None,
}
"""The keys of a configuration that :func:`~gpr_optim.dimer` applies, with the
dimer parameter that each sets. They are the keys that ``gprd`` applies to a
dimer; ``gp.model_profile`` selects the model profile. The reader has no
table for the dimer settings themselves."""

# One-call argument names whose engine attribute has another name.
ALIASES = {
    "fmax": ("conv_tol", "force_tolerance"),
    "steps": ("max_outer_iter", "max_iter"),
    "climbing": ("climbing_image",),
    "geometric_spring": ("use_geometric_spring",),
}


def tracks_given(func):
    """Record which parameters a call passed, for :func:`given`.

    The signature of ``func`` is unchanged. The record is per call and per
    thread, so a search can tell ``seed=42`` typed by the caller from the
    default.
    """
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            names = set(kwargs)
        else:
            names = set()
            for name, value in bound.arguments.items():
                if signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                    names.update(value)
                else:
                    names.add(name)
        token = _GIVEN.set(frozenset(names))
        try:
            return func(*args, **kwargs)
        finally:
            _GIVEN.reset(token)

    return wrapper


def given() -> frozenset:
    """Names of the parameters that the running one-call function was given."""
    return _GIVEN.get()


def covered_attributes(names, extra: frozenset = frozenset()) -> frozenset:
    """Engine attributes that the caller set through keyword arguments."""
    out = set(extra)
    for name in names:
        out.update(ALIASES.get(name, (name,)))
    return frozenset(out)


def _plain(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str, enum.Enum))


def attributes(obj: Any) -> dict:
    """The scalar and enum attributes of a native configuration object.

    Arrays, lists and callables are left out: the one-call functions fill
    those from the geometry and the calculator.
    """
    out = {}
    for name in dir(type(obj)):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            continue
        if _plain(value):
            out[name] = value
    return out


def encode(value: Any) -> Any:
    """A JSON-ready form of a value: enum members become their names."""
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, Mapping):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (bool, int, float, str)):
        return item()
    return value


def set_attribute(obj: Any, name: str, value: Any) -> None:
    """Assign ``value`` to ``obj.name``; a string names an enum member."""
    try:
        current = getattr(obj, name)
    except AttributeError:
        raise InvalidArgumentError(
            f"{type(obj).__name__} has no setting {name!r}; the configuration "
            "was written for another version of gpr_optim"
        ) from None
    if isinstance(current, enum.Enum) and isinstance(value, str):
        members = type(current).__members__
        if value not in members:
            raise InvalidArgumentError(
                f"{name} must be one of {', '.join(members)}; got {value!r}"
            )
        value = members[value]
    try:
        setattr(obj, name, value)
    except TypeError:
        raise InvalidArgumentError(
            f"{name} cannot take {value!r} ({type(value).__name__}); the "
            f"current value is {current!r}"
        ) from None


def apply_attributes(obj: Any, values: Mapping, skip: frozenset = frozenset()) -> None:
    """Assign every entry of ``values`` that is not in ``skip``."""
    for name, value in values.items():
        if name not in skip:
            set_attribute(obj, name, value)


def library_band_settings() -> tuple[dict, dict]:
    """The attributes of a default ``GPNEBConfig`` and ``OCINEBConfig``.

    The climbing-image force tolerance follows the band tolerance, as in
    ``gprn``.
    """
    core = _core()
    gpneb = attributes(core.GPNEBConfig())
    ocineb = attributes(core.OCINEBConfig())
    ocineb["force_tolerance"] = gpneb["conv_tol"]
    return gpneb, ocineb


def seed_path_method(gpneb: Mapping) -> str:
    """The seed path that the band flags of a configuration select.

    The rule is that of ``GPNEB``, which ``gprn`` runs: the band is a linear
    interpolation unless ``use_idpp`` is set, and with ``use_idpp`` it is a
    sequential IDPP band when ``use_sidpp`` is set too.
    """
    if not gpneb.get("use_idpp", False):
        return "linear"
    if gpneb.get("use_sidpp", False):
        return "sidpp_geodesic" if gpneb.get("sidpp_geodesic", False) else "sidpp"
    return "idpp"


# ---------------------------------------------------------------------------
# the loader
# ---------------------------------------------------------------------------


def _core():
    from gpr_optim import _core

    return _core


def _need_loader() -> None:
    if not getattr(_core(), "HAS_CONFIG_LOADER", False):
        raise UnsupportedError(
            "config= with a file or a mapping reads the configuration with the "
            "loader of gprn and gprd, which this build of gpr_optim does not "
            "have. Build it with -Duse_capnp=true. A native configuration "
            "object (GPNEBConfig, MinimizationConfig) and a ResolvedConfig "
            "work in every build"
        )


def _load_file(path: str, kind: str) -> dict:
    _need_loader()
    if not os.path.exists(path):
        raise InvalidArgumentError(f"config file not found: {path}")
    return _core().load_config(path, "dimer" if kind == "dimer" else "neb")


def _toml_key(key: Any) -> str:
    text = str(key)
    if text and all(c.isalnum() and c.isascii() or c in "_-" for c in text):
        return text
    return json.dumps(text)


def _toml_value(key: str, value: Any) -> str:
    if isinstance(value, enum.Enum):
        value = value.name
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (bool, int, float, str, list, tuple)):
        value = item()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if value in (float("inf"), float("-inf")):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(key, v) for v in value) + "]"
    raise InvalidArgumentError(
        f"config key {key!r} has a value of type {type(value).__name__}, which "
        "a TOML file cannot hold; use a number, a string, a bool or a list"
    )


def toml_text(mapping: Mapping) -> str:
    """Write a nested mapping as TOML text, tables for nested mappings."""
    lines: list[str] = []

    def emit(prefix: str, table: Mapping) -> None:
        scalars = [(k, v) for k, v in table.items() if not isinstance(v, Mapping)]
        tables = [(k, v) for k, v in table.items() if isinstance(v, Mapping)]
        if prefix:
            lines.append(f"[{prefix}]")
        for key, value in scalars:
            lines.append(f"{_toml_key(key)} = {_toml_value(str(key), value)}")
        if scalars or prefix:
            lines.append("")
        for key, value in tables:
            name = _toml_key(key)
            emit(f"{prefix}.{name}" if prefix else name, value)

    emit("", mapping)
    return "\n".join(lines)


def _load_text(text: str, kind: str) -> dict:
    _need_loader()
    with tempfile.TemporaryDirectory(prefix="gpr_optim_config_") as tmp:
        path = os.path.join(tmp, "config.toml")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        try:
            return _load_file(path, kind)
        except InvalidArgumentError as exc:
            raise InvalidArgumentError(str(exc).replace(path, "<mapping>")) from None


def _dotted_keys(table: Mapping, prefix: str = "") -> list[str]:
    keys = []
    for key, value in table.items():
        if isinstance(value, Mapping):
            keys.extend(_dotted_keys(value, f"{prefix}{key}."))
        else:
            keys.append(f"{prefix}{key}")
    return keys


# ---------------------------------------------------------------------------
# what a configuration holds
# ---------------------------------------------------------------------------


@dataclass
class LoadedConfig:
    """A configuration, read.

    Attributes
    ----------
    kind : str
        ``"neb"``, ``"dimer"`` or ``"minimize"``.
    values : dict
        Settings that the one-call function needs before it builds the
        engine configuration, under its own argument names: ``fmax``,
        ``steps``, ``n_images``, ``seed``, ``climbing``, ``spring_constant``,
        ``model_profile`` and ``convergence_force_norm`` where the
        configuration says them.
    gpneb, ocineb : dict
        Attribute values for ``GPNEBConfig`` and ``OCINEBConfig``.
    gp_init : dict
        Explicit GP initialisation values (``gp_sigma2`` and so on).
    parameters : dict
        Dimer parameters, in the keys of ``default_parameters()``.
    attributes : dict
        Attribute values for ``MinimizationConfig``.
    driver : dict
        Settings of the command-line driver that a one-call function does
        not use: the endpoint files, the potential and the output files.
    base : dict or None
        Where the configuration came from, for the record.
    arguments : dict
        Arguments of the call that a :class:`ResolvedConfig` recorded.
    """

    kind: str
    values: dict = field(default_factory=dict)
    gpneb: dict = field(default_factory=dict)
    ocineb: dict = field(default_factory=dict)
    gp_init: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    attributes: dict = field(default_factory=dict)
    driver: dict = field(default_factory=dict)
    base: dict | None = None
    arguments: dict = field(default_factory=dict)

    def value(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)


def _check_band_mode(mode: Any, where: str) -> None:
    name = getattr(mode, "name", str(mode))
    if name != "GP_OIE":
        raise InvalidArgumentError(
            f"{where} selects the band mode {name}, but neb() runs the GP-OIE "
            "search. Leave the mode out, or run gprn for the other modes"
        )


def _neb_from_loader(raw: dict, base: dict | None) -> LoadedConfig:
    gpneb = attributes(raw["gpneb"])
    ocineb = attributes(raw["ocineb"])
    driver = dict(raw["driver"])
    _check_band_mode(raw["gpneb"].mode, "the configuration")
    # gprn reads the seed from the driver table and sets the climbing-image
    # force tolerance from the band's. The profile reaches the session as the
    # model_profile value.
    gpneb["seed"] = int(driver["seed"])
    gpneb.pop("model_profile", None)
    ocineb["force_tolerance"] = gpneb["conv_tol"]
    values = {
        "fmax": float(gpneb["conv_tol"]),
        "steps": int(gpneb["max_outer_iter"]),
        "climbing": bool(gpneb["climbing_image"]),
        "spring_constant": float(gpneb["spring_constant"]),
        "n_images": int(driver["n_images"]),
        "seed": int(driver["seed"]),
        "model_profile": str(raw["model_profile"]),
    }
    return LoadedConfig(
        "neb",
        values=values,
        gpneb=gpneb,
        ocineb=ocineb,
        gp_init=dict(raw["gp_init"]),
        driver=driver,
        base=base,
    )


def _neb_from_object(cfg: Any) -> LoadedConfig:
    _check_band_mode(cfg.mode, "the GPNEBConfig")
    gpneb = attributes(cfg)
    values = {
        "fmax": float(cfg.conv_tol),
        "steps": int(cfg.max_outer_iter),
        "climbing": bool(cfg.climbing_image),
        "spring_constant": float(cfg.spring_constant),
        "seed": int(cfg.seed),
    }
    return LoadedConfig(
        "neb", values=values, gpneb=gpneb, base={"engine": "GPNEBConfig"}
    )


def _dimer_from_loader(raw: dict, text: str, base: dict | None) -> LoadedConfig:
    keys = _dotted_keys(tomllib.loads(text))
    unused = sorted(key for key in keys if key not in DIMER_KEYS)
    if unused:
        raise InvalidArgumentError(
            f"dimer() does not apply the configuration keys {', '.join(unused)}. "
            f"It applies {', '.join(DIMER_KEYS)}; set the other settings of "
            "the dimer with its arguments"
        )
    parameters = {
        DIMER_KEYS[key]: raw["parameters"][DIMER_KEYS[key]]
        for key in keys
        if DIMER_KEYS[key] is not None
    }
    values = {}
    if "gp.model_profile" in keys:
        values["model_profile"] = str(raw["model_profile"])
    return LoadedConfig("dimer", values=values, parameters=parameters, base=base)


def _minimize_from_object(cfg: Any) -> LoadedConfig:
    attrs = attributes(cfg)
    values = {
        "fmax": float(cfg.conv_tol),
        "steps": int(cfg.max_iter),
        "seed": int(cfg.seed),
    }
    if int(cfg.max_oracle_calls) > 0:
        values["max_oracle_calls"] = int(cfg.max_oracle_calls)
    return LoadedConfig(
        "minimize",
        values=values,
        attributes=attrs,
        base={"engine": "MinimizationConfig"},
    )


def _minimize_from_mapping(mapping: Mapping) -> LoadedConfig:
    cfg = _core().MinimizationConfig()
    known = attributes(cfg)
    attrs = {}
    for name, value in mapping.items():
        if name not in known:
            import difflib

            near = difflib.get_close_matches(str(name), sorted(known), n=3)
            hint = f"; did you mean {', '.join(near)}?" if near else "."
            raise InvalidArgumentError(
                f"minimize() config has an unknown setting {name!r}{hint} The "
                "names are the attributes of MinimizationConfig"
            )
        if isinstance(value, Mapping):
            raise InvalidArgumentError(
                f"minimize() config setting {name!r} is a table. minimize() has "
                "no TOML tables; give the MinimizationConfig settings as a flat "
                "mapping"
            )
        set_attribute(cfg, name, value)
        attrs[name] = getattr(cfg, name)
    values = {}
    if "conv_tol" in attrs:
        values["fmax"] = float(attrs["conv_tol"])
    if "max_iter" in attrs:
        values["steps"] = int(attrs["max_iter"])
    if "seed" in attrs:
        values["seed"] = int(attrs["seed"])
    if "max_oracle_calls" in attrs and int(attrs["max_oracle_calls"]) > 0:
        values["max_oracle_calls"] = int(attrs["max_oracle_calls"])
    return LoadedConfig(
        "minimize",
        values=values,
        attributes=attrs,
        base={"mapping": {k: encode(v) for k, v in attrs.items()}},
    )


def _text_base(text: str, source: str | None) -> dict:
    base: dict = {"toml": text}
    if source is not None:
        base["source"] = source
    return base


def accepted_forms(kind: str) -> str:
    if kind == "neb":
        return (
            "a path to a TOML or Cap'n Proto file, a mapping with the TOML "
            "tables of gprn (for example {'band': {'nimages': 8}}), a "
            "GPNEBConfig, or the ResolvedConfig of an earlier result"
        )
    if kind == "dimer":
        return (
            "a path to a TOML file, a mapping with the TOML tables of gprd "
            "(for example {'gp': {'gp_sigma2': 1e-4}}), or the ResolvedConfig "
            "of an earlier result"
        )
    return (
        "a MinimizationConfig, a flat mapping of MinimizationConfig settings, "
        "or the ResolvedConfig of an earlier result"
    )


def load(config: Any, kind: str) -> LoadedConfig | None:
    """Read ``config`` for the search ``kind``; ``None`` reads nothing.

    This is the only function that touches a configuration source. To read
    another configuration library, change this function and keep the
    :class:`LoadedConfig` it returns.
    """
    if config is None:
        return None
    if kind not in KINDS:
        raise ValueError(f"unknown search kind {kind!r}")
    if isinstance(config, ResolvedConfig):
        return config._reload(kind)
    if isinstance(config, (str, os.PathLike)):
        if kind == "minimize":
            raise InvalidArgumentError(
                "minimize() reads no configuration file: gprn and gprd have no "
                "minimisation settings in TOML or Cap'n Proto. Pass "
                f"{accepted_forms(kind)}"
            )
        path = os.fspath(config)
        is_toml = path.lower().endswith(".toml")
        if kind == "dimer" and not is_toml:
            raise InvalidArgumentError(
                f"dimer() reads no Cap'n Proto file ({path}): such a file holds "
                "every gprd setting, and dimer() applies only some of them. Run "
                f"gprd --config with it, or pass {accepted_forms(kind)}"
            )
        raw = _load_file(path, kind)
        text = None
        if is_toml:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        base = _text_base(text, path) if text is not None else {"source": path}
        return (
            _neb_from_loader(raw, base)
            if kind == "neb"
            else _dimer_from_loader(raw, text, base)
        )
    if isinstance(config, Mapping):
        if kind == "minimize":
            return _minimize_from_mapping(config)
        text = toml_text(config)
        raw = _load_text(text, kind)
        base = _text_base(text, None)
        return (
            _neb_from_loader(raw, base)
            if kind == "neb"
            else _dimer_from_loader(raw, text, base)
        )
    core = _core()
    if kind == "neb" and isinstance(config, core.GPNEBConfig):
        return _neb_from_object(config)
    if kind == "minimize" and isinstance(config, core.MinimizationConfig):
        return _minimize_from_object(config)
    others = [
        name
        for name, cls in (
            ("GPNEBConfig", core.GPNEBConfig),
            ("MinimizationConfig", core.MinimizationConfig),
        )
        if isinstance(config, cls)
    ]
    if others:
        search = {"GPNEBConfig": "neb", "MinimizationConfig": "minimize"}[others[0]]
        raise InvalidArgumentError(
            f"{kind}() cannot use a {others[0]}; it configures {search}()"
        )
    raise InvalidArgumentError(
        f"config must be {accepted_forms(kind)}; got {type(config).__name__}"
    )


# ---------------------------------------------------------------------------
# the record of a run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedConfig:
    """Every setting of a finished search, enough to run it again.

    ``result.config`` holds one. Pass it as ``config=`` to the same function
    to repeat the search with the same settings, even after the library
    defaults have changed. :meth:`to_json` and :meth:`from_json` keep it in
    a file.

    Attributes
    ----------
    kind : str
        ``"neb"``, ``"dimer"`` or ``"minimize"``.
    arguments : dict
        The resolved arguments of the call under the names of the one-call
        function: tolerance, budget, seed, image count and so on. Geometry
        and calculator are not part of the record.
    engine : dict
        Every scalar setting of the engine configuration that the search
        ran with, after the configuration and the keyword arguments were
        applied. ``engine["gpneb"]`` and ``engine["ocineb"]`` for a band,
        ``engine["parameters"]`` for a dimer and ``engine["minimization"]``
        for a minimisation.
    base : dict or None
        The configuration that the call was given: the TOML text and the
        file it came from, the settings of a mapping, or the name of a native
        object. ``None`` when the call had none. The record is
        self-contained without it; it shows where the settings came from.
    version : str
        The ``gpr_optim`` version that wrote the record.
    format : int
        The layout of the record.
    """

    kind: str
    arguments: dict
    engine: dict
    base: dict | None = None
    version: str = ""
    format: int = RECORD_FORMAT

    def to_dict(self) -> dict:
        """The record as plain JSON-ready data."""
        return {
            "format": self.format,
            "kind": self.kind,
            "version": self.version,
            "arguments": encode(self.arguments),
            "engine": encode(self.engine),
            "base": encode(self.base),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> ResolvedConfig:
        """Rebuild a record from :meth:`to_dict` output."""
        try:
            fmt = int(data["format"])
            kind = str(data["kind"])
            arguments = dict(data["arguments"])
            engine = {k: dict(v) for k, v in data["engine"].items()}
        except (KeyError, TypeError, ValueError):
            raise InvalidArgumentError(
                "not a ResolvedConfig record: it needs format, kind, "
                "arguments and engine"
            ) from None
        if fmt != RECORD_FORMAT:
            raise InvalidArgumentError(
                f"ResolvedConfig format {fmt} is not readable here; this "
                f"version reads format {RECORD_FORMAT}"
            )
        if kind not in KINDS:
            raise InvalidArgumentError(f"unknown search kind {kind!r} in the record")
        return cls(
            kind=kind,
            arguments=arguments,
            engine=engine,
            base=data.get("base"),
            version=str(data.get("version", "")),
            format=fmt,
        )

    def to_json(self, **kwargs: Any) -> str:
        """The record as JSON text."""
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls, text: str) -> ResolvedConfig:
        """Rebuild a record from :meth:`to_json` output."""
        return cls.from_dict(json.loads(text))

    def _reload(self, kind: str) -> LoadedConfig:
        if kind != self.kind:
            raise InvalidArgumentError(
                f"{kind}() cannot use the ResolvedConfig of a {self.kind}() "
                "run; pass the record of an earlier "
                f"{kind}() result"
            )
        args = dict(self.arguments)
        engine = self.engine
        if kind == "neb":
            return LoadedConfig(
                "neb",
                values=dict(args),
                gpneb=dict(engine.get("gpneb", {})),
                ocineb=dict(engine.get("ocineb", {})),
                gp_init=dict(engine.get("gp_init", {})),
                base=self.base,
                arguments=args,
            )
        if kind == "dimer":
            return LoadedConfig(
                "dimer",
                values=dict(args),
                parameters=dict(engine.get("parameters", {})),
                base=self.base,
                arguments=args,
            )
        return LoadedConfig(
            "minimize",
            values=dict(args),
            attributes=dict(engine.get("minimization", {})),
            base=self.base,
            arguments=args,
        )


def record(
    kind: str, arguments: Mapping, engine: Mapping, loaded: LoadedConfig | None
) -> ResolvedConfig:
    """Build the record that a result carries."""
    from gpr_optim._version import resolve_version

    return ResolvedConfig(
        kind=kind,
        arguments=encode(dict(arguments)),
        engine={name: encode(dict(values)) for name, values in engine.items()},
        base=None if loaded is None else loaded.base,
        version=resolve_version(),
    )
