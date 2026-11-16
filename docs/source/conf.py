#!/usr/bin/env python3

import os
import re
import sys
from pathlib import Path

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath("../../subprojects/doxyrest/sphinx"))

# -- Project information -----------------------------------------------------
project = "GPRidge"
copyright = "Copyright (c) gpridge developers"
author = "Rohit Goswami, Maxim Masterov, Satish Kamath"

# The version line of project() in meson.build is the source of the version.
_MESON = Path(__file__).resolve().parents[2] / "meson.build"
_found = re.findall(
    r"^[ \t]*version: '([0-9]+\.[0-9]+\.[0-9]+)',[ \t]*$",
    _MESON.read_text(encoding="utf-8"),
    re.M,
)
if len(_found) != 1:
    raise SystemExit(
        f"meson.build must contain one project version line, found {_found!r}"
    )
release = _found[0]
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
extensions = [
    "doxyrest",
    "cpplexer",
    "autoapi.extension",
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"

# Strip shell prompts and Python REPL markers when a code block is copied.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

myst_heading_anchors = 3
# The Python bindings document parameters in numpy style; napoleon turns
# those sections into field lists instead of definition lists.
napoleon_numpy_docstring = True
napoleon_google_docstring = False
# Read "int, optional", "default 42" and {"a", "b"} as numpy type specs
# rather than as class names, and map the compiled-module names that the
# docstrings write unqualified to their documented home in gpr_optim._core.
napoleon_preprocess_types = True
napoleon_type_aliases = {
    name: f"~gpr_optim._core.{name}"
    for name in (
        "AcquisitionType",
        "AtomsConfiguration",
        "GPModelProfile",
        "GPNEBConfig",
        "GPNEBResult",
        "NEBMode",
        "Observation",
    )
}

# Plain-language types of numpy-style docstrings, and the private base
# class that ase_active_gp selects at import time.
nitpick_ignore = [
    ("py:class", "array"),
    ("py:class", "array-like"),
    ("py:class", "callable"),
    ("py:class", "file-like"),
    ("py:obj", "_CALC_BASE"),
]

templates_path = ["_templates"]
exclude_patterns = []

# -- AutoAPI configuration (Python bindings) ---------------------------------
autoapi_dirs = ["../../python/gpr_optim"]
autoapi_type = "python"
autoapi_keep_files = True
# _core is the compiled nanobind extension. The docs environment never
# builds it; autoapi reads its signatures from the _core.pyi stub instead.
autoapi_ignore = ["*/tests/*"]
autoapi_options = [
    "members",
    # Most of the _core.pyi stub carries signatures without docstrings;
    # list those members too.
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eon": ("https://eondocs.org", None),
    "ase": ("https://docs.ase-lib.org", None),
}

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]
html_favicon = "_static/favicon.png"
html_title = f"GPRidge {release}"
html_js_files = [
    ("https://antics-api.turtletech.us/antics.js", {"defer": "defer"}),
]

html_theme_options = {
    "github_url": "https://github.com/TheochemUI/gpridge",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "og_image_url": "https://theochemui.github.io/gpridge/_static/og-image.png",
    "nav_links": [
        {
            "title": "C++ API",
            "url": "https://theochemui.github.io/gpridge/api-cpp/index.html",
            "resource": True,
        },
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Saddle point finding on potential energy surfaces",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me",
                    "summary": "Universal RPC potential interface",
                },
            ],
        },
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "TheochemUI",
    "source_repo": "gpridge",
    "source_version": "main",
    "source_docs_path": "/docs/source/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
    ],
}

# Project Pages URL. The custom domain gpridge.rgoswami.me has no DNS
# record yet; once a CNAME record points at theochemui.github.io, add a
# CNAME file to _static's html_extra_path and move this to that host.
html_baseurl = "https://theochemui.github.io/gpridge/"

# Anonymous checks cannot see this private repository, the Pages site is
# not published yet, and several publishers refuse a link checker.
# Lychee uses the same exclusions (.lychee.toml).
linkcheck_ignore = [
    r"^http://host:port/?$",
    r"^https?://libit\.sourceforge\.net/",
    r"^https://doi\.org/",
    r"^https://theochemui\.github\.io/gpridge",
    r"^https://gpridge\.rgoswami\.me",
    r"^https://github\.com/[Tt]heochemUI/gpridge",
    r"^https://github\.com/[Tt]heochemui/gpr_optim/(issues|pull|tree)/",
    r"^https://github\.com/HaoZeke/gpridge_repro",
    r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|example\.com)",
]
linkcheck_timeout = 20
linkcheck_retries = 3
linkcheck_rate_limit_timeout = 30.0


def _plain_doxid_reference(app, env, node, contnode):
    """doxyrest links a type name to the member doxygen resolved it to, and
    for a constructor doxygen writes no anchor; render such a link as text."""
    if node.get("reftarget", "").startswith("doxid-"):
        return contnode
    return None


# Names that signatures and type hints write short or through a re-export,
# and the documented object each one is.
_PY_ALIASES = {
    "AcquisitionType": "gpr_optim._core.AcquisitionType",
    "AtomsConfiguration": "gpr_optim._core.AtomsConfiguration",
    "ForceFn": "gpr_optim._core.ForceFn",
    "Observation": "gpr_optim._core.Observation",
    "OracleFn": "gpr_optim.ase_bridge.OracleFn",
    "Surrogate": "gpr_optim.surrogate.Surrogate",
    "from_rgpot": "gpr_optim._core.PotentialWrapper.from_rgpot",
    "gpr_optim.GPNEBConfig": "gpr_optim._core.GPNEBConfig",
    "ase.calculators.Calculator": "ase.calculators.calculator.Calculator",
    "RgPotFn": "gpr_optim._core.RgPotFn",
    # Callable[..., T] renders the ellipsis as a name; the Python
    # inventory lists it as a constant, not a class.
    "Ellipsis": "Ellipsis",
}


def _python_alias_reference(app, env, node, contnode):
    """Resolve a short or re-exported Python name, and numpy names whose
    inventory entry is not a class (numpy.float64, numpy.typing.NDArray),
    by retrying as an any-type reference to the documented object."""
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    if target not in _PY_ALIASES and not target.startswith("numpy."):
        return None
    full = _PY_ALIASES.get(target, target)
    from sphinx.ext import intersphinx

    retry = node.deepcopy()
    retry["reftarget"] = full
    retry["reftype"] = "obj"
    found = env.get_domain("py").resolve_xref(
        env, node.get("refdoc", ""), app.builder, "obj", full, retry, contnode
    )
    return found or intersphinx.missing_reference(app, env, retry, contnode)


def _keep_core_module(app, what, name, obj, skip, options):
    """autoapi skips underscore modules. gpr_optim._core is the public
    compiled API, typed by _core.pyi, and gpr_optim._observers defines the
    observer surface every driver exposes, so document both."""
    if what == "module" and name in ("gpr_optim._core", "gpr_optim._observers"):
        return False
    return None


def setup(app):
    app.connect("missing-reference", _plain_doxid_reference)
    app.connect("missing-reference", _python_alias_reference)
    app.connect("autoapi-skip-member", _keep_core_module)
