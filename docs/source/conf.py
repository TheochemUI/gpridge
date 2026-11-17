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
# Math in the Markdown reference pages: $x$ and $$ ... $$, and amsmath
# environments. A space after the opening dollar is not math, so prices
# and shell prompts written in prose are left alone.
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_dmath_allow_space = False
myst_dmath_allow_digits = False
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
    ("py:class", "sequence"),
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
# Page-view analytics are off unless the build sets GPRIDGE_DOCS_ANALYTICS
# to the script URL, so a local, PR or fork build loads no external script.
_analytics = os.environ.get("GPRIDGE_DOCS_ANALYTICS", "")
html_js_files = [(_analytics, {"defer": "defer"})] if _analytics else []

html_theme_options = {
    "github_url": "https://github.com/TheochemUI/gpridge",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 0,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "og_image_url": "https://theochemui.github.io/gpridge/_static/og-image.png",
    "nav_links": [
        {"title": "Python API", "url": "autoapi/index"},
        {"title": "C++ API", "url": "reference/cpp_api"},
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
    "source_version": "develop",
    "source_docs_path": "/docs/orgmode/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/edit-this-page.html",
        "sidebars/repo-stats.html",
    ],
}

# The published URLs have no language or version prefix, and the generated
# API pages are reference listings, not entry points for a search engine.
sitemap_url_scheme = "{link}"
sitemap_excludes = ["api/*", "autoapi/*"]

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
    "AtomicDimer": "gpr_optim._core.AtomicDimer",
    "AtomsConfiguration": "gpr_optim._core.AtomsConfiguration",
    "BandEngineKind": "gpr_optim._core.BandEngineKind",
    "ForceFn": "gpr_optim._core.ForceFn",
    "GaussianProcessRegression": "gpr_optim._core.GaussianProcessRegression",
    "Observation": "gpr_optim._core.Observation",
    "OracleFn": "gpr_optim.ase_bridge.OracleFn",
    "PotentialWrapper": "gpr_optim._core.PotentialWrapper",
    "Surrogate": "gpr_optim.surrogate.Surrogate",
    "from_rgpot": "gpr_optim._core.PotentialWrapper.from_rgpot",
    "gpr_optim.GPNEBConfig": "gpr_optim._core.GPNEBConfig",
    "ase.calculators.Calculator": "ase.calculators.calculator.Calculator",
    "RgPotFn": "gpr_optim._core.RgPotFn",
    # Callable[..., T] renders the ellipsis as a name; the Python
    # inventory lists it as a constant, not a class.
    "Ellipsis": "Ellipsis",
}


_PUBLIC_PRIVATE_MODULES = (
    "gpr_optim._core",
    "gpr_optim._observers",
    "gpr_optim._api",
    "gpr_optim._adapters",
    "gpr_optim._calculator",
)


def _reexport_candidates(target):
    """gpr_optim.run_dimer is defined in gpr_optim._api."""
    head, _, name = target.rpartition(".")
    if head != "gpr_optim":
        return []
    return [f"{module}.{name}" for module in _PUBLIC_PRIVATE_MODULES]


def _python_alias_reference(app, env, node, contnode):
    """Resolve a short or re-exported Python name, and numpy names whose
    inventory entry is not a class (numpy.float64, numpy.typing.NDArray),
    by retrying as an any-type reference to the documented object."""
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    reexports = _reexport_candidates(target)
    if target not in _PY_ALIASES and not target.startswith("numpy.") and not reexports:
        return None
    from sphinx.ext import intersphinx

    for full in [_PY_ALIASES.get(target, target), *reexports]:
        retry = node.deepcopy()
        retry["reftarget"] = full
        retry["reftype"] = "obj"
        found = env.get_domain("py").resolve_xref(
            env, node.get("refdoc", ""), app.builder, "obj", full, retry, contnode
        )
        if found:
            return found
    retry = node.deepcopy()
    retry["reftarget"] = _PY_ALIASES.get(target, target)
    retry["reftype"] = "obj"
    return intersphinx.missing_reference(app, env, retry, contnode)


def _keep_core_module(app, what, name, obj, skip, options):
    """autoapi skips underscore modules. These hold the public API that
    gpr_optim/__init__.py re-exports: _core is the compiled extension typed
    by _core.pyi, _observers the observer surface every driver exposes,
    _api the run_dimer and parameter helpers, _adapters ase_potential and
    _calculator GPRCalculator."""
    if what == "module" and name in _PUBLIC_PRIVATE_MODULES:
        return False
    return None


_ORG_ROOT = Path(__file__).resolve().parents[1] / "orgmode"


def _edit_source_link(app, pagename, templatename, context, doctree):
    """Link "Edit this page" to the org source. The RST under docs/source is
    generated and git-ignored; pages without an org source (the Doxygen and
    autoapi trees) get no link."""
    if not (_ORG_ROOT / f"{pagename}.org").is_file():
        context["edit_source_link"] = lambda filename: None
        return
    base = (
        "https://github.com/"
        f"{html_context['source_user']}/{html_context['source_repo']}/blob/"
        f"{html_context['source_version']}{html_context['source_docs_path']}"
    )
    context["edit_source_link"] = lambda filename: f"{base}{pagename}.org"


def setup(app):
    app.connect("html-page-context", _edit_source_link, priority=900)
    app.connect("missing-reference", _plain_doxid_reference)
    app.connect("missing-reference", _python_alias_reference)
    app.connect("autoapi-skip-member", _keep_core_module)
