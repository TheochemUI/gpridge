#!/usr/bin/env python3

import os
import sys

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath("../../subprojects/doxyrest/sphinx"))

# -- Project information -----------------------------------------------------
project = "gpridge"
copyright = "2022--present, gpridge developers"
author = "Rohit Goswami, Maxim Masterov, Satish Kamath"

# -- General configuration ---------------------------------------------------
extensions = [
    "doxyrest",
    "cpplexer",
    "autoapi.extension",
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
    "myst_parser",
    "sphinx.ext.napoleon",
]

myst_heading_anchors = 3
# The Python bindings document parameters in numpy style; napoleon turns
# those sections into field lists instead of definition lists.
napoleon_numpy_docstring = True
napoleon_google_docstring = False

templates_path = ["_templates"]
exclude_patterns = []

# -- AutoAPI configuration (Python bindings) ---------------------------------
autoapi_dirs = ["../../python/gpr_optim"]
autoapi_type = "python"
autoapi_keep_files = True
autoapi_ignore = ["*/_core*", "*/tests/*"]
autoapi_options = [
    "members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",
]
autodoc_mock_imports = ["gpr_optim._core"]
# gpr_optim._core is the compiled extension; the docs environment never
# builds it, so autoapi cannot follow the imports of gpr_optim._api into it.
suppress_warnings = ["autoapi.python_import_resolution"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eon": ("https://eondocs.org", None),
}

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]
html_js_files = [
    ("https://antics-api.turtletech.us/antics.js", {"defer": "defer"}),
]

html_theme_options = {
    "github_url": "https://github.com/TheochemUI/gpr_optim",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "og_image_url": "https://gpridge.rgoswami.me/_static/og-image.png",
    "nav_links": [
        {
            "title": "C++ API",
            "url": "/api-cpp/index.html",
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
    "source_repo": "gpr_optim",
    "source_version": "main",
    "source_docs_path": "/docs/source/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

html_baseurl = "https://gpridge.rgoswami.me/"


def _plain_doxid_reference(app, env, node, contnode):
    """doxyrest links a type name to the member doxygen resolved it to, and
    for a constructor doxygen writes no anchor; render such a link as text."""
    if node.get("reftarget", "").startswith("doxid-"):
        return contnode
    return None


def setup(app):
    app.connect("missing-reference", _plain_doxid_reference)
