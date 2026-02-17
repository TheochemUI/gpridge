#!/usr/bin/env python3

import os
import sys

# -- Project information -----------------------------------------------------
project = "gproptim"
copyright = "2022--present, gproptim developers"
author = "Rohit Goswami, Maxim Masterov, Satish Kamath"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
]

templates_path = ["_templates"]
exclude_patterns = []

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]

html_theme_options = {
    "github_url": "https://github.com/TheochemUI/gpr_optim",
}

html_baseurl = "gproptim.rgoswami.me"
