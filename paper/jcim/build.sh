#!/bin/sh
# Fetch the records, redraw the JCIM figures from them and typeset figures.tex.
# pixi run -e jcim jcim-figures puts python and tectonic on PATH.
set -eu
cd "$(dirname "$0")"
python remake_figures.py
tectonic figures.tex
