#!/bin/sh
# Thread pins for the timings. Run from a checkout that contains bench/instanton_gp.
set -e
sh bench/instanton_gp/fortran/build_cbe.sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$(pwd)/python:$(pwd)/python/gpridge/instanton/spectral:$(pwd)/python/gpridge/instanton/bead"
python3 -m gpridge.instanton.manifold_ef
python3 bench/instanton_gp/campaign.py 11
python3 bench/instanton_gp/bead_case.py 300 bare
python3 bench/instanton_gp/bead_case.py 300 gp
python3 bench/instanton_gp/malo_case.py bare
python3 bench/instanton_gp/malo_case.py gp
python3 bench/instanton_gp/water_case.py
python3 bench/instanton_gp/figures.py
