#!/bin/sh
set -e
cd "$(dirname "$0")"
gfortran -c -O2 -std=legacy -fPIC -o utility.o utility.f
gfortran -c -O2 -std=legacy -fPIC -o ch52008.o ch52008.f
gfortran -c -O2 -fPIC -o cbe_batch.o cbe_batch.f90
gfortran -shared -o ../libcbe.so utility.o ch52008.o cbe_batch.o
