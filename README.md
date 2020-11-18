# gpr_dimer

Port of the GPR-dimer code from Matlab to C++

# HOWTO

1. Download `googletests` framework:

```bash
$ git submodule init
$ git submodule update
```

2. Patch `CMakeLists.txt`:

```bash
$ cd googletest/googletest
$ patch < ../../cmake_gtest.patch
```

3. Build `googletests` framework (replace `g++` with a compiler of your choice):

```bash
$ mkdir -p build
$ cd build
$ cmake -DCMAKE_CXX_COMPILER="g++" -DCMAKE_CXX_FLAGS="-std=c++11" ../
$ make all
```

4. Go to the main directory of this repository and call `make`:

```bash
$ make OBJDIR=obj EXE_NAME=gpr.out LIBS_PATHS=-L./googletest/googletest/build/lib
```

5. Compile the internal Fortran code (separate compilation for now) and copy `mEAMCUH2` executable to the main directory:

```bash
$ cd gpr/eam_potential_fortran
$ make
$ cp mEAMCUH2 ../../
```

6. Run the code:

```bash
$ ./gpr.out
```

7. Requires Eigen3 library, download the latest version.

## GPy

For the older python code, recompile the `eam` module:

```bash
cd Python
f2py -c eam.pyf eamroutines.f90
```

We will also need to manually modify the GPy source. For this reason it is best to leverage `poetry` to get a local installation.

```bash
cd Python
# First time only
poetry install
cp GPy\ files/{static,rbf_atomic_var2,rbf_atomic,add}.py .venv/lib/python3.8/site-packages/GPy/kern/src/
cp "GPy files/__init__.py" .venv/lib/python3.8/site-packages/GPy/kern/
# Everytime
poetry shell
# Profit!
python demo_CuH2_atomic_GP_dimer.py
```

# Documentation

To build and view the documentation, we have:

```bash
cd docs
poetry install
poetry shell
make html
darkhttpd build/html
```
