# HDF5 1.12 or newer

`managers/io/H5Dump.cpp` calls `H5Fis_accessible`. That function arrived in
HDF5 1.12, and `meson.build` asks pkg-config for `hdf5` version `>=1.12`
when `-Duse_hdf5=true` (the default). Ubuntu 24.04 `libhdf5-dev` is 1.10
and does not declare the function, so a configure that uses it stops.

HDF5 1.14.6 satisfies the floor. Take the release tarball

    https://support.hdfgroup.org/releases/hdf5/v1_14/v1_14_6/downloads/hdf5-1.14.6.tar.gz

and install it into a prefix of your choosing:

    tar -xzf hdf5-1.14.6.tar.gz
    cmake -S hdf5-1.14.6 -B hdf5-1.14.6/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DBUILD_SHARED_LIBS=ON \
      -DHDF5_BUILD_CPP_LIB=OFF \
      -DHDF5_BUILD_FORTRAN=OFF \
      -DHDF5_BUILD_JAVA=OFF \
      -DHDF5_ENABLE_PARALLEL=OFF \
      -DHDF5_ENABLE_Z_LIB_SUPPORT=ON \
      -DHDF5_BUILD_EXAMPLES=OFF
    cmake --build hdf5-1.14.6/build
    cmake --install hdf5-1.14.6/build

Point pkg-config at that prefix and leave `CONDA_PREFIX` unset. When
`CONDA_PREFIX/lib` exists, Meson takes `libhdf5` from there and does not
apply the version check.

    unset CONDA_PREFIX
    export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    pkg-config --modversion hdf5

`pkg-config --modversion` is not the header version and it is not the
version inside the linked `libhdf5`. Record both, and write both into
the build log. A log that only shows pkg-config failing to find `hdf5`,
or `libhdf5` found by name, has neither.

The header version is the `H5_VERS_*` macros in the `H5public.h` on
the compile include path:

    grep -E '#define H5_VERS_(MAJOR|MINOR|RELEASE|SUBRELEASE|STR|INFO) ' \
      "$(pkg-config --variable=includedir hdf5)/H5public.h"

The linked version is `H5get_libversion` of the library pkg-config
links. Load that libdir, so a different `libhdf5` on the default
loader path is not the one that answers. `h5cc -showconfig` from the
same prefix prints its `HDF5 Version` line as well:

    cat > h5vers.c << 'EOF'
    #include <stdio.h>
    #include "H5public.h"
    int main(void) {
        unsigned maj = 0, min = 0, rel = 0;
        herr_t rc = H5get_libversion(&maj, &min, &rel);
        printf("H5get_libversion %u.%u.%u rc %d\n", maj, min, rel, (int)rc);
        return rc < 0 ? 1 : 0;
    }
    EOF
    cc -o h5vers h5vers.c $(pkg-config --cflags --libs hdf5)
    LD_LIBRARY_PATH="$(pkg-config --variable=libdir hdf5)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      ./h5vers
    "$(pkg-config --variable=exec_prefix hdf5)/bin/h5cc" -showconfig

`H5_VERS_MAJOR`, `H5_VERS_MINOR`, and `H5_VERS_RELEASE` have to match
the three integers from `H5get_libversion`, and `h5cc -showconfig`
has to print that same release. The release has to be 1.12 or newer.

The 1.14.6 prefix this tree was configured against recorded:

    #define H5_VERS_MAJOR 1
    #define H5_VERS_MINOR 14
    #define H5_VERS_RELEASE 6
    #define H5_VERS_SUBRELEASE ""
    #define H5_VERS_STR "1.14.6"
    #define H5_VERS_INFO "HDF5 library version: 1.14.6"
    H5get_libversion 1.14.6 rc 0
    HDF5 Version: 1.14.6

That same release has to be what `pkg-config --modversion hdf5` prints
before

    CC=gcc CXX=g++ FC=gfortran meson setup builddir \
      -Dwith_tests=true -Duse_anneal=enabled -Duse_hdf5=true \
      --buildtype=release
