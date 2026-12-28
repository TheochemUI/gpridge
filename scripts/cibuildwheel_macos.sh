#!/bin/bash
# OpenBLAS, libomp, zstd, capnp, gfortran, and libclang for macOS wheels, plus
# the pinned Rust toolchain and cbindgen 0.29.4.
#
# Both arm64 (macos-15, Homebrew bottles) and x86_64 (macos-15-intel,
# conda-forge binaries via micromamba to avoid multi-hour Homebrew source
# builds) stage openblas, libomp, and zstd into $HOME/.local/macos-deps so
# pyproject.toml uses one uniform prefix without exposing unrelated libraries
# (such as conda libc++) to Apple Clang.
#
# The cargo wrapper runs in the crate directory and uses the sdist's
# subprojects/cargo-home, so the fetch does not touch the network.
#
# rgdesc builds rgconf with feature capnp-wire, so its build script runs the
# capnp compiler even though wheel setup in pyproject.toml passes
# -Duse_capnp=false. cibuildwheel test-requires installs pycapnp from pip.
set -euo pipefail

# Probe order for bindgen's libclang.dylib:
#   1. Xcode default toolchain under `xcode-select -p`
#   2. That developer directory's usr/lib (Command Line Tools layout)
#   3. /Library/Developer/CommandLineTools/usr/lib (LIBCLANG_CLT_LIB overrides
#      this absolute path so tests can point at a fake tree)
#   4. An already-installed Homebrew llvm keg
# Homebrew llvm is installed only when none of those exist. The chosen
# directory is staged at $HOME/.local/libclang. before-all exports do not
# reach the cibuildwheel build shell; pyproject.toml sets LIBCLANG_PATH to
# that stable path for both macos-15 (arm64) and macos-15-intel (x86_64).

discover_libclang_dir() {
  local dev="" candidate="" clt_lib
  clt_lib="${LIBCLANG_CLT_LIB:-/Library/Developer/CommandLineTools/usr/lib}"
  if command -v xcode-select >/dev/null 2>&1; then
    dev="$(xcode-select -p 2>/dev/null || true)"
  fi
  if [[ -n "$dev" ]]; then
    candidate="${dev}/Toolchains/XcodeDefault.xctoolchain/usr/lib"
    if [[ -e "${candidate}/libclang.dylib" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    candidate="${dev}/usr/lib"
    if [[ -e "${candidate}/libclang.dylib" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  fi
  if [[ -e "${clt_lib}/libclang.dylib" ]]; then
    printf '%s\n' "$clt_lib"
    return 0
  fi
  if command -v brew >/dev/null 2>&1 && brew list --versions llvm >/dev/null 2>&1; then
    candidate="$(brew --prefix llvm)/lib"
    if [[ -e "${candidate}/libclang.dylib" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  fi
  return 1
}

stage_libclang_dir() {
  local src_dir="$1"
  local dest="${HOME}/.local/libclang"
  if [[ ! -e "${src_dir}/libclang.dylib" ]]; then
    printf 'libclang.dylib not found in %s\n' "$src_dir" >&2
    return 1
  fi
  mkdir -p "${HOME}/.local"
  rm -rf "$dest"
  ln -s "$src_dir" "$dest"
  if [[ ! -e "${dest}/libclang.dylib" ]]; then
    printf 'failed to stage libclang.dylib at %s\n' "$dest" >&2
    return 1
  fi
}

ensure_homebrew_locks() {
  local prefix
  prefix="$(brew --prefix)"
  mkdir -p "${prefix}/var/homebrew/locks"
}

# One formula per invocation. Skip anything already installed so Homebrew does
# not upgrade preinstalled dependencies.
brew_install_if_missing() {
  local pkg
  for pkg in "$@"; do
    if brew list --versions "$pkg" >/dev/null 2>&1; then
      printf '==> %s already installed; not upgrading\n' "$pkg"
      continue
    fi
    printf '==> brew install %s\n' "$pkg"
    local attempt
    for attempt in 1 2 3 4; do
      if brew install "$pkg"; then
        break
      fi
      printf 'brew install %s failed on attempt %s\n' "$pkg" "$attempt" >&2
      sleep $((attempt * 5))
    done
    brew list --versions "$pkg" >/dev/null
  done
}

stage_globs() {
  local dest="$1"
  shift
  local item
  for item in "$@"; do
    [[ -e "$item" || -L "$item" ]] || continue
    ln -sf "$item" "${dest}/$(basename "$item")"
  done
}

prepare_macos_deps_arm64() {
  local stage_prefix="$1"
  ensure_homebrew_locks
  brew_install_if_missing openblas libomp zstd capnp

  local pkg keg
  shopt -s nullglob
  for pkg in openblas libomp zstd; do
    keg="$(brew --prefix "$pkg")"
    stage_globs "${stage_prefix}/include" "${keg}/include/"*
    stage_globs "${stage_prefix}/lib" "${keg}/lib/"*.dylib "${keg}/lib/"*.a
  done
  shopt -u nullglob
  ln -sf "$(brew --prefix openblas)/lib/pkgconfig/openblas.pc" \
    "${stage_prefix}/lib/pkgconfig/openblas.pc"
  ln -sf "$(brew --prefix zstd)/lib/pkgconfig/libzstd.pc" \
    "${stage_prefix}/lib/pkgconfig/libzstd.pc"
}

prepare_macos_deps_x86_64() {
  local stage_prefix="$1"
  local conda_prefix="${HOME}/.local/conda-macos-deps"
  local mamba_dir="${HOME}/.local/micromamba"
  local mamba_bin="${mamba_dir}/micromamba"

  mkdir -p "$mamba_dir" "${HOME}/.local/bin"
  if [[ ! -x "$mamba_bin" ]]; then
    printf '==> downloading micromamba for osx-64\n'
    local attempt mamba_ok=0
    for attempt in 1 2 3 4; do
      if curl --proto '=https' --tlsv1.2 --retry 5 --retry-delay 5 -fsSL \
          "https://micro.mamba.pm/api/micromamba/osx-64/latest" \
          | tar -xj -C "$mamba_dir" --strip-components=1 bin/micromamba; then
        mamba_ok=1
        break
      fi
      printf 'micromamba download failed on attempt %s\n' "$attempt" >&2
      sleep $((attempt * 5))
    done
    [[ "$mamba_ok" == 1 && -x "$mamba_bin" ]]
  fi
  "$mamba_bin" --version

  # Install into a private conda prefix (never added to PATH, CPPFLAGS, or
  # LDFLAGS) so conda-forge libc++ and clang never shadow Apple Xcode.
  # Pin openblas pthreads so openblas.pc omits bare -fopenmp (which Apple Clang
  # rejects); OpenMP comes from llvm-openmp instead.
  printf '==> installing conda-forge osx-64 build deps into %s\n' "$conda_prefix"
  local attempt create_ok=0
  for attempt in 1 2 3 4; do
    rm -rf "$conda_prefix"
    if "$mamba_bin" create -y -p "$conda_prefix" \
        -c conda-forge --override-channels --no-rc \
        'openblas=*=*pthreads*' llvm-openmp zstd capnproto gfortran_osx-64; then
      create_ok=1
      break
    fi
    printf 'micromamba create failed on attempt %s\n' "$attempt" >&2
    sleep $((attempt * 5))
  done
  [[ "$create_ok" == 1 ]]

  # Remove unversioned link-time libc++ / libc++abi symlinks and static
  # archives from the private conda prefix while keeping versioned
  # libc++.1*.dylib intact for capnp and gfortran's ld64 at runtime. Even if a
  # subproject link adds -L$conda_prefix/lib (e.g. via gfortran
  # --print-search-dirs), Apple Clang's -lc++ will still resolve to the macOS
  # SDK /usr/lib/libc++.tbd (/usr/lib/libc++.1.dylib) rather than conda's
  # libc++.dylib or libc++.a.
  rm -f \
    "${conda_prefix}/lib/libc++.dylib" \
    "${conda_prefix}/lib/libc++.tbd" \
    "${conda_prefix}/lib/libc++.a" \
    "${conda_prefix}/lib/libc++experimental.a" \
    "${conda_prefix}/lib/libc++abi.dylib" \
    "${conda_prefix}/lib/libc++abi.tbd" \
    "${conda_prefix}/lib/libc++abi.a"

  shopt -s nullglob
  stage_globs "${stage_prefix}/include" \
    "${conda_prefix}/include/"omp*.h \
    "${conda_prefix}/include/"zstd*.h \
    "${conda_prefix}/include/zdict.h" \
    "${conda_prefix}/include/"cblas*.h \
    "${conda_prefix}/include/"f77blas*.h \
    "${conda_prefix}/include/"lapack*.h \
    "${conda_prefix}/include/"openblas*.h

  stage_globs "${stage_prefix}/lib" \
    "${conda_prefix}/lib/"libomp*.dylib \
    "${conda_prefix}/lib/"libzstd*.dylib \
    "${conda_prefix}/lib/"libopenblas*.dylib \
    "${conda_prefix}/lib/"libgfortran*.dylib \
    "${conda_prefix}/lib/"libquadmath*.dylib \
    "${conda_prefix}/lib/"libgcc_s*.dylib
  shopt -u nullglob

  local pc
  for pc in openblas.pc libzstd.pc; do
    if [[ ! -f "${conda_prefix}/lib/pkgconfig/${pc}" ]]; then
      printf 'missing pkg-config file: %s/lib/pkgconfig/%s\n' "$conda_prefix" "$pc" >&2
      return 1
    fi
    sed "s|${conda_prefix}|${stage_prefix}|g" \
      "${conda_prefix}/lib/pkgconfig/${pc}" \
      > "${stage_prefix}/lib/pkgconfig/${pc}"
  done

  if [[ ! -x "${conda_prefix}/bin/capnp" ]]; then
    printf 'capnp binary not found in %s/bin\n' "$conda_prefix" >&2
    return 1
  fi
  cat > "${HOME}/.local/bin/capnp" << EOF
#!/bin/sh
exec "${conda_prefix}/bin/capnp" "\$@"
EOF
  chmod 755 "${HOME}/.local/bin/capnp"
  if [[ -x "${conda_prefix}/bin/capnpc" ]]; then
    cat > "${HOME}/.local/bin/capnpc" << EOF
#!/bin/sh
exec "${conda_prefix}/bin/capnpc" "\$@"
EOF
    chmod 755 "${HOME}/.local/bin/capnpc"
  fi
  # Copy only Cap'n Proto .capnp schema files beside $HOME/.local/bin/capnp so
  # `capnp compile -I "$(dirname "$(command -v capnp)")/../include"` resolves
  # `/capnp/c++.capnp` without exposing conda C/C++ headers in CPPFLAGS.
  if [[ ! -f "${conda_prefix}/include/capnp/c++.capnp" ]]; then
    printf 'capnp schema include not found in %s/include/capnp\n' "$conda_prefix" >&2
    return 1
  fi
  local capnp_schema capnp_rel
  rm -rf "${HOME}/.local/include/capnp"
  mkdir -p "${HOME}/.local/include/capnp"
  while IFS= read -r capnp_schema; do
    capnp_rel="${capnp_schema#"${conda_prefix}/include/capnp/"}"
    mkdir -p "${HOME}/.local/include/capnp/$(dirname "$capnp_rel")"
    cp -L "$capnp_schema" "${HOME}/.local/include/capnp/${capnp_rel}"
  done < <(find -L "${conda_prefix}/include/capnp" -type f -name '*.capnp')

  local gfortran_bin="" candidate
  shopt -s nullglob
  for candidate in "${conda_prefix}/bin/"*-gfortran "${conda_prefix}/bin/gfortran"; do
    if [[ -x "$candidate" ]]; then
      gfortran_bin="$candidate"
      break
    fi
  done
  shopt -u nullglob
  if [[ -z "$gfortran_bin" ]]; then
    printf 'gfortran binary not found in %s/bin\n' "$conda_prefix" >&2
    return 1
  fi
  cat > "${HOME}/.local/bin/gfortran" << EOF
#!/bin/sh
export SDKROOT="\${SDKROOT:-\$(xcrun --show-sdk-path)}"
export CONDA_BUILD_SYSROOT="\${CONDA_BUILD_SYSROOT:-\${SDKROOT}}"
export PATH="${conda_prefix}/bin:\${PATH}"
exec "${gfortran_bin}" "\$@"
EOF
  chmod 755 "${HOME}/.local/bin/gfortran"
}

verify_macos_deps() {
  local stage_prefix="$1"
  local pc_path="${stage_prefix}/lib/pkgconfig"
  local ob_cflags ob_libs zstd_cflags zstd_libs

  if [[ -e "${stage_prefix}/lib/libc++.dylib" || -e "${stage_prefix}/lib/libc++.1.dylib" ]]; then
    printf 'unexpected libc++ staged in %s/lib\n' "$stage_prefix" >&2
    return 1
  fi

  ob_cflags="$(PKG_CONFIG_PATH="$pc_path" pkg-config --cflags openblas)"
  ob_libs="$(PKG_CONFIG_PATH="$pc_path" pkg-config --libs openblas)"
  zstd_cflags="$(PKG_CONFIG_PATH="$pc_path" pkg-config --cflags libzstd)"
  zstd_libs="$(PKG_CONFIG_PATH="$pc_path" pkg-config --libs libzstd)"
  printf '==> openblas pkg-config: %s %s\n' "$ob_cflags" "$ob_libs"
  printf '==> libzstd pkg-config: %s %s\n' "$zstd_cflags" "$zstd_libs"

  local ob_cflags_no_xpp
  ob_cflags_no_xpp="$(printf '%s' "$ob_cflags" | sed -E 's/-Xpreprocessor[[:space:]]+-fopenmp//g')"
  if [[ "$ob_cflags_no_xpp" == *-fopenmp* ]]; then
    printf 'openblas.pc cflags contain bare -fopenmp: %s\n' "$ob_cflags" >&2
    return 1
  fi
  if [[ "$ob_cflags $ob_libs $zstd_cflags $zstd_libs" == *conda-macos-deps* ]]; then
    printf 'pkg-config leaked private conda prefix\n' >&2
    return 1
  fi

  local dylib dep dep_name
  shopt -s nullglob
  for dylib in "${stage_prefix}/lib/"*.dylib; do
    while IFS= read -r dep; do
      dep_name="${dep#@rpath/}"
      if [[ ! -e "${stage_prefix}/lib/${dep_name}" ]]; then
        printf 'missing staged @rpath dependency %s required by %s\n' "$dep_name" "$dylib" >&2
        return 1
      fi
    done < <(otool -L "$dylib" | tail -n +2 | awk '{print $1}' | grep '^@rpath/' || true)
  done
  shopt -u nullglob

  local test_path="${HOME}/.local/bin:${PATH}"
  PATH="$test_path" capnp --version

  local gf_lib qm_lib
  gf_lib="$(PATH="$test_path" gfortran -print-file-name=libgfortran.dylib)"
  if [[ ! -e "$gf_lib" ]]; then
    printf 'gfortran runtime library not found: %s\n' "$gf_lib" >&2
    return 1
  fi
  if [[ "$(uname -m)" == "x86_64" ]]; then
    qm_lib="$(PATH="$test_path" gfortran -print-file-name=libquadmath.dylib)"
    if [[ ! -e "$qm_lib" ]]; then
      printf 'gfortran quadmath runtime library not found: %s\n' "$qm_lib" >&2
      return 1
    fi
  fi

  local tmpdir smoke_rc=0
  tmpdir="$(mktemp -d)"

  set +e
  (
    set -euo pipefail
    capnp_bin="$(PATH="$test_path" command -v capnp)"
    capnp_inc="$(dirname "$capnp_bin")/../include"
    if [[ ! -f "${capnp_inc}/capnp/c++.capnp" ]]; then
      printf 'capnp schema include not found at %s/capnp/c++.capnp\n' "$capnp_inc" >&2
      exit 1
    fi
    cat > "${tmpdir}/smoke.capnp" << 'EOF'
@0xbd93d6865d97f6c6;
using Cxx = import "/capnp/c++.capnp";
$Cxx.namespace("smoke");
struct Ping {
  value @0 :Float64;
}
EOF
    PATH="$test_path" capnp compile -I "$capnp_inc" -o- "${tmpdir}/smoke.capnp" >/dev/null

    cat > "${tmpdir}/hello.f90" << 'EOF'
program hello
  implicit none
  print *, "ok"
end program hello
EOF
    PATH="$test_path" gfortran "${tmpdir}/hello.f90" \
      -L"${stage_prefix}/lib" -Wl,-rpath,"${stage_prefix}/lib" \
      -o "${tmpdir}/hello"
    "${tmpdir}/hello" >/dev/null

    cat > "${tmpdir}/smoke_f.f90" << 'EOF'
function smoke_scale(x) bind(C, name="smoke_scale") result(y)
  use iso_c_binding, only: c_double
  implicit none
  real(c_double), value :: x
  real(c_double) :: y
  y = 2.0_c_double * x
end function smoke_scale
EOF
    PATH="$test_path" gfortran -c -J"${tmpdir}" "${tmpdir}/smoke_f.f90" -o "${tmpdir}/smoke_f.o"

    gf_libs_raw="$(PATH="$test_path" gfortran --print-search-dirs | awk '/^libraries: =/{sub(/^libraries: =/, ""); print}')"
    gf_lflags=()
    IFS=':' read -r -a gf_dirs <<< "$gf_libs_raw"
    for dir in ${gf_dirs[@]+"${gf_dirs[@]}"}; do
      if [[ -n "$dir" && -d "$dir" ]]; then
        gf_lflags+=("-L${dir}")
      fi
    done

    cat > "${tmpdir}/smoke.cpp" << 'EOF'
#include <cblas.h>
#include <omp.h>
#include <string>
extern "C" double smoke_scale(double x);
int main() {
  double a[2] = {1.0, 2.0};
  double b[2] = {3.0, 4.0};
  double d = smoke_scale(cblas_ddot(2, a, 1, b, 1));
  std::string s = "ok";
  int t = omp_get_max_threads();
  return (d == 22.0 && !s.empty() && t >= 1) ? 0 : 1;
}
EOF
    # Simulate a mixed C++/Fortran link with gfortran's search dirs on the
    # command line so any exposed conda libc++ (.dylib, .tbd, or .a) fails here
    # rather than at delocate-wheel.
    # shellcheck disable=SC2086
    c++ -std=c++20 "${tmpdir}/smoke.cpp" "${tmpdir}/smoke_f.o" \
      -I"${stage_prefix}/include" -Xpreprocessor -fopenmp \
      $ob_cflags $ob_libs \
      -L"${stage_prefix}/lib" -Wl,-rpath,"${stage_prefix}/lib" -lomp \
      ${gf_lflags[@]+"${gf_lflags[@]}"} -lgfortran \
      -o "${tmpdir}/smoke"
    "${tmpdir}/smoke"

    smoke_libs="$(otool -L "${tmpdir}/smoke")"
    if [[ "$smoke_libs" != *"/usr/lib/libc++.1.dylib"* || "$smoke_libs" == *"@rpath/libc++"* || "$smoke_libs" == *"conda-macos-deps"* ]]; then
      printf 'unexpected C++ linkage in macOS smoke check:\n%s\n' "$smoke_libs" >&2
      exit 1
    fi
  )
  smoke_rc=$?
  set -e
  rm -rf "$tmpdir"
  if [[ "$smoke_rc" -ne 0 ]]; then
    return "$smoke_rc"
  fi
  printf '==> macOS staged deps verified (%s)\n' "$(uname -m)"
}

prepare_macos_deps() {
  local stage_prefix="${HOME}/.local/macos-deps"
  local arch
  arch="$(uname -m)"
  rm -rf "$stage_prefix"
  mkdir -p "${stage_prefix}/include" "${stage_prefix}/lib/pkgconfig"

  case "$arch" in
    arm64)
      prepare_macos_deps_arm64 "$stage_prefix"
      ;;
    x86_64)
      prepare_macos_deps_x86_64 "$stage_prefix"
      ;;
    *)
      printf 'unsupported macOS architecture: %s\n' "$arch" >&2
      return 1
      ;;
  esac

  verify_macos_deps "$stage_prefix"
}

prepare_macos_libclang() {
  local libclang_dir
  if ! libclang_dir="$(discover_libclang_dir)"; then
    printf '==> no libclang.dylib from Xcode, CLT, or Homebrew llvm; installing llvm\n'
    ensure_homebrew_locks
    brew_install_if_missing llvm
    libclang_dir="$(brew --prefix llvm)/lib"
  else
    printf '==> using libclang.dylib from %s\n' "$libclang_dir"
  fi
  stage_libclang_dir "$libclang_dir"
  export LIBCLANG_PATH="${HOME}/.local/libclang"
  printf '==> LIBCLANG_PATH=%s\n' "$LIBCLANG_PATH"
}

main() {
  # Avoid source-rebuilding preinstalled Tier-3 formulas and lockfile races
  # when installing build prerequisites.
  export HOMEBREW_NO_AUTO_UPDATE=1
  export HOMEBREW_NO_INSTALL_UPGRADE=1
  export HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1

  prepare_macos_deps
  prepare_macos_libclang

  local attempt rustup_ok=0 rust_version
  rust_version=$(<"$(dirname "${BASH_SOURCE[0]}")/rust-version")
  for attempt in 1 2 3 4; do
    if curl --proto '=https' --tlsv1.2 --retry 5 --retry-delay 5 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain "$rust_version" --profile minimal; then
      rustup_ok=1
      break
    fi
    sleep $((attempt * 5))
  done
  [[ "$rustup_ok" == 1 ]]

  install -d "${HOME}/.local/bin"
  cat > "${HOME}/.local/bin/cargo" << EOF
#!/bin/sh
export PATH="\${HOME}/.cargo/bin:\${PATH}"
manifest=""
prev=""
for arg in "\$@"; do
    if [ "\$prev" = "--manifest-path" ]; then
        manifest=\$arg
    fi
    case "\$arg" in
        --manifest-path=*) manifest=\${arg#--manifest-path=} ;;
    esac
    prev=\$arg
done
if [ -n "\$manifest" ]; then
    cd "\$(dirname "\$manifest")" || exit 1
    root=\$(pwd)
    while [ "\$root" != "/" ]; do
        if [ -d "\$root/subprojects/cargo-home" ]; then
            export CARGO_HOME="\$root/subprojects/cargo-home"
            break
        fi
        root=\$(dirname "\$root")
    done
fi
export CARGO_HOME="\${CARGO_HOME:-\${HOME}/.cargo}"
exec "\${HOME}/.cargo/bin/cargo" "\$@"
EOF
  chmod 755 "${HOME}/.local/bin/cargo"
  export PATH="${HOME}/.cargo/bin:${PATH}"
  # anneal's meson file requires cbindgen >= 0.29 at configure time.
  CARGO_NET_OFFLINE=false cargo install cbindgen --locked --version 0.29.4
  cargo --version
  rustc --version
  cbindgen --version
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
