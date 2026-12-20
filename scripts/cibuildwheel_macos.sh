#!/bin/bash
# OpenBLAS, libomp and libclang for the macOS wheel, and rustc 1.89.
# The cargo wrapper runs in the crate directory and uses the sdist's
# subprojects/cargo-home, so the fetch does not touch the network.
#
# Cap'n Proto is not installed. Wheel setup in pyproject.toml passes
# -Duse_capnp=false, so the build does not use the capnp compiler or library.
# cibuildwheel test-requires installs the pycapnp Python package from pip;
# that package does not need the Homebrew capnp formula.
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
# not upgrade preinstalled dependencies (the macos-15-intel failure mode).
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

prepare_macos_libclang() {
  local libclang_dir
  ensure_homebrew_locks
  brew_install_if_missing openblas libomp zstd
  if ! libclang_dir="$(discover_libclang_dir)"; then
    printf '==> no libclang.dylib from Xcode, CLT, or Homebrew llvm; installing llvm\n'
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
  # Avoid source-rebuilding preinstalled Tier-3 formulas (e.g. openssl/llvm on
  # macos-15-intel) and lockfile races when installing build prerequisites.
  export HOMEBREW_NO_AUTO_UPDATE=1
  export HOMEBREW_NO_INSTALL_UPGRADE=1
  export HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1

  prepare_macos_libclang

  local attempt rustup_ok=0
  for attempt in 1 2 3 4; do
    if curl --proto '=https' --tlsv1.2 --retry 5 --retry-delay 5 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain 1.89.0 --profile minimal; then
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
