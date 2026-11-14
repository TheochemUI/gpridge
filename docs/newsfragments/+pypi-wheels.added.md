Python sdists and wheels take their version from `meson.build` when they are built.
`scripts/vendor_sdist_deps.py` downloads the wraps that configure uses and vendors their Cargo crates, and the wheel build does not fetch those crates.
cibuildwheel builds manylinux x86_64 and aarch64 wheels and macOS arm64 and x86_64 wheels. Publishing to PyPI is a separate tag or manual job and stays off until the repository is public.
