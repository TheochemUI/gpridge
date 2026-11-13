Meson fetches readcon-core and readcon-db as the source archives of their pinned commits.
It checks each archive against a SHA-256 hash, as it does for toml++.
The `Cargo.lock` of each archive pins every crate by its checksum, and cargo builds with `--locked`.
The Cap'n Proto check of `c-cpp.yml` builds with `-Duse_readcon=true`.
CI therefore compiles readcon-core and runs the tests that read `.con` files.
Meson unpacks each archive into a directory named after its commit, such as `subprojects/readcon-core-<commit>/`.
