The project version comes from the `version` line of `project()` in `meson.build`.
`scripts/check_version_sot.py --write` copies it into `pixi.toml`, `towncrier.toml`, `CMakeLists.txt` and the Doxygen project number.
Python packages read the version dynamically through meson-python.
A new CI job fails when one of these copies, the `CITATION.cff` version or the `.zenodo.json` version disagrees with `meson.build`, or when another file carries a copy of the version.
