The source-distribution install jobs pass `--no-config` to `uv pip install`, so the checkout's `no-build-isolation-package` setting no longer leaves the clean environment without `meson-python`.
