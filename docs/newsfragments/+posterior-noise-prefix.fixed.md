`scripts/posterior_noise_baker.py` falls back to the `scalapack` pixi environment of its own checkout when `CONDA_PREFIX` is unset, not to a fixed absolute path.
