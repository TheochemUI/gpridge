Every backend now uses rgsafemath for numerical primitives and probability
functions. Meson requires the library and installs its C++ headers with
GPRidge when built from the wrap. The use_rgsafemath switch is removed.
