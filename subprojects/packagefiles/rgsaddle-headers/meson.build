project('rgsaddle-headers', 'c', version: '0.1.0', license: 'MIT')

# The host loads the runtime through dlopen; this dependency provides its API.
rgsaddle_headers_dep = declare_dependency(
    include_directories: include_directories('include'),
)
meson.override_dependency('rgsaddle-headers', rgsaddle_headers_dep)
install_headers('include/rgsaddle.h')
