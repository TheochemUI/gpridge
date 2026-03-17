project('gpulite', 'cpp',
    version: '1.0.3',
    default_options: ['cpp_std=c++17'],
)

# gpulite is header-only: single header gpulite/gpulite.hpp
# Needs threads (pthread) and dl (dlopen) at link time
thread_dep = dependency('threads')
dl_dep = meson.get_compiler('cpp').find_library('dl', required: false)

gpulite_dep = declare_dependency(
    include_directories: include_directories('.'),
    dependencies: [thread_dep, dl_dep],
)
