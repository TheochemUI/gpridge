project('gpulite', 'cpp',
    version: '1.1.1',
    default_options: ['cpp_std=c++17'],
)

# gpulite is header-only: single header gpulite/gpulite.hpp
# Needs threads (pthread) and dl (dlopen) at link time.
# Use -ldl rather than find_library('dl'): a pixi gcc resolves
# /usr/lib/libdl.so and Meson then records /usr/lib in DT_RPATH.
thread_dep = dependency('threads')
cpp = meson.get_compiler('cpp')
if cpp.has_link_argument('-ldl')
    dl_dep = declare_dependency(link_args: ['-ldl'])
else
    dl_dep = cpp.find_library('dl', required: false)
endif

gpulite_dep = declare_dependency(
    include_directories: include_directories('.'),
    dependencies: [thread_dep, dl_dep],
)
