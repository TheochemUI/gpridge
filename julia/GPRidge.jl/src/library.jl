# Locate libgpr_optim. GPR_OPTIM_LIBRARY names the shared library. Otherwise
# pkg-config resolves gpr_optim, which also honours PKG_CONFIG_PATH.

function library_path()
    if haskey(ENV, "GPR_OPTIM_LIBRARY")
        path = ENV["GPR_OPTIM_LIBRARY"]
        isfile(path) || error("GPR_OPTIM_LIBRARY does not name a file: $path")
        return abspath(path)
    end
    pkg = Sys.which("pkg-config")
    if pkg === nothing
        error("Set GPR_OPTIM_LIBRARY to libgpr_optim, or install pkg-config so gpr_optim.pc can be found.")
    end
    libdir = try
        readchomp(`$pkg --define-prefix --variable=libdir gpr_optim`)
    catch
        error("pkg-config could not find gpr_optim. Set PKG_CONFIG_PATH or GPR_OPTIM_LIBRARY.")
    end
    for name in ("libgpr_optim.so", "libgpr_optim.dylib", "gpr_optim.dll")
        path = joinpath(libdir, name)
        isfile(path) && return abspath(path)
    end
    error("gpr_optim libdir $(libdir) has no libgpr_optim shared library")
end

function open_library()
    path = library_path()
    dir = dirname(path)
    flags = Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL
    # libgpr_optim needs librgpot from the same directory. Loading it first
    # resolves that dependency when the directory is not on the loader path.
    for name in ("librgpot.so.6", "librgpot.so", "librgpot.dylib")
        dep = joinpath(dir, name)
        isfile(dep) && Libdl.dlopen(dep, flags)
    end
    Libdl.dlopen(path, flags)
    return path
end
