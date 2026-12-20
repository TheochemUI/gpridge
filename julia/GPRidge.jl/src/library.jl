# Locate libgpridge. GPRIDGE_LIBRARY names the shared library. Otherwise
# pkg-config resolves gpridge, which also honours PKG_CONFIG_PATH.

function library_path()
    if haskey(ENV, "GPRIDGE_LIBRARY")
        path = ENV["GPRIDGE_LIBRARY"]
        isfile(path) || error("GPRIDGE_LIBRARY does not name a file: $path")
        return abspath(path)
    end
    pkg = Sys.which("pkg-config")
    if pkg === nothing
        error("Set GPRIDGE_LIBRARY to libgpridge, or install pkg-config so gpridge.pc can be found.")
    end
    libdir = try
        readchomp(`$pkg --define-prefix --variable=libdir gpridge`)
    catch
        error("pkg-config could not find gpridge. Set PKG_CONFIG_PATH or GPRIDGE_LIBRARY.")
    end
    for name in ("libgpridge.so", "libgpridge.dylib", "gpridge.dll")
        path = joinpath(libdir, name)
        isfile(path) && return abspath(path)
    end
    error("gpridge libdir $(libdir) has no libgpridge shared library")
end

function pkgconfig_variable(name::AbstractString)
    pkg = Sys.which("pkg-config")
    pkg === nothing && return ""
    try
        return readchomp(`$pkg --define-prefix --variable=$name gpridge`)
    catch
        return ""
    end
end

function needed_rgpot(library::AbstractString)
    isfile(library) || return ""
    patchelf = Sys.which("patchelf")
    if patchelf !== nothing
        try
            lines = readlines(pipeline(`$patchelf --print-needed $library`, stderr=devnull))
            for line in lines
                startswith(line, "librgpot.so") && return line
            end
        catch
        end
    end
    readelf = Sys.which("readelf")
    if readelf !== nothing
        try
            text = read(pipeline(`$readelf -d $library`, stderr=devnull), String)
            matched = match(r"Shared library: \[(librgpot\.so[^\]]*)\]", text)
            matched === nothing || return matched.captures[1]
        catch
        end
    end
    return ""
end

# The installed SONAME, read from gpridge.pc or from the library itself.
function resolve_rgpot(dir::AbstractString, library::AbstractString)
    soname = pkgconfig_variable("rgpot_soname")
    if !isempty(soname)
        candidate = joinpath(dir, basename(soname))
        isfile(candidate) && return candidate
    end
    needed = needed_rgpot(library)
    if !isempty(needed)
        candidate = joinpath(dir, needed)
        isfile(candidate) && return candidate
    end
    versioned = String[]
    for name in readdir(dir)
        if occursin(r"^librgpot\.so\.[0-9]", name) && isfile(joinpath(dir, name))
            push!(versioned, name)
        end
    end
    if length(versioned) == 1
        return joinpath(dir, only(versioned))
    end
    for name in ("librgpot.so", "librgpot.dylib")
        candidate = joinpath(dir, name)
        isfile(candidate) && return candidate
    end
    return ""
end

function open_library()
    path = library_path()
    dir = dirname(path)
    # DEEPBIND makes this load prefer librgpot over a symbol the process
    # already exported on Linux. GLOBAL keeps that SONAME visible to libgpridge.
    flags = Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL
    if Sys.islinux() && isdefined(Libdl, :RTLD_DEEPBIND)
        flags |= Libdl.RTLD_DEEPBIND
    end
    # libgpridge needs librgpot from the same directory. Loading that
    # SONAME first resolves the dependency when the directory is not on the
    # loader path.
    dep = resolve_rgpot(dir, path)
    if !isempty(dep)
        Libdl.dlopen(dep, flags)
    end
    Libdl.dlopen(path, flags)
    return path
end
