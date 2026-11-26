# Julia 1.10 accepts --compiled-modules=yes|no. The value existing, which
# loads a depot cache and refuses to compile a new one, arrived in 1.11.
# yes on 1.10 still loads that cache when it is valid.
function compiled_modules_reuse_flag()
    if VERSION >= v"1.11"
        return "--compiled-modules=existing"
    end
    return "--compiled-modules=yes"
end
