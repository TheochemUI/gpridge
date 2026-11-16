"""
    GPRidge

Calls the installed `libgpr_optim` C library. The solvers stay in that
library. Set `GPR_OPTIM_LIBRARY` to the shared library, or let pkg-config
find `gpr_optim` (`PKG_CONFIG_PATH`). `libgpr_optim` also needs `librgpot`
from the same directory; this module loads that dependency itself.

A failed library call throws [`GPRidgeError`](@ref). `message` is the C
`gpr_last_error_message()`.
"""
module GPRidge

using Libdl

# Full path of libgpr_optim. ccall looks the library up by this path.
const lib = Ref("")
const oracle_c = Ref{Ptr{Cvoid}}(C_NULL)
const force_c = Ref{Ptr{Cvoid}}(C_NULL)

include("types.jl")
include("library.jl")
include("capi.jl")

export version, abi_check, last_error_message, status_name, backend_name, linalg_mode,
       GPRidgeError, Atoms, Model,
       atoms_simple, atoms_create, atoms_n_moving, atoms_n_pairtypes,
       model_create, model_init, model_train, model_predict, model_predict_variance,
       model_n_observations, model_lengthscales, model_magn_sigma2,
       muller_brown, lennard_jones,
       neb_search, neb_search_local, neb_search_periodic, dimer_search,
       GPR_MODEL_GP, GPR_MODEL_TP,
       NEB_STANDARD, NEB_AIE, NEB_OIE, NEB_GP_AIE, NEB_GP_OIE, NEB_GP_LOCAL,
       NORM_L2, NORM_LINF, NORM_MAX_ATOM

function __init__()
    check_layout()
    oracle_c[] = @cfunction(oracle_trampoline, Cvoid,
                            (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    force_c[] = @cfunction(force_trampoline, Cvoid,
                           (Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble},
                            Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    lib[] = open_library()
    abi_check()
    return nothing
end

end
