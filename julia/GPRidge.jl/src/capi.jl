const GPR_C_ABI_MAJOR = 1
const GPR_C_ABI_MINOR = 17

# Expert merge rules and KOH kernel families (ABI 1.15)
const GPR_EXPERT_POE = Cint(0)
const GPR_EXPERT_GPOE = Cint(1)
const GPR_EXPERT_BCM = Cint(2)
const GPR_EXPERT_RBCM = Cint(3)
const GPR_KOH_KERNEL_SE = Cint(0)
const GPR_KOH_KERNEL_MATERN52 = Cint(1)

# Status codes
const GPR_SUCCESS = Cint(0)
const GPR_ERR_NULL_HANDLE = Cint(-1)
const GPR_ERR_INVALID_ARG = Cint(-2)
const GPR_ERR_NOT_TRAINED = Cint(-3)
const GPR_ERR_ALLOC = Cint(-4)
const GPR_ERR_CHOLESKY = Cint(-5)
const GPR_ERR_OPTIMIZER = Cint(-6)
const GPR_ERR_NOT_CONVERGED = Cint(-7)
const GPR_ERR_SIZE_LIMIT = Cint(-8)
const GPR_ERR_ORACLE = Cint(-9)
const GPR_ERR_UNSUPPORTED = Cint(-10)
const GPR_ERR_ABI = Cint(-11)
const GPR_ERR_INTERNAL = Cint(-99)

# Model types (gpr_model_type_t)
const GPR_MODEL_GP = Cint(0)
const GPR_MODEL_TP = Cint(1)

# Bayesian quadrature kernels and hyperparameter treatments (ABI 1.17)
const GPR_BQ_KERNEL_SE = Cint(0)
const GPR_BQ_KERNEL_MATERN32_PRODUCT = Cint(1)
const GPR_BQ_KERNEL_MATERN52_PRODUCT = Cint(2)
const GPR_BQ_KERNEL_MATERN32_ISOTROPIC = Cint(3)
const GPR_BQ_KERNEL_MATERN52_ISOTROPIC = Cint(4)
const GPR_BQ_HYPER_FIXED = Cint(0)
const GPR_BQ_HYPER_ML = Cint(1)
const GPR_BQ_HYPER_MAP = Cint(2)
const GPR_BQ_HYPER_TP_MARGINAL = Cint(3)
const GPR_BQ_HYPER_MARGINALIZED = Cint(4)
const GPR_BQ_MEASURE_LEBESGUE_BOX = Cint(0)
const GPR_BQ_MEASURE_UNIFORM_BOX = Cint(1)
const GPR_BQ_MEASURE_GAUSSIAN = Cint(2)
const GPR_BQ_BASIS_FOLLOW_CONFIG = Cint(-1)
const GPR_BQ_BASIS_NONE = Cint(0)
const GPR_BQ_BASIS_CONSTANT = Cint(1)
const GPR_BQ_BASIS_AFFINE = Cint(2)

# Optimization algorithms (gpr_optim_alg_t)
const GPR_OPT_SCG = Cint(0)
const GPR_OPT_FACTORIZED = Cint(2)

# NEB modes (gpr_neb_mode_t)
const NEB_STANDARD = Cint(0)
const NEB_AIE = Cint(1)
const NEB_OIE = Cint(2)
const NEB_GP_AIE = Cint(3)
const NEB_GP_OIE = Cint(4)
const NEB_GP_LOCAL = Cint(5)
const GPR_NEB_STANDARD = NEB_STANDARD
const GPR_NEB_AIE = NEB_AIE
const GPR_NEB_OIE = NEB_OIE
const GPR_NEB_GP_AIE = NEB_GP_AIE
const GPR_NEB_GP_OIE = NEB_GP_OIE
const GPR_NEB_GP_LOCAL = NEB_GP_LOCAL

# Acquisition strategies (gpr_acquisition_t)
const GPR_ACQ_MAX_VARIANCE = Cint(0)
const GPR_ACQ_MAX_FORCE = Cint(1)
const GPR_ACQ_UCB = Cint(2)
const GPR_ACQ_THOMPSON = Cint(3)
const GPR_ACQ_IMSPE = Cint(4)
const GPR_ACQ_EI = Cint(5)
const GPR_ACQ_PRIORITY_CASCADE = Cint(6)
const GPR_ACQ_TPE = Cint(7)
const GPR_ACQ_PSBAX = Cint(8)

# Convergence norms (gpr_conv_norm_t)
const NORM_L2 = Cint(0)
const NORM_LINF = Cint(1)
const NORM_MAX_ATOM = Cint(2)
const GPR_NORM_L2 = NORM_L2
const GPR_NORM_LINF = NORM_LINF
const GPR_NORM_MAX_ATOM = NORM_MAX_ATOM

# Distance metrics (gpr_distance_metric_t)
const GPR_DIST_MAX_1D_LOG = Cint(0)
const GPR_DIST_RMSD = Cint(1)
const GPR_DIST_EMD = Cint(2)

# Uncertainty modes (gpr_uncertainty_mode_t)
const GPR_UQ_MAP = Cint(0)
const GPR_UQ_BMA = Cint(1)
const GPR_UQ_LAPLACE = Cint(2)
const GPR_UQ_EB = Cint(3)
const GPR_UQ_SVGD = Cint(4)
const GPR_UQ_LAPLACE_SLICE = Cint(5)

# Hyperparameter mode / objective
const GPR_HOPT_SCG = Cint(0)
const GPR_HOPT_INLA = Cint(1)
const GPR_HOBJ_NLML = Cint(0)
const GPR_HOBJ_LOO = Cint(1)

# Periodic band initial path (gpr_periodic_band_initial_t)
const GPR_PERIODIC_BAND_LINEAR = Cint(0)
const GPR_PERIODIC_BAND_IDPP = Cint(1)
const GPR_PERIODIC_BAND_SIDPP = Cint(2)

# Dimer stop reasons (gpr_dimer_stop_t)
const GPR_DIMER_STOP_UNSPECIFIED = Cint(0)
const GPR_DIMER_STOP_FORCE_CONVERGED = Cint(1)
const GPR_DIMER_STOP_MEASURED_NON_DESCENT = Cint(2)
const GPR_DIMER_STOP_DEGENERATE_PROBE = Cint(3)
const GPR_DIMER_STOP_UNINFORMATIVE_ROTATION = Cint(4)
const GPR_DIMER_STOP_ALIGNMENT_LOSS = Cint(5)
const GPR_DIMER_STOP_ITERATION_BUDGET = Cint(6)
const GPR_DIMER_STOP_INTERATOMIC_COLLAPSE = Cint(7)
const GPR_DIMER_STOP_INVALID_ATOMS = Cint(8)
const GPR_DIMER_STOP_ORACLE_BUDGET = Cint(9)
const GPR_DIMER_STOP_INVALID_PARAMETERS = Cint(10)
const GPR_DIMER_STOP_MEASURED_INDEX_ZERO = Cint(11)
const GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP = Cint(12)

# NEB convergence status (gpr_neb_status_t)
const GPR_NEB_NOT_CONVERGED = Cint(0)
const GPR_NEB_FORCE_TOLERANCE = Cint(1)
const GPR_NEB_MODEL_NOISE_FLOOR = Cint(2)

const DIMER_STOP_NAMES = (
    "unspecified",
    "force_converged",
    "measured_non_descent",
    "degenerate_probe",
    "uninformative_rotation",
    "alignment_loss",
    "iteration_budget",
    "interatomic_collapse",
    "invalid_atoms",
    "oracle_budget",
    "invalid_parameters",
    "measured_index_zero",
    "uncertified_force_stop",
)

"""A failed `libgpr_optim` call. `message` is `gpr_last_error_message()`."""
struct GPRidgeError <: Exception
    status::Cint
    status_name::String
    message::String
end

function Base.showerror(io::IO, err::GPRidgeError)
    print(io, err.status_name, ": ", err.message)
end

function throw_status(status::Integer)
    message = unsafe_string(ccall((:gpr_last_error_message, lib[]), Ptr{Cchar}, ()))
    name = unsafe_string(ccall((:gpr_status_name, lib[]), Ptr{Cchar}, (Cint,), Cint(status)))
    throw(GPRidgeError(Cint(status), name, message))
end

function check(status::Integer)
    Int(status) == 0 || throw_status(status)
    return nothing
end

function check_ptr(ptr::Ptr)
    ptr == C_NULL || return ptr
    throw_status(ccall((:gpr_last_status, lib[]), Cint, ()))
end

"""The `libgpr_optim` version string."""
version() = unsafe_string(ccall((:gpr_version, lib[]), Ptr{Cchar}, ()))

"""Raise `GPRidgeError` unless the loaded library implements this ABI."""
function abi_check()
    status = ccall((:gpr_abi_check, lib[]), Cint, (Cint, Cint),
                   Cint(GPR_C_ABI_MAJOR), Cint(GPR_C_ABI_MINOR))
    check(status)
    return nothing
end

last_error_message() = unsafe_string(ccall((:gpr_last_error_message, lib[]), Ptr{Cchar}, ()))

last_error() = unsafe_string(ccall((:gpr_last_error, lib[]), Ptr{Cchar}, ()))

function last_error_copy(capacity::Integer)
    cap = Csize_t(max(0, Int(capacity)))
    if cap == 0
        len = ccall((:gpr_last_error_copy, lib[]), Csize_t, (Ptr{Cchar}, Csize_t), C_NULL, 0)
        return (Int(len), "")
    end
    buf = Vector{UInt8}(undef, Int(cap))
    len = ccall((:gpr_last_error_copy, lib[]), Csize_t, (Ptr{UInt8}, Csize_t), buf, cap)
    nul = findfirst(==(0x00), buf)
    text = nul === nothing ? String(buf) : String(buf[1:(nul - 1)])
    return (Int(len), text)
end

last_status() = Int(ccall((:gpr_last_status, lib[]), Cint, ()))

prior_evaluations() =
    Int(ccall((:gpr_prior_evaluations, lib), Clong, ()))

function version_components()
    maj = Ref{Cint}(0)
    min = Ref{Cint}(0)
    pat = Ref{Cint}(0)
    ccall((:gpr_version_components, lib[]), Cvoid, (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}), maj, min, pat)
    return (Int(maj[]), Int(min[]), Int(pat[]))
end

function abi_version()
    maj = Ref{Cint}(0)
    min = Ref{Cint}(0)
    ccall((:gpr_abi_version, lib[]), Cvoid, (Ptr{Cint}, Ptr{Cint}), maj, min)
    return (Int(maj[]), Int(min[]))
end

status_name(status::Integer) =
    unsafe_string(ccall((:gpr_status_name, lib[]), Ptr{Cchar}, (Cint,), Cint(status)))

backend_name() = unsafe_string(ccall((:gpr_backend_name, lib[]), Ptr{Cchar}, ()))

backend_requires_mpi() = ccall((:gpr_backend_requires_mpi, lib[]), Cint, ()) != 0

mpi_initialized() = ccall((:gpr_mpi_initialized, lib[]), Cint, ()) != 0

mpi_world_rank() = Int(ccall((:gpr_mpi_world_rank, lib[]), Cint, ()))

mpi_world_size() = Int(ccall((:gpr_mpi_world_size, lib[]), Cint, ()))

omp_max_threads() = Int(ccall((:gpr_omp_max_threads, lib[]), Cint, ()))

linalg_mode() = unsafe_string(ccall((:gpr_linalg_mode, lib[]), Ptr{Cchar}, ()))

function set_linalg_mode(mode::AbstractString)
    check(ccall((:gpr_set_linalg_mode, lib[]), Cint, (Cstring,), mode))
    return nothing
end

function set_linalg_threads(threads::Integer)
    check(ccall((:gpr_set_linalg_threads, lib[]), Cint, (Cint,), Cint(threads)))
    return nothing
end

function set_library_serial(enabled::Bool)
    check(ccall((:gpr_set_library_serial, lib[]), Cint, (Cint,), Cint(enabled ? 1 : 0)))
    return nothing
end

function set_training_product(spec::AbstractString)
    check(ccall((:gpr_set_training_product, lib[]), Cint, (Cstring,), spec))
    return nothing
end

training_product_configured() = ccall((:gpr_training_product_configured, lib[]), Cint, ()) != 0

function check_model_package(path::AbstractString)
    check(ccall((:gpr_check_model_package, lib[]), Cint, (Cstring,), path))
    return nothing
end

train_phase_reset() = ccall((:gpr_train_phase_reset, lib[]), Cvoid, ())

function train_phase_read()
    fac = Ref{Cdouble}(0.0); sol = Ref{Cdouble}(0.0); eig = Ref{Cdouble}(0.0)
    ker = Ref{Cdouble}(0.0); hes = Ref{Cdouble}(0.0)
    ccall((:gpr_train_phase_read, lib[]), Cvoid,
          (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
          fac, sol, eig, ker, hes)
    return (factor_s=fac[], solve_s=sol[], eigen_s=eig[], kernel_s=ker[], hessian_s=hes[])
end

function train_phase_read_leaves()
    setup = Ref{Cdouble}(0.0); desc = Ref{Cdouble}(0.0); post = Ref{Cdouble}(0.0)
    sub = Ref{Cdouble}(0.0); obj = Ref{Cdouble}(0.0); cond = Ref{Cdouble}(0.0)
    cache = Ref{Cdouble}(0.0); curv = Ref{Cdouble}(0.0); en = Ref{Cdouble}(0.0)
    sched = Ref{Cdouble}(0.0)
    ccall((:gpr_train_phase_read_leaves, lib[]), Cvoid,
          (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
           Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
          setup, desc, post, sub, obj, cond, cache, curv, en, sched)
    return (setup_s=setup[], descriptor_s=desc[], posterior_s=post[], subset_s=sub[],
            objective_s=obj[], condition_s=cond[], cache_s=cache[],
            curvature_s=curv[], energy_s=en[], schedule_s=sched[])
end

atoms_config_defaults() = ccall((:gpr_atoms_config_defaults, lib[]), AtomsConfig, ())
atoms_simple_config(n::Integer) = ccall((:gpr_atoms_simple, lib[]), AtomsConfig, (Cint,), Cint(n))
model_config_defaults() = ccall((:gpr_model_config_defaults, lib[]), ModelConfig, ())
dimer_config_defaults() = ccall((:gpr_dimer_config_defaults, lib[]), DimerConfig, ())
neb_config_defaults() = ccall((:gpr_neb_config_defaults, lib[]), NebConfig, ())
local_band_config_defaults() = ccall((:gpr_local_band_config_defaults, lib[]), LocalBandConfig, ())
periodic_band_config_defaults() = ccall((:gpr_periodic_band_config_defaults, lib[]), PeriodicBandConfig, ())
minimize_config_defaults() = ccall((:gpr_minimize_config_defaults, lib[]), MinimizeConfig, ())
ocineb_config_defaults() = ccall((:gpr_ocineb_config_defaults, lib[]), OciNebConfig, ())
bq_config_defaults() = ccall((:gpr_bq_config_defaults, lib[]), BQConfig, ())

mutable struct Atoms
    ptr::Ptr{Cvoid}
    function Atoms(ptr::Ptr{Cvoid})
        obj = new(check_ptr(ptr))
        finalizer(destroy!, obj)
        return obj
    end
end

mutable struct Model
    ptr::Ptr{Cvoid}
    function Model(ptr::Ptr{Cvoid})
        obj = new(check_ptr(ptr))
        finalizer(destroy!, obj)
        return obj
    end
end

mutable struct BayesianQuadrature
    ptr::Ptr{Cvoid}
    function BayesianQuadrature(config::BQConfig=bq_config_defaults())
        ref = Ref(config)
        ptr = GC.@preserve ref ccall((:gpr_bq_create, lib[]), Ptr{Cvoid},
                                     (Ptr{BQConfig},), ref)
        obj = new(check_ptr(ptr))
        finalizer(destroy!, obj)
        return obj
    end
end

function handle(atoms::Atoms)
    atoms.ptr == C_NULL && error("this atoms handle has been finalized")
    return atoms.ptr
end

function handle(model::Model)
    model.ptr == C_NULL && error("this model handle has been finalized")
    return model.ptr
end

function destroy!(atoms::Atoms)
    ptr = atoms.ptr
    ptr == C_NULL && return nothing
    atoms.ptr = C_NULL
    ccall((:gpr_atoms_destroy, lib[]), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

function destroy!(model::Model)
    ptr = model.ptr
    ptr == C_NULL && return nothing
    model.ptr = C_NULL
    ccall((:gpr_model_destroy, lib[]), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

function handle(bq::BayesianQuadrature)
    bq.ptr == C_NULL && error("this Bayesian quadrature handle has been finalized")
    return bq.ptr
end

function destroy!(bq::BayesianQuadrature)
    ptr = bq.ptr
    ptr == C_NULL && return nothing
    bq.ptr = C_NULL
    ccall((:gpr_bq_destroy, lib[]), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

function bq_reset!(bq::BayesianQuadrature, config::BQConfig=bq_config_defaults())
    ref = Ref(config)
    check(GC.@preserve ref bq ccall((:gpr_bq_reset, lib[]), Cint,
                                 (Ptr{Cvoid}, Ptr{BQConfig}), handle(bq), ref))
    return bq
end

bq_dimension(bq::BayesianQuadrature) =
    GC.@preserve bq Int(ccall((:gpr_bq_dimension, lib[]), Cint, (Ptr{Cvoid},), handle(bq)))
bq_n_observations(bq::BayesianQuadrature) =
    GC.@preserve bq Int(ccall((:gpr_bq_n_observations, lib[]), Cint, (Ptr{Cvoid},), handle(bq)))
bq_n_lengthscales(bq::BayesianQuadrature) =
    GC.@preserve bq Int(ccall((:gpr_bq_n_lengthscales, lib[]), Cint, (Ptr{Cvoid},), handle(bq)))

function _ints(values, n::Int, what::AbstractString)
    values === nothing && return nothing
    out = Vector{Cint}(values)
    length(out) == n || throw(ArgumentError("$what must have length $n"))
    return out
end

"""`n` identical moving atoms."""
function atoms_simple(n::Integer)
    ptr = ccall((:gpr_atoms_create_simple, lib[]), Ptr{Cvoid}, (Cint,), Cint(n))
    return Atoms(ptr)
end

"""Atoms descriptor. A negative `actdist_fro` raises `GPRidgeError`."""
function atoms_create(; n_atoms::Integer, frozen=nothing, types=nothing,
                      atomic_numbers=nothing, positions=nothing, actdist_fro=nothing)
    n = Int(n_atoms)
    n > 0 || throw(ArgumentError("n_atoms must be positive"))
    fr = _ints(frozen, n, "frozen")
    ty = _ints(types, n, "types")
    zn = _ints(atomic_numbers, n, "atomic_numbers")
    pos = positions === nothing ? nothing : Vector{Float64}(positions)
    pos === nothing || length(pos) == 3 * n ||
        throw(ArgumentError("positions must have length 3 * n_atoms"))
    cfg = ccall((:gpr_atoms_config_defaults, lib[]), AtomsConfig, ())
    cfg = with(cfg; n_atoms_total=Cint(n))
    actdist_fro === nothing || (cfg = with(cfg; actdist_fro=Cdouble(actdist_fro)))
    GC.@preserve fr ty zn pos begin
        cfg = with(cfg;
            is_frozen=fr === nothing ? Ptr{Cint}(0) : pointer(fr),
            atom_types=ty === nothing ? Ptr{Cint}(0) : pointer(ty),
            atomic_nrs=zn === nothing ? Ptr{Cint}(0) : pointer(zn),
            positions=pos === nothing ? Ptr{Cdouble}(0) : pointer(pos))
        pref = Ref(cfg)
        ptr = GC.@preserve pref begin
            ccall((:gpr_atoms_create, lib[]), Ptr{Cvoid}, (Ptr{AtomsConfig},),
                  Base.unsafe_convert(Ptr{AtomsConfig}, pref))
        end
        return Atoms(ptr)
    end
end

atoms_n_moving(atoms::Atoms) =
    Int(ccall((:gpr_atoms_n_moving, lib[]), Cint, (Ptr{Cvoid},), handle(atoms)))

atoms_n_pairtypes(atoms::Atoms) =
    Int(ccall((:gpr_atoms_n_pairtypes, lib[]), Cint, (Ptr{Cvoid},), handle(atoms)))

function model_create(type::Integer=GPR_MODEL_GP)
    ptr = ccall((:gpr_model_create, lib[]), Ptr{Cvoid}, (Cint,), Cint(type))
    return Model(ptr)
end

function model_init(model::Model, atoms::Atoms; max_iter=nothing, report_level=nothing)
    cfg = ccall((:gpr_model_config_defaults, lib[]), ModelConfig, ())
    max_iter === nothing || (cfg = with(cfg; max_iter=Cint(max_iter)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    pref = Ref(cfg)
    status = GC.@preserve pref begin
        ccall((:gpr_model_init, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{ModelConfig}, Ptr{Cvoid}),
              handle(model), Base.unsafe_convert(Ptr{ModelConfig}, pref), handle(atoms))
    end
    check(status)
    return model
end

function row_major(matrix::AbstractMatrix)
    nobs, ncoord = size(matrix)
    out = Vector{Float64}(undef, nobs * ncoord)
    for obs in 1:nobs
        for coord in 1:ncoord
            out[(obs - 1) * ncoord + coord] = matrix[obs, coord]
        end
    end
    return out, nobs, ncoord
end

function bq_train!(bq::BayesianQuadrature, X::AbstractMatrix{<:Real},
                   y::AbstractVector{<:Real}, noise_var::AbstractVector{<:Real})
    flat, n, d = row_major(X)
    values = Vector{Float64}(y); noise = Vector{Float64}(noise_var)
    GC.@preserve bq check(ccall((:gpr_bq_train_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint),
                handle(bq), flat, length(flat), values, length(values),
                noise, length(noise), n, d))
    return bq
end

function bq_train_bounded!(bq::BayesianQuadrature, X::AbstractMatrix{<:Real},
                           y::AbstractVector{<:Real},
                           noise_var::AbstractVector{<:Real},
                           lower::AbstractVector{<:Real},
                           upper::AbstractVector{<:Real})
    flat, n, d = row_major(X)
    values = Vector{Float64}(y); noise = Vector{Float64}(noise_var)
    lo = Vector{Float64}(lower); hi = Vector{Float64}(upper)
    GC.@preserve bq check(ccall((:gpr_bq_train_bounded_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble},
                 Csize_t, Cint, Cint),
                handle(bq), flat, length(flat), values, length(values),
                noise, length(noise), lo, length(lo), hi, length(hi), n, d))
    return bq
end

function bq_append!(bq::BayesianQuadrature, X::AbstractMatrix{<:Real},
                    y::AbstractVector{<:Real}, noise_var::AbstractVector{<:Real};
                    refit::Bool=false)
    flat, n, d = row_major(X)
    values = Vector{Float64}(y); noise = Vector{Float64}(noise_var)
    GC.@preserve bq check(ccall((:gpr_bq_append_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint, Cint),
                handle(bq), flat, length(flat), values, length(values),
                noise, length(noise), n, d, refit))
    return bq
end

function bq_fit_hyperparameters!(bq::BayesianQuadrature, mode::Integer)
    n = bq_n_lengthscales(bq)
    report = Ref(zero_struct(BQFitReport))
    scales = Vector{Float64}(undef, n)
    GC.@preserve bq check(ccall((:gpr_bq_fit_hyperparameters_checked, lib[]), Cint,
                (Ptr{Cvoid}, Cint, Ptr{BQFitReport}, Ptr{Cdouble}, Csize_t),
                handle(bq), mode, report, scales, length(scales)))
    return (report=report[], lengthscales=scales)
end

function bq_lengthscales(bq::BayesianQuadrature)
    out = Vector{Float64}(undef, bq_n_lengthscales(bq))
    GC.@preserve bq check(ccall((:gpr_bq_get_lengthscales_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t), handle(bq), out, length(out)))
    return out
end

function bq_set_lengthscales!(bq::BayesianQuadrature, values)
    out = Vector{Float64}(values)
    GC.@preserve bq check(ccall((:gpr_bq_set_lengthscales_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t), handle(bq), out, length(out)))
    return bq
end

function bq_magn_sigma2(bq::BayesianQuadrature)
    out = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_get_magn_sigma2, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}), handle(bq), out))
    return out[]
end
function bq_extra_sigma2(bq::BayesianQuadrature)
    out = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_get_extra_sigma2, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}), handle(bq), out))
    return out[]
end

function bq_set_magn_sigma2!(bq::BayesianQuadrature, value::Real)
    GC.@preserve bq check(ccall((:gpr_bq_set_magn_sigma2, lib[]), Cint,
                (Ptr{Cvoid}, Cdouble), handle(bq), value))
    return bq
end
function bq_set_extra_sigma2!(bq::BayesianQuadrature, value::Real)
    GC.@preserve bq check(ccall((:gpr_bq_set_extra_sigma2, lib[]), Cint,
                (Ptr{Cvoid}, Cdouble), handle(bq), value))
    return bq
end

function bq_predict(bq::BayesianQuadrature, X::AbstractMatrix{<:Real})
    flat, n, d = row_major(X)
    mean = Vector{Float64}(undef, n); variance = similar(mean)
    GC.@preserve bq check(ccall((:gpr_bq_predict_batch_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint),
                handle(bq), flat, length(flat), mean, length(mean),
                variance, length(variance), n, d))
    return (mean=mean, variance=variance)
end

function _bq_bounds(lower, upper)
    lo = Vector{Float64}(lower); hi = Vector{Float64}(upper)
    length(lo) == length(hi) || throw(ArgumentError("bounds must have equal length"))
    return lo, hi, length(lo)
end

function bq_kernel_mean(bq::BayesianQuadrature, lower, upper, X::AbstractMatrix{<:Real})
    lo, hi, d = _bq_bounds(lower, upper); flat, n, xd = row_major(X)
    d == xd || throw(ArgumentError("bounds do not match X"))
    z = Vector{Float64}(undef, n)
    GC.@preserve bq check(ccall((:gpr_bq_kernel_mean_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble}, Csize_t),
                handle(bq), lo, length(lo), hi, length(hi), flat, length(flat),
                n, d, z, length(z)))
    return z
end

function bq_kernel_double_integral(bq::BayesianQuadrature, lower, upper)
    lo, hi, d = _bq_bounds(lower, upper); out = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_kernel_double_integral_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Ptr{Cdouble}),
                handle(bq), lo, length(lo), hi, length(hi), d, out))
    return out[]
end

function bq_set_basis!(bq::BayesianQuadrature, basis::Integer)
    GC.@preserve bq check(ccall((:gpr_bq_set_basis, lib[]), Cint, (Ptr{Cvoid}, Cint),
                handle(bq), Cint(basis)))
    return bq
end

function bq_basis(bq::BayesianQuadrature)
    out = Ref{Cint}(0)
    GC.@preserve bq check(ccall((:gpr_bq_get_basis, lib[]), Cint, (Ptr{Cvoid}, Ptr{Cint}),
                handle(bq), out))
    return out[]
end

function bq_integrate_measure(bq::BayesianQuadrature, kind::Integer, lower, upper, mean, covariance)
    lo = collect(Cdouble, vec(lower)); hi = collect(Cdouble, vec(upper))
    mu = collect(Cdouble, vec(mean)); cov = collect(Cdouble, vec(covariance))
    d = kind == GPR_BQ_MEASURE_GAUSSIAN ? length(mu) : length(lo)
    integral = Ref{Cdouble}(0); variance = Ref{Cdouble}(0); mass = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_integrate_measure_checked, lib[]), Cint,
                (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                 Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                handle(bq), Cint(kind), lo, length(lo), hi, length(hi),
                mu, length(mu), cov, length(cov), Cint(d), integral, variance, mass))
    return (integral[], variance[], mass[])
end

function bq_integrate_uncertainty(bq::BayesianQuadrature, kind::Integer, lower, upper, mean, covariance)
    lo = collect(Cdouble, vec(lower)); hi = collect(Cdouble, vec(upper))
    mu = collect(Cdouble, vec(mean)); cov = collect(Cdouble, vec(covariance))
    d = kind == GPR_BQ_MEASURE_GAUSSIAN ? length(mu) : length(lo)
    report = Ref(zero_struct(BQUncertainty))
    GC.@preserve bq check(ccall((:gpr_bq_integrate_uncertainty_checked, lib[]), Cint,
                (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Ptr{BQUncertainty}),
                handle(bq), Cint(kind), lo, length(lo), hi, length(hi),
                mu, length(mu), cov, length(cov), Cint(d), report))
    return report[]
end

function bq_integrate(bq::BayesianQuadrature, lower, upper)
    lo, hi, d = _bq_bounds(lower, upper)
    mean = Ref{Cdouble}(0); variance = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_integrate_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Ptr{Cdouble}, Ptr{Cdouble}),
                handle(bq), lo, length(lo), hi, length(hi), d, mean, variance))
    return (mean=mean[], variance=variance[])
end

function bq_integrate_report(bq::BayesianQuadrature, lower, upper)
    lo, hi, d = _bq_bounds(lower, upper); report = Ref(zero_struct(BQIntegralReport))
    GC.@preserve bq check(ccall((:gpr_bq_integrate_report_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Ptr{BQIntegralReport}),
                handle(bq), lo, length(lo), hi, length(hi), d, report))
    return report[]
end

function bq_integrate_cumulative(bq::BayesianQuadrature, lower, upper_limits::AbstractMatrix{<:Real})
    lo = Vector{Float64}(lower); upper, n, d = row_major(upper_limits)
    mean = Vector{Float64}(undef, n); covariance = Vector{Float64}(undef, n*n)
    GC.@preserve bq check(ccall((:gpr_bq_integrate_cumulative_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                 Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
                handle(bq), lo, length(lo), upper, length(upper), n, d,
                mean, length(mean), covariance, length(covariance)))
    return (mean=mean, covariance=permutedims(reshape(covariance, n, n)))
end

function bq_sample_cumulative(bq::BayesianQuadrature, lower,
                              upper_limits::AbstractMatrix{<:Real}, n_draws::Integer;
                              seed::UInt64=0)
    lo = Vector{Float64}(lower); upper, n, d = row_major(upper_limits)
    draws = Vector{Float64}(undef, n * n_draws)
    GC.@preserve bq check(ccall((:gpr_bq_sample_cumulative_checked, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Cint, Cint, UInt64, Ptr{Cdouble}, Csize_t),
                handle(bq), lo, length(lo), upper, length(upper), n, d,
                n_draws, seed, draws, length(draws)))
    return permutedims(reshape(draws, n, n_draws))
end

function _bq_candidates(bq, lower, upper, candidates, noise)
    lo, hi, d = _bq_bounds(lower, upper); X, n, xd = row_major(candidates)
    d == xd || throw(ArgumentError("bounds do not match candidates"))
    nv = noise === nothing ? Float64[] : Vector{Float64}(noise)
    return lo, hi, X, nv, n, d
end

function bq_candidate_variance_reduction(bq::BayesianQuadrature, lower, upper,
                                         candidates::AbstractMatrix{<:Real},
                                         noise=nothing)
    lo, hi, X, nv, n, d = _bq_candidates(bq, lower, upper, candidates, noise)
    out = Vector{Float64}(undef, n)
    noise_ptr = isempty(nv) ? Ptr{Cdouble}(C_NULL) : pointer(nv)
    GC.@preserve nv bq begin
        check(ccall((:gpr_bq_candidate_variance_reduction_checked, lib[]), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                     Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint,
                     Ptr{Cdouble}, Csize_t),
                    handle(bq), lo, length(lo), hi, length(hi), X, length(X),
                    noise_ptr, length(nv), n, d, out, length(out)))
    end
    return out
end

function bq_select_batch_candidates(bq::BayesianQuadrature, lower, upper,
                                    candidates::AbstractMatrix{<:Real}, noise,
                                    batch_size::Integer)
    lo, hi, X, nv, n, d = _bq_candidates(bq, lower, upper, candidates, noise)
    selected = Vector{Cint}(undef, batch_size); reductions = Vector{Float64}(undef, batch_size)
    noise_ptr = isempty(nv) ? Ptr{Cdouble}(C_NULL) : pointer(nv)
    GC.@preserve nv bq begin
        check(ccall((:gpr_bq_select_batch_candidates_checked, lib[]), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                     Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint,
                     Cint, Ptr{Cint}, Csize_t, Ptr{Cdouble}, Csize_t),
                    handle(bq), lo, length(lo), hi, length(hi), X, length(X),
                    noise_ptr, length(nv), n, d, batch_size, selected,
                    length(selected), reductions, length(reductions)))
    end
    return (indices=Int.(selected), reductions=reductions)
end

function bq_calibrate_loo(bq::BayesianQuadrature, probability::Real)
    report = Ref(zero_struct(CalibrationReport))
    GC.@preserve bq check(ccall((:gpr_bq_calibrate_loo_checked, lib[]), Cint,
                (Ptr{Cvoid}, Cdouble, Ptr{CalibrationReport}),
                handle(bq), probability, report))
    return report[]
end

function bq_calibrate_loo_scores(bq::BayesianQuadrature, probability::Real)
    scores = Vector{Float64}(undef, bq_n_observations(bq))
    report = Ref(zero_struct(BQLooReport))
    GC.@preserve bq check(ccall((:gpr_bq_calibrate_loo_scores_checked, lib[]), Cint,
                (Ptr{Cvoid}, Cdouble, Ptr{BQLooReport}, Ptr{Cdouble}, Csize_t),
                handle(bq), probability, report, scores, length(scores)))
    return (report=report[], z_scores=scores[1:Int(report[].z_score_count)])
end

function model_train(model::Model, positions::AbstractMatrix{<:Real},
                     energies::AbstractVector{<:Real}, gradients::AbstractMatrix{<:Real};
                     checked::Bool=true)
    flat_r, nobs, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nobs, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    length(energies) == nobs ||
        throw(ArgumentError("energies must have one value per observation"))
    flat_e = Vector{Float64}(energies)
    status = if checked
        ccall((:gpr_model_train_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint, Cint),
              handle(model), flat_r, Csize_t(length(flat_r)),
              flat_e, Csize_t(length(flat_e)),
              flat_g, Csize_t(length(flat_g)), Cint(nobs), Cint(ncoord))
    else
        ccall((:gpr_model_train, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint),
              handle(model), flat_r, flat_e, flat_g, Cint(nobs), Cint(ncoord))
    end
    check(status)
    return model
end

function model_train_marginal_likelihood(model::Model, positions::AbstractMatrix{<:Real},
                                         energies::AbstractVector{<:Real},
                                         gradients::AbstractMatrix{<:Real})
    flat_r, nobs, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nobs, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    length(energies) == nobs ||
        throw(ArgumentError("energies must have one value per observation"))
    flat_e = Vector{Float64}(energies)
    n_ls = model_n_lengthscales(model)
    n_ls >= 0 || throw(ArgumentError("model_n_lengthscales returned a negative value"))
    ls = Vector{Float64}(undef, n_ls)
    rep = Ref(zero_struct(MarginalLikelihoodReport))
    status = GC.@preserve rep begin
        ccall((:gpr_model_train_marginal_likelihood_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{MarginalLikelihoodReport},
               Ptr{Cdouble}, Csize_t),
              handle(model), flat_r, Csize_t(length(flat_r)),
              flat_e, Csize_t(length(flat_e)),
              flat_g, Csize_t(length(flat_g)), Cint(nobs), Cint(ncoord),
              Base.unsafe_convert(Ptr{MarginalLikelihoodReport}, rep),
              ls, Csize_t(length(ls)))
    end
    check(status)
    r = rep[]
    return (objective=r.objective,
            log_determinant=r.log_determinant,
            quadratic=r.quadratic,
            signal_variance=r.signal_variance,
            noise_variance=r.noise_variance,
            n_lengthscales=Int(r.n_lengthscales),
            optimizer_iterations=Int(r.optimizer_iterations),
            lengthscales=ls)
end

function model_update(model::Model, positions::AbstractMatrix{<:Real},
                      energies::AbstractVector{<:Real}, gradients::AbstractMatrix{<:Real};
                      checked::Bool=true)
    flat_r, nnew, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nnew, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    length(energies) == nnew ||
        throw(ArgumentError("energies must have one value per observation"))
    flat_e = Vector{Float64}(energies)
    status = if checked
        ccall((:gpr_model_update_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint, Cint),
              handle(model), flat_r, Csize_t(length(flat_r)),
              flat_e, Csize_t(length(flat_e)),
              flat_g, Csize_t(length(flat_g)), Cint(nnew), Cint(ncoord))
    else
        ccall((:gpr_model_update, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint),
              handle(model), flat_r, flat_e, flat_g, Cint(nnew), Cint(ncoord))
    end
    check(status)
    return model
end

function model_append_fixed(model::Model, positions::AbstractMatrix{<:Real},
                            energies::AbstractVector{<:Real},
                            gradients::AbstractMatrix{<:Real})
    flat_r, nnew, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nnew, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    length(energies) == nnew ||
        throw(ArgumentError("energies must have one value per observation"))
    flat_e = Vector{Float64}(energies)
    status = ccall((:gpr_model_append_fixed_checked, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                    Ptr{Cdouble}, Csize_t, Cint, Cint),
                   handle(model), flat_r, Csize_t(length(flat_r)),
                   flat_e, Csize_t(length(flat_e)),
                   flat_g, Csize_t(length(flat_g)), Cint(nnew), Cint(ncoord))
    check(status)
    return model
end

function _calibration_report_named(report::CalibrationReport)
    return (components=Int(report.components),
            nominal_probability=report.nominal_probability,
            empirical_coverage=report.empirical_coverage,
            calibrated_coverage=report.calibrated_coverage,
            posterior_variance_scale=report.posterior_variance_scale,
            calibration_scale=report.calibration_scale,
            mean_standardized_residual=report.mean_standardized_residual,
            rms_standardized_residual=report.rms_standardized_residual,
            mean_log_predictive_density=report.mean_log_predictive_density)
end

function model_calibrate_forces(model::Model, positions::AbstractMatrix{<:Real},
                                gradients::AbstractMatrix{<:Real},
                                nominal_probability::Real)
    flat_r, nhold, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nhold, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    rep = Ref(zero_struct(CalibrationReport))
    status = GC.@preserve rep begin
        ccall((:gpr_model_calibrate_forces_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Cint, Cint, Cdouble, Ptr{CalibrationReport}),
              handle(model), flat_r, Csize_t(length(flat_r)),
              flat_g, Csize_t(length(flat_g)),
              Cint(nhold), Cint(ncoord), Cdouble(nominal_probability),
              Base.unsafe_convert(Ptr{CalibrationReport}, rep))
    end
    check(status)
    return _calibration_report_named(rep[])
end

function model_calibrate_loo(model::Model, nominal_probability::Real)
    rep = Ref(zero_struct(CalibrationReport))
    status = GC.@preserve rep begin
        ccall((:gpr_model_calibrate_loo_checked, lib[]), Cint,
              (Ptr{Cvoid}, Cdouble, Ptr{CalibrationReport}),
              handle(model), Cdouble(nominal_probability),
              Base.unsafe_convert(Ptr{CalibrationReport}, rep))
    end
    check(status)
    return _calibration_report_named(rep[])
end

function model_predict(model::Model, query::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = if checked
        ccall((:gpr_model_predict_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(length(point)), energy, gradient,
              Csize_t(length(gradient)), Cint(length(point)))
    else
        ccall((:gpr_model_predict, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, energy, gradient, Cint(length(point)))
    end
    check(status)
    return (energy=energy[], gradient=gradient)
end

function model_predict_variance(model::Model, query::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    variance = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = if checked
        ccall((:gpr_model_predict_variance_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(length(point)), variance, gradient,
              Csize_t(length(gradient)), Cint(length(point)))
    else
        ccall((:gpr_model_predict_variance, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, variance, gradient, Cint(length(point)))
    end
    check(status)
    return (variance=variance[], gradient=gradient)
end

function model_predict_full(model::Model, query::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    n = length(point)
    e = Ref{Cdouble}()
    g = Vector{Float64}(undef, n)
    ve = Ref{Cdouble}()
    vg = Vector{Float64}(undef, n)
    status = if checked
        ccall((:gpr_model_predict_full_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(n), e, g, Csize_t(n), ve, vg, Csize_t(n), Cint(n))
    else
        ccall((:gpr_model_predict_full, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, e, g, ve, vg, Cint(n))
    end
    check(status)
    return (energy=e[], gradient=g, variance=ve[], gradient_variance=vg)
end

function model_predict_batch(model::Model, queries::AbstractMatrix{<:Real};
                             with_variance::Bool=true, checked::Bool=true)
    flat_q, nq, ncoord = row_major(queries)
    e_out = Vector{Float64}(undef, nq)
    g_out = Vector{Float64}(undef, nq * ncoord)
    ve_out = with_variance ? Vector{Float64}(undef, nq) : nothing
    vg_out = with_variance ? Vector{Float64}(undef, nq * ncoord) : nothing
    ve_ptr = ve_out === nothing ? Ptr{Cdouble}(0) : pointer(ve_out)
    vg_ptr = vg_out === nothing ? Ptr{Cdouble}(0) : pointer(vg_out)
    ve_len = ve_out === nothing ? Csize_t(0) : Csize_t(length(ve_out))
    vg_len = vg_out === nothing ? Csize_t(0) : Csize_t(length(vg_out))
    status = GC.@preserve ve_out vg_out begin
        if checked
            ccall((:gpr_model_predict_batch_checked, lib[]), Cint,
                  (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                   Cint, Cint),
                  handle(model), flat_q, Csize_t(length(flat_q)), e_out, Csize_t(length(e_out)),
                  g_out, Csize_t(length(g_out)), ve_ptr, ve_len, vg_ptr, vg_len,
                  Cint(nq), Cint(ncoord))
        else
            ccall((:gpr_model_predict_batch, lib[]), Cint,
                  (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                   Ptr{Cdouble}, Cint, Cint),
                  handle(model), flat_q, e_out, g_out, ve_ptr, vg_ptr, Cint(nq), Cint(ncoord))
        end
    end
    check(status)
    g_mat = permutedims(reshape(g_out, ncoord, nq))
    vg_mat = vg_out === nothing ? nothing : permutedims(reshape(vg_out, ncoord, nq))
    return (energies=e_out, gradients=g_mat, variances=ve_out, gradient_variances=vg_mat)
end

function model_predict_energy_variance_interval(model::Model, queries::AbstractMatrix{<:Real};
                                                checked::Bool=true)
    flat_q, nq, ncoord = row_major(queries)
    lower = Vector{Float64}(undef, nq)
    upper = Vector{Float64}(undef, nq)
    status = if checked
        ccall((:gpr_model_predict_energy_variance_interval_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Cint,
               Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
              handle(model), flat_q, Csize_t(length(flat_q)), Cint(nq), Cint(ncoord),
              lower, Csize_t(nq), upper, Csize_t(nq))
    else
        ccall((:gpr_model_predict_energy_variance_interval, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}),
              handle(model), flat_q, Cint(nq), Cint(ncoord), lower, upper)
    end
    check(status)
    return (lower=lower, upper=upper)
end

function model_noise_floor_report(model::Model)
    out = Ref(zero_struct(NoiseFloorReport))
    status = GC.@preserve out begin
        ccall((:gpr_model_get_noise_floor_report, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{NoiseFloorReport}),
              handle(model), Base.unsafe_convert(Ptr{NoiseFloorReport}, out))
    end
    check(status)
    return out[]
end

function model_predict_hessian(model::Model, query::AbstractVector{<:Real})
    point = Vector{Float64}(query)
    n = length(point)
    h = Vector{Float64}(undef, n * n)
    status = ccall((:gpr_model_predict_hessian, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
                   handle(model), point, h, Cint(n))
    check(status)
    return permutedims(reshape(h, n, n))
end

function model_predict_hessian_action(model::Model, query::AbstractVector{<:Real},
                                      direction::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    v = Vector{Float64}(direction)
    n = length(point)
    hv = Vector{Float64}(undef, n)
    status = if checked
        ccall((:gpr_model_predict_hessian_action_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(n), v, Csize_t(length(v)),
              hv, Csize_t(n), Cint(n))
    else
        ccall((:gpr_model_predict_hessian_action, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, v, hv, Cint(n))
    end
    check(status)
    return hv
end

function model_prediction_supported(model::Model, query::AbstractVector{<:Real};
                                      checked::Bool=true)
    point = Vector{Float64}(query)
    n = length(point)
    supported = Ref{Cint}(0)
    status = if checked
        ccall((:gpr_model_prediction_supported_checked, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cint}),
              handle(model), point, Csize_t(n), Cint(n), supported)
    else
        ccall((:gpr_model_prediction_supported, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Ptr{Cint}),
              handle(model), point, Cint(n), supported)
    end
    check(status)
    return supported[] != 0
end

function model_prediction_factors(model::Model, query::AbstractVector{<:Real},
                                    capacity::Integer=1024)
    point = Vector{Float64}(query)
    cap = Int(capacity)
    energy = Ref{Cdouble}(0.0)
    scale = Ref{Cdouble}(0.0)
    mean = Ref{Cdouble}(0.0)
    order = Ref{Cint}(0)
    kstar = Vector{Float64}(undef, max(0, cap))
    weights = Vector{Float64}(undef, max(0, cap))
    status = ccall((:gpr_model_prediction_factors, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{Cdouble},
                    Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Ptr{Cint}),
                   handle(model), point, Cint(length(point)), energy, scale, mean,
                   kstar, weights, Cint(cap), order)
    check(status)
    n = Int(order[])
    return (energy=energy[], scale=scale[], mean=mean[],
            kstar=kstar[1:n], weights=weights[1:n])
end

model_type(model::Model) =
    ccall((:gpr_model_type, lib[]), Cint, (Ptr{Cvoid},), handle(model))

"""
    model_fit_iterations(model)

Optimizer iterations of the last train: with rgmin the SCG steps plus the
L-BFGS fallback steps, with the builtin SCG the SCG steps only.
"""
model_fit_iterations(model::Model) =
    Int(ccall((:gpr_model_fit_iterations, lib[]), Cint, (Ptr{Cvoid},), handle(model)))

function model_fit_restarts(model::Model)
    out = Ref{Cint}(0)
    check(ccall((:gpr_model_fit_restarts, lib[]), Cint, (Ptr{Cvoid}, Ptr{Cint}), handle(model), out))
    return Int(out[])
end

model_fit_stop_reason(model::Model) =
    unsafe_string(ccall((:gpr_model_fit_stop_reason, lib[]), Ptr{Cchar}, (Ptr{Cvoid},), handle(model)))

function model_set_rff_features(model::Model, n_features::Integer, force_tol_fraction::Real=0.0)
    check(ccall((:gpr_model_set_rff_features, lib[]), Cint,
                (Ptr{Cvoid}, Cint, Cdouble),
                handle(model), Cint(n_features), Cdouble(force_tol_fraction)))
    return model
end

function model_rff_selection(model::Model)
    out = Ref(zero_struct(RffSelection))
    status = GC.@preserve out begin
        ccall((:gpr_model_get_rff_selection, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{RffSelection}),
              handle(model), Base.unsafe_convert(Ptr{RffSelection}, out))
    end
    check(status)
    return out[]
end

model_n_lengthscales(model::Model) =
    Int(ccall((:gpr_model_n_lengthscales, lib[]), Cint, (Ptr{Cvoid},), handle(model)))

function model_set_lengthscales(model::Model, values::AbstractVector{<:Real})
    vals = Vector{Float64}(values)
    check(ccall((:gpr_model_set_lengthscales, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Cint),
                handle(model), vals, Cint(length(vals))))
    return model
end

function model_set_magn_sigma2(model::Model, value::Real)
    check(ccall((:gpr_model_set_magn_sigma2, lib[]), Cint,
                (Ptr{Cvoid}, Cdouble), handle(model), Cdouble(value)))
    return model
end

function model_sigma2(model::Model)
    out = Ref{Cdouble}(0.0)
    check(ccall((:gpr_model_get_sigma2, lib[]), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out))
    return out[]
end

function model_set_sigma2(model::Model, value::Real)
    check(ccall((:gpr_model_set_sigma2, lib[]), Cint,
                (Ptr{Cvoid}, Cdouble), handle(model), Cdouble(value)))
    return model
end

function model_jitter(model::Model)
    out = Ref{Cdouble}(0.0)
    check(ccall((:gpr_model_get_jitter, lib[]), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out))
    return out[]
end

function model_alpha(model::Model, capacity::Integer)
    out = Vector{Float64}(undef, max(0, Int(capacity)))
    check(ccall((:gpr_model_get_alpha, lib[]), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Cint), handle(model), out, Cint(capacity)))
    return out
end

function model_tp_prefactor(model::Model)
    out = Ref{Cdouble}(0.0)
    check(ccall((:gpr_model_tp_prefactor, lib[]), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out))
    return out[]
end

function model_n_observations(model::Model)
    n = ccall((:gpr_model_n_observations, lib[]), Cint, (Ptr{Cvoid},), handle(model))
    n < 0 && throw_status(ccall((:gpr_last_status, lib[]), Cint, ()))
    return Int(n)
end

function model_lengthscales(model::Model)
    n = ccall((:gpr_model_n_lengthscales, lib[]), Cint, (Ptr{Cvoid},), handle(model))
    n < 0 && throw_status(ccall((:gpr_last_status, lib[]), Cint, ()))
    out = Vector{Float64}(undef, Int(n))
    n == 0 && return out
    status = ccall((:gpr_model_get_lengthscales, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out)
    check(status)
    return out
end

function model_magn_sigma2(model::Model)
    out = Ref{Cdouble}()
    status = ccall((:gpr_model_get_magn_sigma2, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out)
    check(status)
    return out[]
end

function muller_brown(xy::AbstractVector{<:Real})
    point = Vector{Float64}(xy)
    length(point) == 2 || throw(ArgumentError("Muller-Brown expects two coordinates"))
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, 2)
    status = ccall((:gpr_potential_muller_brown, lib[]), Cint,
                   (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), point, energy, gradient)
    check(status)
    return (energy=energy[], gradient=gradient)
end

function lennard_jones(x::AbstractVector{<:Real}; n_atoms::Integer, epsilon::Real=1.0, sigma::Real=1.0)
    point = Vector{Float64}(x)
    length(point) == 3 * Int(n_atoms) ||
        throw(ArgumentError("x must have length 3 * n_atoms"))
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = ccall((:gpr_potential_lj, lib[]), Cint,
                   (Ptr{Cdouble}, Cint, Cdouble, Cdouble, Ptr{Cdouble}, Ptr{Cdouble}),
                   point, Cint(n_atoms), Cdouble(epsilon), Cdouble(sigma), energy, gradient)
    check(status)
    return (energy=energy[], gradient=gradient)
end

function leps(r::AbstractVector{<:Real})
    point = Vector{Float64}(r)
    length(point) == 2 || throw(ArgumentError("LEPS expects two coordinates"))
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, 2)
    status = ccall((:gpr_potential_leps, lib[]), Cint,
                   (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), point, energy, gradient)
    check(status)
    return (energy=energy[], gradient=gradient)
end

function oracle_lj(positions::AbstractVector{<:Real}; n_atoms::Integer, epsilon::Real=1.0, sigma::Real=1.0)
    point = Vector{Float64}(positions)
    energy = Ref{Cdouble}(0.0)
    gradient = Vector{Float64}(undef, length(point))
    params = Ref(LjParams(Cint(n_atoms), Cdouble(epsilon), Cdouble(sigma)))
    GC.@preserve params begin
        ccall((:gpr_oracle_lj, lib[]), Cvoid,
              (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}),
              Cint(length(point)), point, energy, gradient,
              Base.unsafe_convert(Ptr{LjParams}, params))
    end
    return (energy=energy[], gradient=gradient)
end

function oracle_muller_brown(positions::AbstractVector{<:Real})
    point = Vector{Float64}(positions)
    energy = Ref{Cdouble}(0.0)
    gradient = Vector{Float64}(undef, length(point))
    ccall((:gpr_oracle_muller_brown, lib[]), Cvoid,
          (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}),
          Cint(length(point)), point, energy, gradient, C_NULL)
    return (energy=energy[], gradient=gradient)
end

function oracle_leps(positions::AbstractVector{<:Real})
    point = Vector{Float64}(positions)
    energy = Ref{Cdouble}(0.0)
    gradient = Vector{Float64}(undef, length(point))
    ccall((:gpr_oracle_leps, lib[]), Cvoid,
          (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}),
          Cint(length(point)), point, energy, gradient, C_NULL)
    return (energy=energy[], gradient=gradient)
end

# The C search calls this on one thread. `user_data` is a Callback rooted by
# the caller for the duration of the ccall. A Julia error is stored and the
# energy is made non-finite; it is not thrown through the C++ library.
mutable struct Callback
    fn::Any
    failed::Bool
    message::String
    Callback(fn) = new(fn, false, "")
end

function _fail!(cb::Callback, err)
    cb.failed && return
    cb.failed = true
    cb.message = sprint(showerror, err)
    return
end

function _reset_cb!(cb::Callback)
    cb.failed = false
    cb.message = ""
    return cb
end

function _throw_callback_error(cb::Callback, status::Integer=GPR_ERR_ORACLE)
    st = Int(status) == 0 ? GPR_ERR_ORACLE : Cint(status)
    name = status_name(st)
    msg = isempty(cb.message) ? last_error_message() : cb.message
    throw(GPRidgeError(st, name, msg))
end

function oracle_trampoline(n::Cint, x::Ptr{Cdouble}, energy::Ptr{Cdouble},
                           grad::Ptr{Cdouble}, user_data::Ptr{Cvoid})::Cvoid
    cb = unsafe_pointer_to_objref(user_data)::Callback
    if cb.failed || n <= 0
        unsafe_store!(energy, NaN)
        return
    end
    n_i = Int(n)
    positions = Vector{Float64}(undef, n_i)
    unsafe_copyto!(pointer(positions), x, n_i)
    try
        value, gradient = cb.fn(positions)
        column = Vector{Float64}(vec(gradient))
        length(column) == n_i || error("the gradient length does not match the positions")
        unsafe_store!(energy, Float64(value))
        unsafe_copyto!(grad, pointer(column), n_i)
    catch err
        _fail!(cb, err)
        unsafe_store!(energy, NaN)
    end
    return
end

function force_trampoline(n_atoms::Clong, positions_ptr::Ptr{Cdouble}, numbers_ptr::Ptr{Cint},
                          forces_ptr::Ptr{Cdouble}, energy::Ptr{Cdouble},
                          variance::Ptr{Cdouble}, box::Ptr{Cdouble},
                          user_data::Ptr{Cvoid})::Cvoid
    cb = unsafe_pointer_to_objref(user_data)::Callback
    n = Int(n_atoms)
    if cb.failed || n <= 0
        unsafe_store!(energy, NaN)
        return
    end
    ncoord = 3 * n
    positions = Vector{Float64}(undef, ncoord)
    unsafe_copyto!(pointer(positions), positions_ptr, ncoord)
    numbers = Vector{Int32}(undef, n)
    if numbers_ptr == C_NULL
        fill!(numbers, Int32(1))
    else
        unsafe_copyto!(pointer(numbers), numbers_ptr, n)
    end
    try
        value, forces = cb.fn(positions, numbers)
        column = Vector{Float64}(vec(forces))
        length(column) == ncoord || error("the force length does not match the positions")
        unsafe_store!(energy, Float64(value))
        unsafe_copyto!(forces_ptr, pointer(column), ncoord)
    catch err
        _fail!(cb, err)
        unsafe_store!(energy, NaN)
    end
    return
end

function force_with_uncertainty_trampoline(n_atoms::Clong, positions_ptr::Ptr{Cdouble},
                                           numbers_ptr::Ptr{Cint}, forces_ptr::Ptr{Cdouble},
                                           energy::Ptr{Cdouble}, energy_noise_rms::Ptr{Cdouble},
                                           force_noise_rms::Ptr{Cdouble}, box::Ptr{Cdouble},
                                           user_data::Ptr{Cvoid})::Cvoid
    cb = unsafe_pointer_to_objref(user_data)::Callback
    n = Int(n_atoms)
    if cb.failed || n <= 0
        unsafe_store!(energy, NaN)
        return
    end
    ncoord = 3 * n
    positions = Vector{Float64}(undef, ncoord)
    unsafe_copyto!(pointer(positions), positions_ptr, ncoord)
    numbers = Vector{Int32}(undef, n)
    if numbers_ptr == C_NULL
        fill!(numbers, Int32(1))
    else
        unsafe_copyto!(pointer(numbers), numbers_ptr, n)
    end
    try
        res = cb.fn(positions, numbers)
        value = res[1]
        forces = res[2]
        column = Vector{Float64}(vec(forces))
        length(column) == ncoord || error("the force length does not match the positions")
        unsafe_store!(energy, Float64(value))
        unsafe_copyto!(forces_ptr, pointer(column), ncoord)
        if energy_noise_rms != C_NULL && length(res) >= 3
            unsafe_store!(energy_noise_rms, Float64(res[3]))
        end
        if force_noise_rms != C_NULL && length(res) >= 4
            unsafe_store!(force_noise_rms, Float64(res[4]))
        end
    catch err
        _fail!(cb, err)
        unsafe_store!(energy, NaN)
    end
    return
end

mutable struct Potential
    ptr::Ptr{Cvoid}
    cb::Callback
    function Potential(ptr::Ptr{Cvoid}, cb::Callback)
        obj = new(check_ptr(ptr), cb)
        finalizer(destroy!, obj)
        return obj
    end
end

function handle(pot::Potential)
    pot.ptr == C_NULL && error("this potential handle has been finalized")
    return pot.ptr
end

function destroy!(pot::Potential)
    ptr = pot.ptr
    ptr == C_NULL && return nothing
    pot.ptr = C_NULL
    ccall((:gpr_potential_destroy, lib[]), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

function potential_from_force(fn)
    cb = Callback(fn)
    ptr = GC.@preserve cb begin
        ccall((:gpr_potential_from_force, lib[]), Ptr{Cvoid},
              (Ptr{Cvoid}, Ptr{Cvoid}), force_c[], pointer_from_objref(cb))
    end
    return Potential(ptr, cb)
end

function potential_from_force_with_uncertainty(fn)
    cb = Callback(fn)
    ptr = GC.@preserve cb begin
        ccall((:gpr_potential_from_force_with_uncertainty, lib[]), Ptr{Cvoid},
              (Ptr{Cvoid}, Ptr{Cvoid}), force_u_c[], pointer_from_objref(cb))
    end
    return Potential(ptr, cb)
end

function potential_force(pot::Potential, positions::AbstractVector{<:Real},
                         atomic_numbers::AbstractVector{<:Integer},
                         box::AbstractVector{<:Real}=zeros(9))
    pos = Vector{Float64}(positions)
    z = Vector{Cint}(atomic_numbers)
    cell = Vector{Float64}(box)
    length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    n = length(z)
    length(pos) == 3 * n || throw(ArgumentError("positions must have length 3 * n_atoms"))
    forces = Vector{Float64}(undef, 3 * n)
    energy = Ref{Cdouble}(0.0)
    e_rms = Ref{Cdouble}(0.0)
    _reset_cb!(pot.cb)
    status = GC.@preserve pot pos z forces cell begin
        ccall((:gpr_potential_force, lib[]), Cint,
              (Ptr{Cvoid}, Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
              handle(pot), Clong(n), pos, z, forces, energy, e_rms, cell)
    end
    pot.cb.failed && _throw_callback_error(pot.cb, status)
    check(status)
    return (energy=energy[], forces=forces, energy_noise_rms=e_rms[])
end

function potential_force_with_uncertainty(pot::Potential, positions::AbstractVector{<:Real},
                                          atomic_numbers::AbstractVector{<:Integer},
                                          box::AbstractVector{<:Real}=zeros(9))
    pos = Vector{Float64}(positions)
    z = Vector{Cint}(atomic_numbers)
    cell = Vector{Float64}(box)
    length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    n = length(z)
    length(pos) == 3 * n || throw(ArgumentError("positions must have length 3 * n_atoms"))
    forces = Vector{Float64}(undef, 3 * n)
    energy = Ref{Cdouble}(0.0)
    e_rms = Ref{Cdouble}(0.0)
    f_rms = Ref{Cdouble}(0.0)
    _reset_cb!(pot.cb)
    status = GC.@preserve pot pos z forces cell begin
        ccall((:gpr_potential_force_with_uncertainty, lib[]), Cint,
              (Ptr{Cvoid}, Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
              handle(pot), Clong(n), pos, z, forces, energy, e_rms, f_rms, cell)
    end
    pot.cb.failed && _throw_callback_error(pot.cb, status)
    check(status)
    return (energy=energy[], forces=forces, energy_noise_rms=e_rms[], force_noise_rms=f_rms[])
end

function _neb_config(; mode=nothing, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    cfg = ccall((:gpr_neb_config_defaults, lib[]), NebConfig, ())
    mode === nothing || (cfg = with(cfg; mode=Cint(mode)))
    max_outer_iter === nothing || (cfg = with(cfg; max_outer_iter=Cint(max_outer_iter)))
    conv_tol === nothing || (cfg = with(cfg; conv_tol=Cdouble(conv_tol)))
    verbose === nothing || (cfg = with(cfg; verbose=Cint(verbose)))
    return cfg
end

function _endpoints(reactant, product)
    initial = Vector{Float64}(reactant)
    final = Vector{Float64}(product)
    length(initial) == length(final) && !isempty(initial) ||
        throw(ArgumentError("reactant and product must be non-empty and the same length"))
    return initial, final
end

function _consume_neb(path::Ptr{Cvoid}, n_coords::Int)
    try
        report = Ref(with(zero_struct(NebReport); struct_size=sizeof(NebReport)))
        status_rep = GC.@preserve report begin
            ccall((:gpr_neb_result_report, lib[]), Cint,
                  (Ptr{Cvoid}, Ptr{NebReport}),
                  path, Base.unsafe_convert(Ptr{NebReport}, report))
        end
        check(status_rep)
        n_images = Int(ccall((:gpr_neb_result_n_images, lib[]), Cint, (Ptr{Cvoid},), path))
        energies = Vector{Float64}(undef, n_images)
        check(ccall((:gpr_neb_result_all_energies, lib[]), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Cint), path, energies, Cint(n_images)))
        positions = Vector{Vector{Float64}}(undef, n_images)
        for image in 1:n_images
            column = Vector{Float64}(undef, n_coords)
            check(ccall((:gpr_neb_result_image_positions, lib[]), Cint,
                        (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint),
                        path, Cint(image - 1), column, Cint(n_coords)))
            positions[image] = column
        end
        filled = report[]
        barrier = ccall((:gpr_neb_result_barrier, lib[]), Cdouble, (Ptr{Cvoid},), path)
        # Also query the scalar result accessors directly for full C API coverage.
        res_conv = ccall((:gpr_neb_result_converged, lib[]), Cint, (Ptr{Cvoid},), path) != 0
        res_status = Int(ccall((:gpr_neb_result_convergence_status, lib[]), Cint, (Ptr{Cvoid},), path))
        res_calls = Int(ccall((:gpr_neb_result_oracle_calls, lib[]), Cint, (Ptr{Cvoid},), path))
        res_iters = Int(ccall((:gpr_neb_result_outer_iterations, lib[]), Cint, (Ptr{Cvoid},), path))
        res_max_img = Int(ccall((:gpr_neb_result_max_energy_image, lib[]), Cint, (Ptr{Cvoid},), path))
        e0 = Ref{Cdouble}(0.0)
        check(ccall((:gpr_neb_result_image_energy, lib[]), Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}), path, Cint(0), e0))
        return (
            converged=filled.converged != 0 && res_conv,
            convergence_status=res_status,
            gp_used=filled.gp_used != 0,
            max_energy_image=res_max_img,
            n_images=n_images,
            energies=energies,
            positions=positions,
            barrier=barrier,
            reverse_barrier=filled.reverse_barrier,
            oracle_calls=Int(filled.oracle_calls),
            oracle_calls_raw=res_calls,
            oracle_calls_to_convergence=Int(filled.oracle_calls_to_convergence),
            callback_calls=Int(filled.callback_calls),
            hyperparameter_refits=Int(filled.hyperparameter_refits),
            dimer_ran=filled.dimer_ran != 0,
            dimer_converged=filled.dimer_converged != 0,
            dimer_oracle_calls=Int(filled.dimer_oracle_calls),
            mmf_bursts=Int(filled.mmf_bursts),
            n_certificate_calls=Int(filled.n_certificate_calls),
            index=Int(filled.index),
            certified=filled.certified != 0,
            outer_iterations=res_iters,
            image0_energy=e0[],
        )
    finally
        ccall((:gpr_neb_result_destroy, lib[]), Cvoid, (Ptr{Cvoid},), path)
    end
end

function _run_oracle(body, oracle)
    callback = Callback(oracle)
    path = C_NULL
    try
        path = GC.@preserve callback begin
            body(pointer_from_objref(callback))
        end
        if callback.failed
            st = ccall((:gpr_last_status, lib[]), Cint, ())
            _throw_callback_error(callback, st)
        end
        res = check_ptr(path)
        path = C_NULL
        return res
    finally
        if path != C_NULL
            ccall((:gpr_neb_result_destroy, lib[]), Cvoid, (Ptr{Cvoid},), path)
        end
    end
end

function _finish_neb_potential(pot::Potential, path::Ptr{Cvoid})
    try
        if pot.cb.failed
            st = ccall((:gpr_last_status, lib[]), Cint, ())
            _throw_callback_error(pot.cb, st)
        end
        res = check_ptr(path)
        path = C_NULL
        return res
    finally
        if path != C_NULL
            ccall((:gpr_neb_result_destroy, lib[]), Cvoid, (Ptr{Cvoid},), path)
        end
    end
end

"""
Nudged elastic band through `gpr_neb_search`.

`oracle(positions)` returns `(energy, gradient)`. `mode` is a `NEB_*` code.
A GP mode runs when the coordinate length is three times an atom count.
Any other length raises `GPRidgeError` with the C message.
"""
function neb_search(oracle, reactant, product; n_images::Integer,
                    mode=nothing, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    initial, final = _endpoints(reactant, product)
    cfg = _neb_config(; mode, max_outer_iter, conv_tol, verbose)
    pref = Ref(cfg)
    path = _run_oracle(oracle) do user_data
        GC.@preserve initial final pref begin
            ccall((:gpr_neb_search, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}),
                  oracle_c[], user_data, initial, final, Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref))
        end
    end
    return _consume_neb(path, length(initial))
end

"""Local band through `gpr_neb_search_local`. Every coordinate moves."""
function neb_search_local(oracle, reactant, product; n_images::Integer,
                          max_outer_iter=nothing, conv_tol=nothing, verbose=nothing,
                          initial_sweep=nothing, inner_max=nothing, refit_iters=nothing)
    initial, final = _endpoints(reactant, product)
    cfg = _neb_config(; max_outer_iter, conv_tol, verbose)
    local_cfg = ccall((:gpr_local_band_config_defaults, lib[]), LocalBandConfig, ())
    initial_sweep === nothing || (local_cfg = with(local_cfg; initial_sweep=Cint(initial_sweep)))
    inner_max === nothing || (local_cfg = with(local_cfg; inner_max=Cint(inner_max)))
    refit_iters === nothing || (local_cfg = with(local_cfg; refit_iters=Cint(refit_iters)))
    pref = Ref(cfg)
    local_ref = Ref(local_cfg)
    path = _run_oracle(oracle) do user_data
        GC.@preserve initial final pref local_ref begin
            ccall((:gpr_neb_search_local, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                   Cint, Cint, Ptr{NebConfig}, Ptr{LocalBandConfig}),
                  oracle_c[], user_data, Ptr{Cvoid}(0), Ptr{Cdouble}(0),
                  initial, final, Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref),
                  Base.unsafe_convert(Ptr{LocalBandConfig}, local_ref))
        end
    end
    return _consume_neb(path, length(initial))
end

"""Periodic local band through `gpr_neb_search_periodic`. The local config is NULL."""
function neb_search_periodic(oracle, atoms::Atoms, box, reactant, product; n_images::Integer,
                             fmax=nothing, steps=nothing, verbose=nothing, convergence_norm=nothing)
    initial, final = _endpoints(reactant, product)
    cell = Vector{Float64}(box)
    length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    band = ccall((:gpr_periodic_band_config_defaults, lib[]), PeriodicBandConfig, ())
    fmax === nothing || (band = with(band; fmax=Cdouble(fmax)))
    steps === nothing || (band = with(band; steps=Cint(steps)))
    verbose === nothing || (band = with(band; verbose=Cint(verbose)))
    convergence_norm === nothing || (band = with(band; convergence_norm=Cint(convergence_norm)))
    pref = Ref(band)
    path = _run_oracle(oracle) do user_data
        GC.@preserve initial final cell pref begin
            ccall((:gpr_neb_search_periodic, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                   Cint, Cint, Ptr{PeriodicBandConfig}, Ptr{LocalBandConfig}),
                  oracle_c[], user_data, handle(atoms), cell, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{PeriodicBandConfig}, pref),
                  Ptr{LocalBandConfig}(0))
        end
    end
    return _consume_neb(path, length(initial))
end

function dimer_stop_name(stop::Integer)
    index = Int(stop) + 1
    1 <= index <= length(DIMER_STOP_NAMES) || return "unknown"
    return DIMER_STOP_NAMES[index]
end

"""
Dimer search through `gpr_dimer_search_report`.

`force(positions, atomic_numbers)` returns `(energy, forces)`.
"""
function dimer_search(force, atoms::Atoms, positions, orientation;
                      force_tol=nothing, report_level=nothing)
    initial = Vector{Float64}(positions)
    orient = Vector{Float64}(orientation)
    length(initial) == length(orient) && !isempty(initial) ||
        throw(ArgumentError("positions and orientation must be non-empty and the same length"))
    cfg = ccall((:gpr_dimer_config_defaults, lib[]), DimerConfig, ())
    force_tol === nothing || (cfg = with(cfg; T_dimer=Cdouble(force_tol)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    pref = Ref(cfg)
    saddle = Vector{Float64}(undef, length(initial))
    orient_out = Vector{Float64}(undef, length(initial))
    energy = Ref{Cdouble}()
    report = Ref(with(zero_struct(DimerReport); struct_size=sizeof(DimerReport)))
    callback = Callback(force)
    status = GC.@preserve callback initial orient pref saddle orient_out report begin
        pot = ccall((:gpr_potential_from_force, lib[]), Ptr{Cvoid},
                    (Ptr{Cvoid}, Ptr{Cvoid}),
                    force_c[], pointer_from_objref(callback))
        pot == C_NULL && throw_status(ccall((:gpr_last_status, lib[]), Cint, ()))
        try
            ccall((:gpr_dimer_search_report, lib[]), Cint,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerReport}),
                  pot, handle(atoms), initial, orient,
                  Base.unsafe_convert(Ptr{DimerConfig}, pref),
                  Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
                  saddle, energy, orient_out,
                  Base.unsafe_convert(Ptr{DimerReport}, report))
        finally
            ccall((:gpr_potential_destroy, lib[]), Cvoid, (Ptr{Cvoid},), pot)
        end
    end
    callback.failed && _throw_callback_error(callback, status)
    check(status)
    filled = report[]
    return (
        converged=filled.converged != 0,
        stop=Int(filled.stop),
        stop_name=dimer_stop_name(filled.stop),
        curvature=filled.curvature,
        final_force_norm=filled.final_force_norm,
        n_force_calls=Int(filled.n_force_calls),
        n_gp_calls=Int(filled.n_gp_calls),
        n_iterations=Int(filled.n_iterations),
        max_oracle_calls=Int(filled.max_oracle_calls),
        energy=energy[],
        energy_zero_level=filled.energy_zero_level,
        certificate_step=filled.certificate_step,
        n_certificate_calls=Int(filled.n_certificate_calls),
        certified=filled.certified != 0,
        positions=saddle,
        orientation=orient_out,
    )
end

function neb_request_index_certificate(enable::Bool, step::Real=0.0)
    check(ccall((:gpr_neb_request_index_certificate, lib[]), Cint,
                (Cint, Cdouble), Cint(enable ? 1 : 0), Cdouble(step)))
    return nothing
end

function neb_request_sidpp(enable::Bool)
    check(ccall((:gpr_neb_request_sidpp, lib[]), Cint, (Cint,),
                Cint(enable ? 1 : 0)))
    return nothing
end

function neb_search_potential(pot::Potential, atomic_numbers::AbstractVector{<:Integer},
                              box::AbstractVector{<:Real}, reactant, product;
                              n_images::Integer, mode=nothing, max_outer_iter=nothing,
                              conv_tol=nothing, verbose=nothing)
    initial, final = _endpoints(reactant, product)
    z = Vector{Cint}(atomic_numbers)
    cell = Vector{Float64}(box)
    length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    cfg = _neb_config(; mode, max_outer_iter, conv_tol, verbose)
    pref = Ref(cfg)
    _reset_cb!(pot.cb)
    path = GC.@preserve pot z cell initial final pref begin
        p = ccall((:gpr_neb_search_potential, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                   Cint, Cint, Ptr{NebConfig}),
                  handle(pot), z, cell, initial, final, Cint(length(initial)),
                  Cint(n_images), Base.unsafe_convert(Ptr{NebConfig}, pref))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

function neb_search_gp(oracle, atoms::Atoms, reactant, product; n_images::Integer,
                       model::Union{ModelConfig, Nothing}=nothing,
                       mode=NEB_GP_OIE, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    initial, final = _endpoints(reactant, product)
    cfg = _neb_config(; mode, max_outer_iter, conv_tol, verbose)
    pref = Ref(cfg)
    mref = model === nothing ? nothing : Ref(model)
    mptr = mref === nothing ? Ptr{ModelConfig}(0) : Base.unsafe_convert(Ptr{ModelConfig}, mref)
    path = _run_oracle(oracle) do user_data
        GC.@preserve initial final pref mref begin
            ccall((:gpr_neb_search_gp, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{ModelConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}),
                  oracle_c[], user_data, handle(atoms), mptr, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref))
        end
    end
    return _consume_neb(path, length(initial))
end

function neb_search_gp_potential(pot::Potential, atoms::Atoms, reactant, product;
                                 n_images::Integer, box=nothing,
                                 model::Union{ModelConfig, Nothing}=nothing,
                                 mode=NEB_GP_OIE, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    initial, final = _endpoints(reactant, product)
    cell = box === nothing ? nothing : Vector{Float64}(box)
    cell === nothing || length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    cfg = _neb_config(; mode, max_outer_iter, conv_tol, verbose)
    pref = Ref(cfg)
    mref = model === nothing ? nothing : Ref(model)
    mptr = mref === nothing ? Ptr{ModelConfig}(0) : Base.unsafe_convert(Ptr{ModelConfig}, mref)
    bptr = cell === nothing ? Ptr{Cdouble}(0) : pointer(cell)
    _reset_cb!(pot.cb)
    path = GC.@preserve pot cell initial final pref mref begin
        p = ccall((:gpr_neb_search_gp_potential, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{ModelConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}),
                  handle(pot), handle(atoms), bptr, mptr, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

function neb_search_local_potential(pot::Potential, atomic_numbers, reactant, product;
                                    n_images::Integer, box=nothing, atoms::Union{Atoms, Nothing}=nothing,
                                    max_outer_iter=nothing, conv_tol=nothing, verbose=nothing,
                                    initial_sweep=nothing, inner_max=nothing, refit_iters=nothing)
    initial, final = _endpoints(reactant, product)
    z = atomic_numbers === nothing ? nothing : Vector{Cint}(atomic_numbers)
    cell = box === nothing ? nothing : Vector{Float64}(box)
    cell === nothing || length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    cfg = _neb_config(; max_outer_iter, conv_tol, verbose)
    local_cfg = local_band_config_defaults()
    initial_sweep === nothing || (local_cfg = with(local_cfg; initial_sweep=Cint(initial_sweep)))
    inner_max === nothing || (local_cfg = with(local_cfg; inner_max=Cint(inner_max)))
    refit_iters === nothing || (local_cfg = with(local_cfg; refit_iters=Cint(refit_iters)))
    pref = Ref(cfg); lref = Ref(local_cfg)
    zptr = z === nothing ? Ptr{Cint}(0) : pointer(z)
    bptr = cell === nothing ? Ptr{Cdouble}(0) : pointer(cell)
    aptr = atoms === nothing ? Ptr{Cvoid}(0) : handle(atoms)
    _reset_cb!(pot.cb)
    path = GC.@preserve pot z cell initial final pref lref begin
        p = ccall((:gpr_neb_search_local_potential, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cvoid},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}, Ptr{LocalBandConfig}),
                  handle(pot), zptr, bptr, aptr, initial, final, Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref),
                  Base.unsafe_convert(Ptr{LocalBandConfig}, lref))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

function neb_search_periodic_potential(pot::Potential, atomic_numbers, box, reactant, product;
                                       n_images::Integer, atoms::Union{Atoms, Nothing}=nothing,
                                       fmax=nothing, steps=nothing, verbose=nothing, convergence_norm=nothing)
    initial, final = _endpoints(reactant, product)
    z = atomic_numbers === nothing ? nothing : Vector{Cint}(atomic_numbers)
    cell = box === nothing ? nothing : Vector{Float64}(box)
    cell === nothing || length(cell) == 9 || throw(ArgumentError("box must have 9 entries"))
    band = periodic_band_config_defaults()
    fmax === nothing || (band = with(band; fmax=Cdouble(fmax)))
    steps === nothing || (band = with(band; steps=Cint(steps)))
    verbose === nothing || (band = with(band; verbose=Cint(verbose)))
    convergence_norm === nothing || (band = with(band; convergence_norm=Cint(convergence_norm)))
    pref = Ref(band)
    zptr = z === nothing ? Ptr{Cint}(0) : pointer(z)
    bptr = cell === nothing ? Ptr{Cdouble}(0) : pointer(cell)
    aptr = atoms === nothing ? Ptr{Cvoid}(0) : handle(atoms)
    _reset_cb!(pot.cb)
    path = GC.@preserve pot z cell initial final pref begin
        p = ccall((:gpr_neb_search_periodic_potential, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cvoid},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{PeriodicBandConfig}, Ptr{LocalBandConfig}),
                  handle(pot), zptr, bptr, aptr, initial, final, Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{PeriodicBandConfig}, pref), Ptr{LocalBandConfig}(0))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

function ocineb_search(oracle, atoms::Atoms, reactant, product; n_images::Integer,
                       model::Union{ModelConfig, Nothing}=nothing,
                       oci::Union{OciNebConfig, Nothing}=nothing,
                       mode=NEB_GP_OIE, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    initial, final = _endpoints(reactant, product)
    cfg = _neb_config(; mode, max_outer_iter, conv_tol, verbose)
    pref = Ref(cfg)
    mref = model === nothing ? nothing : Ref(model)
    oref = oci === nothing ? nothing : Ref(oci)
    mptr = mref === nothing ? Ptr{ModelConfig}(0) : Base.unsafe_convert(Ptr{ModelConfig}, mref)
    optr = oref === nothing ? Ptr{OciNebConfig}(0) : Base.unsafe_convert(Ptr{OciNebConfig}, oref)
    path = _run_oracle(oracle) do user_data
        GC.@preserve initial final pref mref oref begin
            ccall((:gpr_ocineb_search, lib[]), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{ModelConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}, Ptr{OciNebConfig}),
                  oracle_c[], user_data, handle(atoms), mptr, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref), optr)
        end
    end
    return _consume_neb(path, length(initial))
end

function minimize(oracle, x_init::AbstractVector{<:Real}, atoms::Atoms;
                  conv_tol=nothing, max_iter=nothing, max_oracle_calls=nothing, verbose=nothing)
    r0 = Vector{Float64}(x_init)
    n_coords = length(r0)
    cfg = minimize_config_defaults()
    conv_tol === nothing || (cfg = with(cfg; conv_tol=Cdouble(conv_tol)))
    max_iter === nothing || (cfg = with(cfg; max_iter=Cint(max_iter)))
    max_oracle_calls === nothing || (cfg = with(cfg; max_oracle_calls=Cint(max_oracle_calls)))
    verbose === nothing || (cfg = with(cfg; verbose=Cint(verbose)))
    pref = Ref(cfg)
    r_final = Vector{Float64}(undef, n_coords)
    g_final = Vector{Float64}(undef, n_coords)
    e_final = Ref{Cdouble}(0.0)
    conv = Ref{Cint}(0)
    ncalls = Ref{Cint}(0)
    cb = Callback(oracle)
    status = GC.@preserve cb r0 pref r_final g_final e_final conv ncalls begin
        ccall((:gpr_minimize, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint, Ptr{Cvoid}, Ptr{MinimizeConfig},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}),
              oracle_c[], pointer_from_objref(cb), r0, Cint(n_coords), handle(atoms),
              Base.unsafe_convert(Ptr{MinimizeConfig}, pref),
              r_final, e_final, g_final, conv, ncalls)
    end
    cb.failed && _throw_callback_error(cb, status)
    check(status)
    return (x_final=r_final, e_final=e_final[], g_final=g_final,
            converged=conv[] != 0, oracle_calls=Int(ncalls[]))
end

function dimer_search_raw(force, atoms::Atoms, positions, orientation;
                          force_tol=nothing, report_level=nothing)
    initial = Vector{Float64}(positions)
    orient = Vector{Float64}(orientation)
    cfg = dimer_config_defaults()
    force_tol === nothing || (cfg = with(cfg; T_dimer=Cdouble(force_tol)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    pref = Ref(cfg)
    saddle = Vector{Float64}(undef, length(initial))
    orient_out = Vector{Float64}(undef, length(initial))
    energy = Ref{Cdouble}(0.0)
    curvature = Ref{Cdouble}(0.0)
    nfc = Ref{Cint}(0)
    ngc = Ref{Cint}(0)
    cb = Callback(force)
    status = GC.@preserve cb initial orient pref saddle orient_out energy curvature nfc ngc begin
        ccall((:gpr_dimer_search, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}),
              force_c[], pointer_from_objref(cb), handle(atoms), initial, orient,
              Base.unsafe_convert(Ptr{DimerConfig}, pref),
              Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
              saddle, energy, orient_out, curvature, nfc, ngc)
    end
    cb.failed && _throw_callback_error(cb, status)
    check(status)
    return (positions=saddle, energy=energy[], orientation=orient_out,
            curvature=curvature[], n_force_calls=Int(nfc[]), n_gp_calls=Int(ngc[]))
end

function dimer_search_potential(pot::Potential, atoms::Atoms, positions, orientation;
                                force_tol=nothing, report_level=nothing)
    initial = Vector{Float64}(positions)
    orient = Vector{Float64}(orientation)
    cfg = dimer_config_defaults()
    force_tol === nothing || (cfg = with(cfg; T_dimer=Cdouble(force_tol)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    pref = Ref(cfg)
    saddle = Vector{Float64}(undef, length(initial))
    orient_out = Vector{Float64}(undef, length(initial))
    energy = Ref{Cdouble}(0.0)
    curvature = Ref{Cdouble}(0.0)
    nfc = Ref{Cint}(0)
    ngc = Ref{Cint}(0)
    _reset_cb!(pot.cb)
    status = GC.@preserve pot initial orient pref saddle orient_out energy curvature nfc ngc begin
        ccall((:gpr_dimer_search_potential, lib[]), Cint,
              (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}),
              handle(pot), handle(atoms), initial, orient,
              Base.unsafe_convert(Ptr{DimerConfig}, pref),
              Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
              saddle, energy, orient_out, curvature, nfc, ngc)
    end
    pot.cb.failed && _throw_callback_error(pot.cb, status)
    check(status)
    return (positions=saddle, energy=energy[], orientation=orient_out,
            curvature=curvature[], n_force_calls=Int(nfc[]), n_gp_calls=Int(ngc[]))
end

mutable struct KernelHandle
    ptr::Ptr{Cvoid}
    function KernelHandle(ptr::Ptr{Cvoid})
        ptr == C_NULL && _throw_last_error()
        obj = new(ptr)
        finalizer(obj) do k
            k.ptr != C_NULL && ccall((:gpr_kernel_destroy, lib), Cvoid, (Ptr{Cvoid},), k.ptr)
            k.ptr = C_NULL
        end
        return obj
    end
end

mutable struct PriorHandle
    ptr::Ptr{Cvoid}
    function PriorHandle(ptr::Ptr{Cvoid})
        ptr == C_NULL && _throw_last_error()
        obj = new(ptr)
        finalizer(obj) do p
            p.ptr != C_NULL && ccall((:gpr_prior_destroy, lib), Cvoid, (Ptr{Cvoid},), p.ptr)
            p.ptr = C_NULL
        end
        return obj
    end
end

mutable struct KohHandle
    ptr::Ptr{Cvoid}
    function KohHandle(ptr::Ptr{Cvoid})
        ptr == C_NULL && _throw_last_error()
        obj = new(ptr)
        finalizer(obj) do h
            h.ptr != C_NULL && ccall((:gpr_koh_destroy, lib), Cvoid, (Ptr{Cvoid},), h.ptr)
            h.ptr = C_NULL
        end
        return obj
    end
end

mutable struct CommitteeHandle
    ptr::Ptr{Cvoid}
    function CommitteeHandle(ptr::Ptr{Cvoid})
        ptr == C_NULL && _throw_last_error()
        obj = new(ptr)
        finalizer(obj) do c
            c.ptr != C_NULL && ccall((:gpr_committee_destroy, lib), Cvoid, (Ptr{Cvoid},), c.ptr)
            c.ptr = C_NULL
        end
        return obj
    end
end

function kernel_squared_exponential(lengths::AbstractVector{<:Real}, variance::Real=1.0)
    v = Vector{Float64}(lengths)
    KernelHandle(ccall((:gpr_kernel_squared_exponential, lib), Ptr{Cvoid},
                       (Ptr{Cdouble}, Cint, Cdouble), v, Cint(length(v)), Cdouble(variance)))
end

function kernel_matern52(lengths::AbstractVector{<:Real}, variance::Real=1.0)
    v = Vector{Float64}(lengths)
    KernelHandle(ccall((:gpr_kernel_matern52, lib), Ptr{Cvoid},
                       (Ptr{Cdouble}, Cint, Cdouble), v, Cint(length(v)), Cdouble(variance)))
end

kernel_constant(variance::Real, dimension::Integer=-1) =
    KernelHandle(ccall((:gpr_kernel_constant, lib), Ptr{Cvoid}, (Cdouble, Cint), Cdouble(variance), Cint(dimension)))

function kernel_linear(variances::AbstractVector{<:Real}; offset::Union{Nothing,AbstractVector{<:Real}}=nothing)
    v = Vector{Float64}(variances)
    off = offset === nothing ? C_NULL : Vector{Float64}(offset)
    KernelHandle(ccall((:gpr_kernel_linear, lib), Ptr{Cvoid},
                       (Ptr{Cdouble}, Ptr{Cdouble}, Cint), v, off, Cint(length(v))))
end

kernel_sum(left::KernelHandle, right::KernelHandle) =
    KernelHandle(ccall((:gpr_kernel_sum, lib), Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}), left.ptr, right.ptr))

kernel_product(left::KernelHandle, right::KernelHandle) =
    KernelHandle(ccall((:gpr_kernel_product, lib), Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}), left.ptr, right.ptr))

kernel_scale(scale::Real, k::KernelHandle) =
    KernelHandle(ccall((:gpr_kernel_scale, lib), Ptr{Cvoid}, (Cdouble, Ptr{Cvoid}), Cdouble(scale), k.ptr))

function kernel_active_dims(k::KernelHandle, dims::AbstractVector{<:Integer}, ambient_dim::Integer=-1)
    d = Vector{Cint}(dims)
    KernelHandle(ccall((:gpr_kernel_active_dims, lib), Ptr{Cvoid},
                       (Ptr{Cvoid}, Ptr{Cint}, Cint, Cint), k.ptr, d, Cint(length(d)), Cint(ambient_dim)))
end

kernel_species_active_dims(k::KernelHandle, atoms::Atoms, atomic_number::Integer) =
    KernelHandle(ccall((:gpr_kernel_species_active_dims, lib), Ptr{Cvoid},
                       (Ptr{Cvoid}, Ptr{Cvoid}, Cint), k.ptr, handle(atoms), Cint(atomic_number)))

kernel_warp_raw(k::KernelHandle, warp_fn::Ptr{Cvoid}, user::Ptr{Cvoid}=C_NULL) =
    KernelHandle(ccall((:gpr_kernel_warp, lib), Ptr{Cvoid},
                       (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), k.ptr, warp_fn, user))

kernel_change_of_variables_raw(k::KernelHandle, n_in::Integer, n_feat::Integer, feat_fn::Ptr{Cvoid}, user::Ptr{Cvoid}=C_NULL) =
    KernelHandle(ccall((:gpr_kernel_change_of_variables, lib), Ptr{Cvoid},
                       (Ptr{Cvoid}, Cint, Cint, Ptr{Cvoid}, Ptr{Cvoid}),
                       k.ptr, Cint(n_in), Cint(n_feat), feat_fn, user))

kernel_inverse_distance(k::KernelHandle, atoms::Atoms) =
    KernelHandle(ccall((:gpr_kernel_inverse_distance, lib), Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}), k.ptr, handle(atoms)))

kernel_invariant_swap(k::KernelHandle, i::Integer, j::Integer, dim::Integer) =
    KernelHandle(ccall((:gpr_kernel_invariant_swap, lib), Ptr{Cvoid},
                       (Ptr{Cvoid}, Cint, Cint, Cint), k.ptr, Cint(i), Cint(j), Cint(dim)))

function kernel_periodize(k::KernelHandle, shifts::AbstractVector{<:Real}, n_shifts::Integer, dim::Integer)
    s = Vector{Float64}(shifts)
    KernelHandle(ccall((:gpr_kernel_periodize, lib), Ptr{Cvoid},
                       (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Cint), k.ptr, s, Cint(n_shifts), Cint(dim)))
end

function kernel_covariance(k::KernelHandle, left::AbstractVector{<:Real}, n_left::Integer,
                           right::AbstractVector{<:Real}, n_right::Integer, n_cols::Integer;
                           left_channel::Integer=-1, right_channel::Integer=-1)
    l = Vector{Float64}(left)
    r = Vector{Float64}(right)
    out = Vector{Float64}(undef, n_left * n_right)
    status = ccall((:gpr_kernel_covariance_checked, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cdouble}, Csize_t, Cint, Cint, Cint, Cint, Ptr{Cdouble}, Csize_t),
                   k.ptr, l, Csize_t(length(l)), Cint(n_left), r, Csize_t(length(r)), Cint(n_right),
                   Cint(n_cols), Cint(left_channel), Cint(right_channel), out, Csize_t(length(out)))
    check(status)
    return out
end

prior_mean_constant(val::Real) =
    PriorHandle(ccall((:gpr_prior_mean_constant, lib), Ptr{Cvoid}, (Cdouble,), Cdouble(val)))

function prior_mean_linear(slope::AbstractVector{<:Real}, intercept::Real=0.0)
    s = Vector{Float64}(slope)
    PriorHandle(ccall((:gpr_prior_mean_linear, lib), Ptr{Cvoid},
                      (Ptr{Cdouble}, Cint, Cdouble), s, Cint(length(s)), Cdouble(intercept)))
end

prior_mean_rgpot(backend::AbstractString, scale::Real=1.0) =
    PriorHandle(ccall((:gpr_prior_mean_rgpot, lib), Ptr{Cvoid}, (Cstring, Cdouble), String(backend), Cdouble(scale)))

prior_mean_potential(pot::Potential, atoms::Atoms, scale::Real=1.0) =
    PriorHandle(ccall((:gpr_prior_mean_potential, lib), Ptr{Cvoid},
                      (Ptr{Cvoid}, Ptr{Cvoid}, Cdouble), handle(pot), handle(atoms), Cdouble(scale)))

prior_multifidelity(rho::Real, low::KernelHandle, delta::KernelHandle) =
    PriorHandle(ccall((:gpr_prior_multifidelity, lib), Ptr{Cvoid},
                      (Cdouble, Ptr{Cvoid}, Ptr{Cvoid}), Cdouble(rho), low.ptr, delta.ptr))

prior_with_kernel(p::PriorHandle, k::KernelHandle) =
    PriorHandle(ccall((:gpr_prior_with_kernel, lib), Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}), p.ptr, k.ptr))

function model_set_prior!(model::Model, p::PriorHandle)
    check(ccall((:gpr_model_set_prior, lib), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), handle(model), p.ptr))
    return nothing
end

function model_set_prior_merge!(model::Model, name::AbstractString)
    check(ccall((:gpr_model_set_prior_merge, lib), Cint, (Ptr{Cvoid}, Cstring), handle(model), String(name)))
    return nothing
end

function prior_multifidelity_covariance(p::PriorHandle, lf::Integer, rf::Integer,
                                        left::AbstractVector{<:Real}, n_left::Integer,
                                        right::AbstractVector{<:Real}, n_right::Integer, n_cols::Integer;
                                        left_channel::Integer=-1, right_channel::Integer=-1)
    l = Vector{Float64}(left)
    r = Vector{Float64}(right)
    out = Vector{Float64}(undef, n_left * n_right)
    status = ccall((:gpr_prior_multifidelity_covariance_checked, lib), Cint,
                   (Ptr{Cvoid}, Cint, Cint, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cdouble}, Csize_t, Cint, Cint, Cint, Cint, Ptr{Cdouble}, Csize_t),
                   p.ptr, Cint(lf), Cint(rf), l, Csize_t(length(l)), Cint(n_left),
                   r, Csize_t(length(r)), Cint(n_right), Cint(n_cols),
                   Cint(left_channel), Cint(right_channel), out, Csize_t(length(out)))
    check(status)
    return out
end

function prior_merge_experts(rule::Integer, means::AbstractVector{<:Real}, variances::AbstractVector{<:Real};
                             beta::Union{Nothing,AbstractVector{<:Real}}=nothing,
                             prior_mean::Real=0.0, prior_variance::Real=1.0)
    m = Vector{Float64}(means)
    v = Vector{Float64}(variances)
    b = beta === nothing ? C_NULL : Vector{Float64}(beta)
    blen = beta === nothing ? Csize_t(0) : Csize_t(length(beta))
    mo = Ref{Cdouble}(0.0)
    vo = Ref{Cdouble}(0.0)
    status = ccall((:gpr_prior_merge_experts_checked, lib), Cint,
                   (Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cdouble, Cdouble, Ptr{Cdouble}, Ptr{Cdouble}),
                   Cint(rule), m, Csize_t(length(m)), v, Csize_t(length(v)), b, blen, Cint(length(m)),
                   Cdouble(prior_mean), Cdouble(prior_variance), mo, vo)
    check(status)
    return (mean=mo[], variance=vo[])
end

function prior_learn_expert_weights(targets::AbstractVector{<:Real}, expert_means::AbstractVector{<:Real},
                                    expert_variances::AbstractVector{<:Real}, n_obs::Integer, n_experts::Integer)
    t = Vector{Float64}(targets)
    em = Vector{Float64}(expert_means)
    ev = Vector{Float64}(expert_variances)
    out = Vector{Float64}(undef, n_experts)
    status = ccall((:gpr_prior_learn_expert_weights_checked, lib), Cint,
                   (Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble}, Csize_t),
                   t, Csize_t(length(t)), em, Csize_t(length(em)), ev, Csize_t(length(ev)),
                   Cint(n_obs), Cint(n_experts), out, Csize_t(length(out)))
    check(status)
    return out
end

koh_create(; low_kernel::Integer=GPR_KOH_KERNEL_SE, discrepancy_kernel::Integer=GPR_KOH_KERNEL_SE,
           ard::Bool=false, learn_rho::Bool=true, learn_noise::Bool=false,
           rho::Real=1.0, low_noise_var::Real=1e-8, high_noise_var::Real=1e-8) =
    KohHandle(ccall((:gpr_koh_create, lib), Ptr{Cvoid},
                    (Cint, Cint, Cint, Cint, Cint, Cdouble, Cdouble, Cdouble),
                    Cint(low_kernel), Cint(discrepancy_kernel), Cint(ard), Cint(learn_rho),
                    Cint(learn_noise), Cdouble(rho), Cdouble(low_noise_var), Cdouble(high_noise_var)))

function koh_fit!(koh::KohHandle, xl::AbstractVector{<:Real}, el::AbstractVector{<:Real}, n_low::Integer,
                  xh::AbstractVector{<:Real}, eh::AbstractVector{<:Real}, n_high::Integer, n_dims::Integer;
                  optimize::Bool=true)
    xl_v, el_v = Vector{Float64}(xl), Vector{Float64}(el)
    xh_v, eh_v = Vector{Float64}(xh), Vector{Float64}(eh)
    status = ccall((:gpr_koh_fit_checked, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                    Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint, Cint),
                   koh.ptr, xl_v, Csize_t(length(xl_v)), el_v, Csize_t(length(el_v)), C_NULL, Csize_t(0), Cint(n_low),
                   xh_v, Csize_t(length(xh_v)), eh_v, Csize_t(length(eh_v)), C_NULL, Csize_t(0), Cint(n_high),
                   Cint(n_dims), Cint(optimize))
    check(status)
    return nothing
end

function koh_fit_surface!(koh::KohHandle, low_prior::PriorHandle, atoms::Union{Nothing,Atoms},
                          xh::AbstractVector{<:Real}, eh::AbstractVector{<:Real}, n_high::Integer, n_dims::Integer;
                          optimize::Bool=true)
    xh_v, eh_v = Vector{Float64}(xh), Vector{Float64}(eh)
    at = atoms === nothing ? C_NULL : handle(atoms)
    status = ccall((:gpr_koh_fit_surface_checked, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint, Cint),
                   koh.ptr, low_prior.ptr, at, xh_v, Csize_t(length(xh_v)), eh_v, Csize_t(length(eh_v)),
                   C_NULL, Csize_t(0), Cint(n_high), Cint(n_dims), Cint(optimize))
    check(status)
    return nothing
end

function koh_predict(koh::KohHandle, queries::AbstractVector{<:Real}, n_queries::Integer, n_dims::Integer)
    q = Vector{Float64}(queries)
    em = Vector{Float64}(undef, n_queries)
    ev = Vector{Float64}(undef, n_queries)
    status = ccall((:gpr_koh_predict_checked, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
                   koh.ptr, q, Csize_t(length(q)), Cint(n_queries), Cint(n_dims),
                   em, Csize_t(n_queries), ev, Csize_t(n_queries), C_NULL, Csize_t(0), C_NULL, Csize_t(0))
    check(status)
    return (mean=em, variance=ev)
end

function koh_rho(koh::KohHandle)
    r = Ref{Cdouble}(0.0)
    check(ccall((:gpr_koh_get_rho, lib), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), koh.ptr, r))
    return r[]
end

function committee_create(rule::Integer=GPR_EXPERT_RBCM; weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    w = weights === nothing ? C_NULL : Vector{Float64}(weights)
    nw = weights === nothing ? 0 : length(weights)
    CommitteeHandle(ccall((:gpr_committee_create, lib), Ptr{Cvoid},
                          (Cint, Ptr{Cdouble}, Csize_t, Cint), Cint(rule), w, Csize_t(nw), Cint(nw)))
end

function committee_add_model!(c::CommitteeHandle, model::Model)
    check(ccall((:gpr_committee_add_model, lib), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), c.ptr, handle(model)))
    return nothing
end

function committee_predict(c::CommitteeHandle, query::AbstractVector{<:Real})
    rq = Vector{Float64}(query)
    nd = length(rq)
    e = Ref{Cdouble}(0.0)
    ev = Ref{Cdouble}(0.0)
    g = Vector{Float64}(undef, nd)
    gv = Vector{Float64}(undef, nd)
    status = ccall((:gpr_committee_predict_checked, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
                   c.ptr, rq, Csize_t(nd), Cint(nd), e, ev, g, Csize_t(nd), gv, Csize_t(nd))
    check(status)
    return (energy=e[], energy_variance=ev[], gradient=g, gradient_variance=gv)
end
