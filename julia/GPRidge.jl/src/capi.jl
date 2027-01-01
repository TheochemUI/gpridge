"""C ABI major required by this package."""
const GPR_C_ABI_MAJOR = 2
const GPR_C_ABI_MINOR = 1
@doc "C API constant `GPR_C_ABI_MINOR`, the minor ABI version this package was written against." GPR_C_ABI_MINOR

# Status codes
"""C API constant `GPR_SUCCESS`, value 0."""
const GPR_SUCCESS = Cint(0)
"""C API constant `GPR_ERR_NULL_HANDLE`, value -1."""
const GPR_ERR_NULL_HANDLE = Cint(-1)
"""C API constant `GPR_ERR_INVALID_ARG`, value -2."""
const GPR_ERR_INVALID_ARG = Cint(-2)
"""C API constant `GPR_ERR_NOT_TRAINED`, value -3."""
const GPR_ERR_NOT_TRAINED = Cint(-3)
"""Memory allocation failed."""
const GPR_ERR_ALLOC = Cint(-4)
"""C API constant `GPR_ERR_CHOLESKY`, value -5."""
const GPR_ERR_CHOLESKY = Cint(-5)
"""C API constant `GPR_ERR_OPTIMIZER`, value -6."""
const GPR_ERR_OPTIMIZER = Cint(-6)
"""C API constant `GPR_ERR_NOT_CONVERGED`, value -7."""
const GPR_ERR_NOT_CONVERGED = Cint(-7)
"""C API constant `GPR_ERR_SIZE_LIMIT`, value -8."""
const GPR_ERR_SIZE_LIMIT = Cint(-8)
"""C API constant `GPR_ERR_ORACLE`, value -9."""
const GPR_ERR_ORACLE = Cint(-9)
"""C API constant `GPR_ERR_UNSUPPORTED`, value -10."""
const GPR_ERR_UNSUPPORTED = Cint(-10)
"""ABI 1.1: header and library disagree."""
const GPR_ERR_ABI = Cint(-11)
"""ABI 1.20: a query's posterior energy std exceeds the caller's threshold."""
const GPR_ERR_OUT_OF_SUPPORT = Cint(-12)
"""ABI 1.20: inputs that must share a unit were computed in different ones."""
const GPR_ERR_UNIT_MISMATCH = Cint(-13)
"""C API constant `GPR_ERR_INTERNAL`, value -99."""
const GPR_ERR_INTERNAL = Cint(-99)

# Model types (gpr_model_type_t)
"""Gaussian Process."""
const GPR_MODEL_GP = Cint(0)
"""Student-t Process."""
const GPR_MODEL_TP = Cint(1)

# Bayesian quadrature kernels and hyperparameter treatments (ABI 1.17)
"""C API constant `GPR_BQ_KERNEL_SE`, value 0."""
const GPR_BQ_KERNEL_SE = Cint(0)
"""C API constant `GPR_BQ_KERNEL_MATERN32_PRODUCT`, value 1."""
const GPR_BQ_KERNEL_MATERN32_PRODUCT = Cint(1)
"""C API constant `GPR_BQ_KERNEL_MATERN52_PRODUCT`, value 2."""
const GPR_BQ_KERNEL_MATERN52_PRODUCT = Cint(2)
"""C API constant `GPR_BQ_KERNEL_MATERN32_ISOTROPIC`, value 3."""
const GPR_BQ_KERNEL_MATERN32_ISOTROPIC = Cint(3)
"""C API constant `GPR_BQ_KERNEL_MATERN52_ISOTROPIC`, value 4."""
const GPR_BQ_KERNEL_MATERN52_ISOTROPIC = Cint(4)
"""C API constant `GPR_BQ_HYPER_FIXED`, value 0."""
const GPR_BQ_HYPER_FIXED = Cint(0)
"""C API constant `GPR_BQ_HYPER_ML`, value 1."""
const GPR_BQ_HYPER_ML = Cint(1)
"""C API constant `GPR_BQ_HYPER_MAP`, value 2."""
const GPR_BQ_HYPER_MAP = Cint(2)
"""C API constant `GPR_BQ_HYPER_TP_MARGINAL`, value 3."""
const GPR_BQ_HYPER_TP_MARGINAL = Cint(3)
"""C API constant `GPR_BQ_HYPER_MARGINALIZED`, value 4."""
const GPR_BQ_HYPER_MARGINALIZED = Cint(4)
"""C API constant `GPR_BQ_MEASURE_LEBESGUE_BOX`, value 0."""
const GPR_BQ_MEASURE_LEBESGUE_BOX = Cint(0)
"""C API constant `GPR_BQ_MEASURE_UNIFORM_BOX`, value 1."""
const GPR_BQ_MEASURE_UNIFORM_BOX = Cint(1)
"""C API constant `GPR_BQ_MEASURE_GAUSSIAN`, value 2."""
const GPR_BQ_MEASURE_GAUSSIAN = Cint(2)
"""C API constant `GPR_BQ_BASIS_FOLLOW_CONFIG`, value -1."""
const GPR_BQ_BASIS_FOLLOW_CONFIG = Cint(-1)
"""C API constant `GPR_BQ_BASIS_NONE`, value 0."""
const GPR_BQ_BASIS_NONE = Cint(0)
"""C API constant `GPR_BQ_BASIS_CONSTANT`, value 1."""
const GPR_BQ_BASIS_CONSTANT = Cint(1)
"""C API constant `GPR_BQ_BASIS_AFFINE`, value 2."""
const GPR_BQ_BASIS_AFFINE = Cint(2)
"""C API constant `GPR_PSEARCH_AXIS_LINEAR`, value 0."""
const GPR_PSEARCH_AXIS_LINEAR = Cint(0)
"""C API constant `GPR_PSEARCH_AXIS_LOG`, value 1."""
const GPR_PSEARCH_AXIS_LOG = Cint(1)
"""C API constant `GPR_PSEARCH_AXIS_INTEGER`, value 2."""
const GPR_PSEARCH_AXIS_INTEGER = Cint(2)

# Optimization algorithms (gpridge_alg_t)
"""Scaled conjugate gradient (default)."""
const GPR_OPT_SCG = Cint(0)
"""C API constant `GPR_OPT_FACTORIZED`, value 2."""
const GPR_OPT_FACTORIZED = Cint(2)

# Posterior solver on ModelConfig.use_hssvd_backend. Zero keeps HS-SVD.
"""Unset. Keeps the library HS-SVD default."""
const GPR_HSSVD_BACKEND_DEFAULT = Cint(0)
"""HS-SVD stable-basis posterior."""
const GPR_HSSVD_BACKEND_HSSVD = Cint(1)
"""Cholesky posterior."""
const GPR_HSSVD_BACKEND_CHOLESKY = Cint(2)

# NEB modes (gpr_neb_mode_t)
"""C API constant `NEB_STANDARD`, value 0."""
const NEB_STANDARD = Cint(0)
"""C API constant `NEB_AIE`, value 1."""
const NEB_AIE = Cint(1)
"""C API constant `NEB_OIE`, value 2."""
const NEB_OIE = Cint(2)
"""C API constant `NEB_GP_AIE`, value 3."""
const NEB_GP_AIE = Cint(3)
"""C API constant `NEB_GP_OIE`, value 4."""
const NEB_GP_OIE = Cint(4)
"""C API constant `NEB_GP_LOCAL`, value 5."""
const NEB_GP_LOCAL = Cint(5)
"""Alias of `NEB_STANDARD`."""
const GPR_NEB_STANDARD = NEB_STANDARD
"""Alias of `NEB_AIE`."""
const GPR_NEB_AIE = NEB_AIE
"""Alias of `NEB_OIE`."""
const GPR_NEB_OIE = NEB_OIE
"""Alias of `NEB_GP_AIE`."""
const GPR_NEB_GP_AIE = NEB_GP_AIE
"""Alias of `NEB_GP_OIE`."""
const GPR_NEB_GP_OIE = NEB_GP_OIE
"""Alias of `NEB_GP_LOCAL`."""
const GPR_NEB_GP_LOCAL = NEB_GP_LOCAL

# Acquisition strategies (gpr_acquisition_t)
"""C API constant `GPR_ACQ_MAX_VARIANCE`, value 0."""
const GPR_ACQ_MAX_VARIANCE = Cint(0)
"""C API constant `GPR_ACQ_MAX_FORCE`, value 1."""
const GPR_ACQ_MAX_FORCE = Cint(1)
"""C API constant `GPR_ACQ_UCB`, value 2."""
const GPR_ACQ_UCB = Cint(2)
"""C API constant `GPR_ACQ_THOMPSON`, value 3."""
const GPR_ACQ_THOMPSON = Cint(3)
"""C API constant `GPR_ACQ_IMSPE`, value 4."""
const GPR_ACQ_IMSPE = Cint(4)
"""C API constant `GPR_ACQ_EI`, value 5."""
const GPR_ACQ_EI = Cint(5)
"""C API constant `GPR_ACQ_PRIORITY_CASCADE`, value 6."""
const GPR_ACQ_PRIORITY_CASCADE = Cint(6)
"""C API constant `GPR_ACQ_TPE`, value 7."""
const GPR_ACQ_TPE = Cint(7)
"""C API constant `GPR_ACQ_PSBAX`, value 8."""
const GPR_ACQ_PSBAX = Cint(8)

# Convergence norms (gpr_conv_norm_t)
"""C API constant `NORM_L2`, value 0."""
const NORM_L2 = Cint(0)
"""C API constant `NORM_LINF`, value 1."""
const NORM_LINF = Cint(1)
"""C API constant `NORM_MAX_ATOM`, value 2."""
const NORM_MAX_ATOM = Cint(2)
"""Alias of `NORM_L2`."""
const GPR_NORM_L2 = NORM_L2
"""Alias of `NORM_LINF`."""
const GPR_NORM_LINF = NORM_LINF
"""Alias of `NORM_MAX_ATOM`."""
const GPR_NORM_MAX_ATOM = NORM_MAX_ATOM

# Distance metrics (gpr_distance_metric_t)
"""C API constant `GPR_DIST_MAX_1D_LOG`, value 0."""
const GPR_DIST_MAX_1D_LOG = Cint(0)
"""C API constant `GPR_DIST_RMSD`, value 1."""
const GPR_DIST_RMSD = Cint(1)
"""C API constant `GPR_DIST_EMD`, value 2."""
const GPR_DIST_EMD = Cint(2)

# Uncertainty modes (gpr_uncertainty_mode_t)
"""C API constant `GPR_UQ_MAP`, value 0."""
const GPR_UQ_MAP = Cint(0)
"""C API constant `GPR_UQ_BMA`, value 1."""
const GPR_UQ_BMA = Cint(1)
"""C API constant `GPR_UQ_LAPLACE`, value 2."""
const GPR_UQ_LAPLACE = Cint(2)
"""C API constant `GPR_UQ_EB`, value 3."""
const GPR_UQ_EB = Cint(3)
"""C API constant `GPR_UQ_SVGD`, value 4."""
const GPR_UQ_SVGD = Cint(4)
"""C API constant `GPR_UQ_LAPLACE_SLICE`, value 5."""
const GPR_UQ_LAPLACE_SLICE = Cint(5)

# Hyperparameter mode / objective
"""C API constant `GPR_HOPT_SCG`, value 0."""
const GPR_HOPT_SCG = Cint(0)
"""C API constant `GPR_HOPT_INLA`, value 1."""
const GPR_HOPT_INLA = Cint(1)
"""C API constant `GPR_HOPT_MAP_LBFGS`, value 2."""
const GPR_HOPT_MAP_LBFGS = Cint(2)
"""C API constant `GPR_HOPT_RGMIN_SCG`, value 3."""
const GPR_HOPT_RGMIN_SCG = Cint(3)
"""C API constant `GPR_HOPT_RGMIN_OPT`, value 4."""
const GPR_HOPT_RGMIN_OPT = Cint(4)
"""C API constant `GPR_HOBJ_NLML`, value 0."""
const GPR_HOBJ_NLML = Cint(0)
"""C API constant `GPR_HOBJ_LOO`, value 1."""
const GPR_HOBJ_LOO = Cint(1)

# Periodic band initial path (gpr_periodic_band_initial_t)
"""C API constant `GPR_PERIODIC_BAND_LINEAR`, value 0."""
const GPR_PERIODIC_BAND_LINEAR = Cint(0)
"""C API constant `GPR_PERIODIC_BAND_IDPP`, value 1."""
const GPR_PERIODIC_BAND_IDPP = Cint(1)
"""C API constant `GPR_PERIODIC_BAND_SIDPP`, value 2."""
const GPR_PERIODIC_BAND_SIDPP = Cint(2)

# Dimer stop reasons (gpr_dimer_stop_t)
"""C API constant `GPR_DIMER_STOP_UNSPECIFIED`, value 0."""
const GPR_DIMER_STOP_UNSPECIFIED = Cint(0)
"""C API constant `GPR_DIMER_STOP_FORCE_CONVERGED`, value 1."""
const GPR_DIMER_STOP_FORCE_CONVERGED = Cint(1)
"""C API constant `GPR_DIMER_STOP_MEASURED_NON_DESCENT`, value 2."""
const GPR_DIMER_STOP_MEASURED_NON_DESCENT = Cint(2)
"""C API constant `GPR_DIMER_STOP_DEGENERATE_PROBE`, value 3."""
const GPR_DIMER_STOP_DEGENERATE_PROBE = Cint(3)
"""C API constant `GPR_DIMER_STOP_UNINFORMATIVE_ROTATION`, value 4."""
const GPR_DIMER_STOP_UNINFORMATIVE_ROTATION = Cint(4)
"""C API constant `GPR_DIMER_STOP_ALIGNMENT_LOSS`, value 5."""
const GPR_DIMER_STOP_ALIGNMENT_LOSS = Cint(5)
"""C API constant `GPR_DIMER_STOP_ITERATION_BUDGET`, value 6."""
const GPR_DIMER_STOP_ITERATION_BUDGET = Cint(6)
"""C API constant `GPR_DIMER_STOP_INTERATOMIC_COLLAPSE`, value 7."""
const GPR_DIMER_STOP_INTERATOMIC_COLLAPSE = Cint(7)
"""C API constant `GPR_DIMER_STOP_INVALID_ATOMS`, value 8."""
const GPR_DIMER_STOP_INVALID_ATOMS = Cint(8)
"""C API constant `GPR_DIMER_STOP_ORACLE_BUDGET`, value 9."""
const GPR_DIMER_STOP_ORACLE_BUDGET = Cint(9)
"""C API constant `GPR_DIMER_STOP_INVALID_PARAMETERS`, value 10."""
const GPR_DIMER_STOP_INVALID_PARAMETERS = Cint(10)
"""C API constant `GPR_DIMER_STOP_MEASURED_INDEX_ZERO`, value 11."""
const GPR_DIMER_STOP_MEASURED_INDEX_ZERO = Cint(11)
"""C API constant `GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP`, value 12."""
const GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP = Cint(12)

# NEB convergence status (gpr_neb_status_t)
"""C API constant `GPR_NEB_NOT_CONVERGED`, value 0."""
const GPR_NEB_NOT_CONVERGED = Cint(0)
"""Climbing-image force below conv_tol."""
const GPR_NEB_FORCE_TOLERANCE = Cint(1)
"""Force at the resolution of the model."""
const GPR_NEB_MODEL_NOISE_FLOOR = Cint(2)

# Unit tags of the derivative primitives (ABI 1.20); labels only
"""C API constant `GPR_ENERGY_UNIT_NATIVE`, value 0. Energy unit tag; nothing is converted."""
const GPR_ENERGY_UNIT_NATIVE = Cint(0)
"""C API constant `GPR_ENERGY_UNIT_EV`, value 1. Energy unit tag; nothing is converted."""
const GPR_ENERGY_UNIT_EV = Cint(1)
"""C API constant `GPR_ENERGY_UNIT_HARTREE`, value 2. Energy unit tag; nothing is converted."""
const GPR_ENERGY_UNIT_HARTREE = Cint(2)
"""C API constant `GPR_ENERGY_UNIT_KCAL_PER_MOL`, value 3. Energy unit tag; nothing is converted."""
const GPR_ENERGY_UNIT_KCAL_PER_MOL = Cint(3)
"""C API constant `GPR_ENERGY_UNIT_KJ_PER_MOL`, value 4. Energy unit tag; nothing is converted."""
const GPR_ENERGY_UNIT_KJ_PER_MOL = Cint(4)
"""C API constant `GPR_LENGTH_UNIT_NATIVE`, value 0. Length unit tag; nothing is converted."""
const GPR_LENGTH_UNIT_NATIVE = Cint(0)
"""C API constant `GPR_LENGTH_UNIT_ANGSTROM`, value 1. Length unit tag; nothing is converted."""
const GPR_LENGTH_UNIT_ANGSTROM = Cint(1)
"""C API constant `GPR_LENGTH_UNIT_BOHR`, value 2. Length unit tag; nothing is converted."""
const GPR_LENGTH_UNIT_BOHR = Cint(2)
"""C API constant `GPR_LENGTH_UNIT_NANOMETER`, value 3. Length unit tag; nothing is converted."""
const GPR_LENGTH_UNIT_NANOMETER = Cint(3)

# Harmonic prefactors (gpr_htst_*_t, ABI 1.20)
"""C API constant `GPR_HTST_REFINED`, value 0. GP posterior-mean Hessian, corrected by oracle actions."""
const GPR_HTST_REFINED = Cint(0)
"""C API constant `GPR_HTST_MEASURED`, value 1. Full central-difference Hessian of the oracle."""
const GPR_HTST_MEASURED = Cint(1)
"""C API constant `GPR_HTST_SURROGATE`, value 2. GP posterior-mean Hessian alone, with no oracle call."""
const GPR_HTST_SURROGATE = Cint(2)
"""C API constant `GPR_HTST_MINIMUM`, value 0. Stationary point with no negative mode expected."""
const GPR_HTST_MINIMUM = Cint(0)
"""C API constant `GPR_HTST_SADDLE`, value 1. Stationary point with one negative mode expected."""
const GPR_HTST_SADDLE = Cint(1)
"""C API constant `GPR_HTST_OK`, value 0. The half converged and has the kind's index."""
const GPR_HTST_OK = Cint(0)
"""C API constant `GPR_HTST_NOT_CONVERGED`, value 1. The measurement budget was spent first."""
const GPR_HTST_NOT_CONVERGED = Cint(1)
"""C API constant `GPR_HTST_WRONG_INDEX`, value 2. Negative or singular modes are not the kind's."""
const GPR_HTST_WRONG_INDEX = Cint(2)
"""C API constant `GPR_HTST_UNAVAILABLE`, value 3. No Hessian could be formed, or its spectrum is not representable."""
const GPR_HTST_UNAVAILABLE = Cint(3)
"""C API constant `GPR_HTST_SOURCE_REFINED`, value 0. Hessian from the refined GP mode."""
const GPR_HTST_SOURCE_REFINED = Cint(0)
"""C API constant `GPR_HTST_SOURCE_MEASURED`, value 1. Hessian from the full oracle difference."""
const GPR_HTST_SOURCE_MEASURED = Cint(1)
"""C API constant `GPR_HTST_SOURCE_STENCIL`, value 2. Hessian from a search's measured index stencil."""
const GPR_HTST_SOURCE_STENCIL = Cint(2)
"""C API constant `GPR_HTST_SOURCE_SURROGATE`, value 3. Hessian from the GP posterior mean alone."""
const GPR_HTST_SOURCE_SURROGATE = Cint(3)
"""C API constant `GPR_HTST_SOURCE_CONDITIONED`, value 4. Caller-supplied Hessian on the model."""
const GPR_HTST_SOURCE_CONDITIONED = Cint(4)
"""C API constant `GPR_HTST_REACTANT`, value 0. NEB R_initial, or the minimizer's result."""
const GPR_HTST_REACTANT = Cint(0)
"""C API constant `GPR_HTST_TRANSITION`, value 1. The band's climbing image."""
const GPR_HTST_TRANSITION = Cint(1)
"""C API constant `GPR_HTST_PRODUCT`, value 2. NEB R_final."""
const GPR_HTST_PRODUCT = Cint(2)
"""sqrt(eV / (Angstrom^2 amu)) in rad/s, for `HtstOptions.omega_scale`."""
const GPR_HTST_OMEGA_EV_ANGSTROM_AMU = 9.82269385e13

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

"""A failed `libgpridge` call. `message` is `gpr_last_error_message()`."""
struct GPRidgeError <: Exception
    status::Cint
    status_name::String
    message::String
end

function Base.showerror(io::IO, err::GPRidgeError)
    print(io, err.status_name, ": ", err.message)
end

function throw_status(status::Integer)
    message = unsafe_string(ccall((:gpr_last_error_message, lib), Ptr{Cchar}, ()))
    name = unsafe_string(ccall((:gpr_status_name, lib), Ptr{Cchar}, (Cint,), Cint(status)))
    throw(GPRidgeError(Cint(status), name, message))
end

function check(status::Integer)
    Int(status) == 0 || throw_status(status)
    return nothing
end

function check_ptr(ptr::Ptr)
    ptr == C_NULL || return ptr
    throw_status(ccall((:gpr_last_status, lib), Cint, ()))
end

"""The `libgpridge` version string."""
version() = unsafe_string(ccall((:gpr_version, lib), Ptr{Cchar}, ()))

"""Raise `GPRidgeError` unless the loaded library implements this ABI."""
function abi_check()
    status = ccall((:gpr_abi_check, lib), Cint, (Cint, Cint),
                   Cint(GPR_C_ABI_MAJOR), Cint(GPR_C_ABI_MINOR))
    check(status)
    return nothing
end

"""
The same string as gpr_last_error (ABI 1.6). Fortran and the other bindings
call this name.
"""
last_error_message() = unsafe_string(ccall((:gpr_last_error_message, lib), Ptr{Cchar}, ()))

"""Thread-local error message from last failing call."""
last_error() = unsafe_string(ccall((:gpr_last_error, lib), Ptr{Cchar}, ()))

"""
Copy of the thread-local error message. Returns `(length, text)`, the
message length without the terminator and the copied text. A capacity of
0 returns the length and an empty string.
"""
function last_error_copy(capacity::Integer)
    cap = Csize_t(max(0, Int(capacity)))
    if cap == 0
        len = ccall((:gpr_last_error_copy, lib), Csize_t, (Ptr{Cchar}, Csize_t), C_NULL, 0)
        return (Int(len), "")
    end
    buf = Vector{UInt8}(undef, Int(cap))
    len = ccall((:gpr_last_error_copy, lib), Csize_t, (Ptr{UInt8}, Csize_t), buf, cap)
    nul = findfirst(==(0x00), buf)
    text = nul === nothing ? String(buf) : String(buf[1:(nul - 1)])
    return (Int(len), text)
end

"""
Status of the last call on this thread that failed (ABI 1.1), like errno: a
constructor that returns NULL leaves its reason here.
"""
last_status() = Int(ccall((:gpr_last_status, lib), Cint, ()))

"""Version components."""
function version_components()
    maj = Ref{Cint}(0)
    min = Ref{Cint}(0)
    pat = Ref{Cint}(0)
    ccall((:gpr_version_components, lib), Cvoid, (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}), maj, min, pat)
    return (Int(maj[]), Int(min[]), Int(pat[]))
end

"""ABI version of the loaded library."""
function abi_version()
    maj = Ref{Cint}(0)
    min = Ref{Cint}(0)
    ccall((:gpr_abi_version, lib), Cvoid, (Ptr{Cint}, Ptr{Cint}), maj, min)
    return (Int(maj[]), Int(min[]))
end

"""Short static name of a status code ("GPR_ERR_ORACLE")."""
status_name(status::Integer) =
    unsafe_string(ccall((:gpr_status_name, lib), Ptr{Cchar}, (Cint,), Cint(status)))

"""
Returns a static C string naming the compiled linalg backend: "slate",
"scalapack", "kokkos", "cusolver", "cholmod", "stdpar", or "eigen".
"""
backend_name() = unsafe_string(ccall((:gpr_backend_name, lib), Ptr{Cchar}, ()))

"""
True if the compiled linalg backend requires MPI to be initialised before
any GPR call (for example ScaLAPACK).
"""
backend_requires_mpi() = ccall((:gpr_backend_requires_mpi, lib), Cint, ()) != 0

"""True if MPI_Init has been called on this process (queries MPI_Initialized)."""
mpi_initialized() = ccall((:gpr_mpi_initialized, lib), Cint, ()) != 0

"""
Returns the MPI rank in MPI_COMM_WORLD on this process, or 0 if MPI is not
initialised / not compiled in.
"""
mpi_world_rank() = Int(ccall((:gpr_mpi_world_rank, lib), Cint, ()))

"""
Returns the MPI size of MPI_COMM_WORLD on this process, or 1 if MPI is not
initialised / not compiled in.
"""
mpi_world_size() = Int(ccall((:gpr_mpi_world_size, lib), Cint, ()))

"""Returns the OpenMP thread budget for this process (omp_get_max_threads)."""
omp_max_threads() = Int(ccall((:gpr_omp_max_threads, lib), Cint, ()))

"""Set the tile and panel worker budget per rank (>= 1)."""
function set_linalg_threads(threads::Integer)
    check(ccall((:gpr_set_linalg_threads, lib), Cint, (Cint,), Cint(threads)))
    return nothing
end

"""
Select the product the training matrices use. NULL or "" selects the native
backend; "scheme2:fp64[...]" or "scheme2:int8[...]" an in-process Scheme II
engine (options :moduli=N :bits=B :provider=mkl|onednn|builtin
:library=PATH, :provider=cuda for the device engine); any other string is
the path of a library implementing gpr_training_product_*_v1.
"""
function set_training_product(spec::AbstractString)
    check(ccall((:gpr_set_training_product, lib), Cint, (Cstring,), spec))
    return nothing
end

"""Thread-local rgpot potential used as the residual prior mean. Empty clears it."""
function set_prior_mean_potential(spec::AbstractString)
    check(ccall((:gpr_set_prior_mean_potential, lib[]), Cint, (Cstring,), spec))
    return nothing
end

"""True when a Scheme II engine or a product library is selected."""
training_product_configured() = ccall((:gpr_training_product_configured, lib), Cint, ()) != 0

"""
Check that the AOTInductor model package at path (a .pt2) runs on this
host's CPU before anything loads it.
"""
function check_model_package(path::AbstractString)
    check(ccall((:gpr_check_model_package, lib), Cint, (Cstring,), path))
    return nothing
end

"""Zero the train-phase walls. The next train or predict accumulates into a fresh sample."""
train_phase_reset() = ccall((:gpr_train_phase_reset, lib), Cvoid, ())

"""Read the walls accumulated since the last reset."""
function train_phase_read()
    fac = Ref{Cdouble}(0.0); sol = Ref{Cdouble}(0.0); eig = Ref{Cdouble}(0.0)
    ker = Ref{Cdouble}(0.0); hes = Ref{Cdouble}(0.0)
    ccall((:gpr_train_phase_read, lib), Cvoid,
          (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
          fac, sol, eig, ker, hes)
    return (factor_s=fac[], solve_s=sol[], eigen_s=eig[], kernel_s=ker[], hessian_s=hes[])
end

"""Read the leaves that sit beside the five train walls."""
function train_phase_read_leaves()
    setup = Ref{Cdouble}(0.0); desc = Ref{Cdouble}(0.0); post = Ref{Cdouble}(0.0)
    sub = Ref{Cdouble}(0.0); obj = Ref{Cdouble}(0.0); cond = Ref{Cdouble}(0.0)
    cache = Ref{Cdouble}(0.0); curv = Ref{Cdouble}(0.0); en = Ref{Cdouble}(0.0)
    sched = Ref{Cdouble}(0.0)
    ccall((:gpr_train_phase_read_leaves, lib), Cvoid,
          (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
           Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
          setup, desc, post, sub, obj, cond, cache, curv, en, sched)
    return (setup_s=setup[], descriptor_s=desc[], posterior_s=post[], subset_s=sub[],
            objective_s=obj[], condition_s=cond[], cache_s=cache[],
            curvature_s=curv[], energy_s=en[], schedule_s=sched[])
end

"""Default atoms configuration."""
atoms_config_defaults() = ccall((:gpr_atoms_config_defaults, lib), AtomsConfig, ())
"""Convenience: N identical moving atoms, one pair type."""
atoms_simple_config(n::Integer) = ccall((:gpr_atoms_simple, lib), AtomsConfig, (Cint,), Cint(n))
"""Library defaults of every gpr_model_config_t field."""
model_config_defaults() = ccall((:gpr_model_config_defaults, lib), ModelConfig, ())
"""Library defaults of every gpr_dimer_config_t field."""
dimer_config_defaults() = ccall((:gpr_dimer_config_defaults, lib), DimerConfig, ())
"""Library defaults of every gpr_neb_config_t field."""
neb_config_defaults() = ccall((:gpr_neb_config_defaults, lib), NebConfig, ())
"""Library defaults of every gpr_local_band_config_t field (ABI 1.6)."""
local_band_config_defaults() = ccall((:gpr_local_band_config_defaults, lib), LocalBandConfig, ())
"""Library defaults of every gpr_periodic_band_config_t field (ABI 1.7)."""
periodic_band_config_defaults() = ccall((:gpr_periodic_band_config_defaults, lib), PeriodicBandConfig, ())
"""Library defaults of every gpr_minimize_config_t field."""
minimize_config_defaults() = ccall((:gpr_minimize_config_defaults, lib), MinimizeConfig, ())
"""Library defaults of every gpr_ocineb_config_t field (ABI 1.2)."""
ocineb_config_defaults() = ccall((:gpr_ocineb_config_defaults, lib), OciNebConfig, ())
"""
Defaults: one dimension, squared-exponential kernel, marginalized
hyperparameters, constant mean profile, jitter 1e-12.
"""
bq_config_defaults() = ccall((:gpr_bq_config_defaults, lib), BQConfig, ())

"""Julia handle for `gpr_atoms_t`."""
mutable struct Atoms
    ptr::Ptr{Cvoid}
    function Atoms(ptr::Ptr{Cvoid})
        obj = new(check_ptr(ptr))
        finalizer(destroy!, obj)
        return obj
    end
end

"""Julia handle for `gpr_model_t`."""
mutable struct Model
    ptr::Ptr{Cvoid}
    function Model(ptr::Ptr{Cvoid})
        obj = new(check_ptr(ptr))
        finalizer(destroy!, obj)
        return obj
    end
end

"""Julia handle for `gpr_bq_t`."""
mutable struct BayesianQuadrature
    ptr::Ptr{Cvoid}
    function BayesianQuadrature(config::BQConfig=bq_config_defaults())
        ref = Ref(config)
        ptr = GC.@preserve ref ccall((:gpr_bq_create, lib), Ptr{Cvoid},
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
    ccall((:gpr_atoms_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

function destroy!(model::Model)
    ptr = model.ptr
    ptr == C_NULL && return nothing
    model.ptr = C_NULL
    ccall((:gpr_model_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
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
    ccall((:gpr_bq_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

"""Replace the configuration and drop every observation and any stored integration box."""
function bq_reset!(bq::BayesianQuadrature, config::BQConfig=bq_config_defaults())
    ref = Ref(config)
    check(GC.@preserve ref bq ccall((:gpr_bq_reset, lib), Cint,
                                 (Ptr{Cvoid}, Ptr{BQConfig}), handle(bq), ref))
    return bq
end

"""Input dimension of the configuration."""
bq_dimension(bq::BayesianQuadrature) =
    GC.@preserve bq Int(ccall((:gpr_bq_dimension, lib), Cint, (Ptr{Cvoid},), handle(bq)))
"""Number of stored observations."""
bq_n_observations(bq::BayesianQuadrature) =
    GC.@preserve bq Int(ccall((:gpr_bq_n_observations, lib), Cint, (Ptr{Cvoid},), handle(bq)))
"""Number of length scales: `dimension` when the configuration is ARD, otherwise 1."""
bq_n_lengthscales(bq::BayesianQuadrature) =
    GC.@preserve bq Int(ccall((:gpr_bq_n_lengthscales, lib), Cint, (Ptr{Cvoid},), handle(bq)))

function _ints(values, n::Int, what::AbstractString)
    values === nothing && return nothing
    out = Vector{Cint}(values)
    length(out) == n || throw(ArgumentError("$what must have length $n"))
    return out
end

"""`n` identical moving atoms."""
function atoms_simple(n::Integer)
    ptr = ccall((:gpr_atoms_create_simple, lib), Ptr{Cvoid}, (Cint,), Cint(n))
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
    cfg = ccall((:gpr_atoms_config_defaults, lib), AtomsConfig, ())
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
            ccall((:gpr_atoms_create, lib), Ptr{Cvoid}, (Ptr{AtomsConfig},),
                  Base.unsafe_convert(Ptr{AtomsConfig}, pref))
        end
        return Atoms(ptr)
    end
end

"""Number of moving (non-frozen) atoms."""
atoms_n_moving(atoms::Atoms) =
    GC.@preserve atoms Int(ccall((:gpr_atoms_n_moving, lib), Cint, (Ptr{Cvoid},), handle(atoms)))

"""Number of pair types."""
atoms_n_pairtypes(atoms::Atoms) =
    GC.@preserve atoms Int(ccall((:gpr_atoms_n_pairtypes, lib), Cint, (Ptr{Cvoid},), handle(atoms)))

"""Create a GP or TP model. Failure raises `GPRidgeError`."""
function model_create(type::Integer=GPR_MODEL_GP)
    ptr = ccall((:gpr_model_create, lib), Ptr{Cvoid}, (Cint,), Cint(type))
    return Model(ptr)
end

# true and false select HSSVD and CHOLESKY. Any other integer reaches the C API
# unchanged as a gpr_hssvd_backend_t, so the library refuses values outside it.
hssvd_selection(enabled::Bool) =
    enabled ? GPR_HSSVD_BACKEND_HSSVD : GPR_HSSVD_BACKEND_CHOLESKY
hssvd_selection(selection::Integer) = Cint(selection)

"""Initialize model with configuration and atom setup."""
function model_init(model::Model, atoms::Atoms; max_iter=nothing, report_level=nothing,
                    use_hssvd_backend=nothing)
    cfg = ccall((:gpr_model_config_defaults, lib), ModelConfig, ())
    max_iter === nothing || (cfg = with(cfg; max_iter=Cint(max_iter)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    use_hssvd_backend === nothing ||
        (cfg = with(cfg; use_hssvd_backend=hssvd_selection(use_hssvd_backend)))
    pref = Ref(cfg)
    status = GC.@preserve pref begin
        GC.@preserve model atoms ccall((:gpr_model_init, lib), Cint,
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

"""Train on n_obs points and infer the integration box from the training extrema."""
function bq_train!(bq::BayesianQuadrature, X::AbstractMatrix{<:Real},
                   y::AbstractVector{<:Real}, noise_var::AbstractVector{<:Real})
    flat, n, d = row_major(X)
    values = Vector{Float64}(y); noise = Vector{Float64}(noise_var)
    GC.@preserve bq check(ccall((:gpr_bq_train_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint),
                handle(bq), flat, length(flat), values, length(values),
                noise, length(noise), n, d))
    return bq
end

"""
Train and store an explicit integration box. Each lower[d] is finite and
strictly below upper[d], and every training coordinate lies in the closed
interval.
"""
function bq_train_bounded!(bq::BayesianQuadrature, X::AbstractMatrix{<:Real},
                           y::AbstractVector{<:Real},
                           noise_var::AbstractVector{<:Real},
                           lower::AbstractVector{<:Real},
                           upper::AbstractVector{<:Real})
    flat, n, d = row_major(X)
    values = Vector{Float64}(y); noise = Vector{Float64}(noise_var)
    lo = Vector{Float64}(lower); hi = Vector{Float64}(upper)
    GC.@preserve bq check(ccall((:gpr_bq_train_bounded_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble},
                 Csize_t, Cint, Cint),
                handle(bq), flat, length(flat), values, length(values),
                noise, length(noise), lo, length(lo), hi, length(hi), n, d))
    return bq
end

"""Append n_new observations to a trained model."""
function bq_append!(bq::BayesianQuadrature, X::AbstractMatrix{<:Real},
                    y::AbstractVector{<:Real}, noise_var::AbstractVector{<:Real};
                    refit::Bool=false)
    flat, n, d = row_major(X)
    values = Vector{Float64}(y); noise = Vector{Float64}(noise_var)
    GC.@preserve bq check(ccall((:gpr_bq_append_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint, Cint),
                handle(bq), flat, length(flat), values, length(values),
                noise, length(noise), n, d, refit))
    return bq
end

"""
Re-infer the hyperparameters of a trained model with the given treatment,
which then becomes the configured treatment.
"""
function bq_fit_hyperparameters!(bq::BayesianQuadrature, mode::Integer)
    n = bq_n_lengthscales(bq)
    report = Ref(zero_struct(BQFitReport))
    scales = Vector{Float64}(undef, n)
    GC.@preserve bq check(ccall((:gpr_bq_fit_hyperparameters_checked, lib), Cint,
                (Ptr{Cvoid}, Cint, Ptr{BQFitReport}, Ptr{Cdouble}, Csize_t),
                handle(bq), mode, report, scales, length(scales)))
    return (report=report[], lengthscales=scales)
end

"""Copy the current length scales out."""
function bq_lengthscales(bq::BayesianQuadrature)
    out = Vector{Float64}(undef, bq_n_lengthscales(bq))
    GC.@preserve bq check(ccall((:gpr_bq_get_lengthscales_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t), handle(bq), out, length(out)))
    return out
end

"""
Pin the length scales. A trained model is rebuilt with them held and the
signal variance kept at its current value; the observations and the
configured hyperparameter treatment stay unchanged.
"""
function bq_set_lengthscales!(bq::BayesianQuadrature, values)
    out = Vector{Float64}(values)
    GC.@preserve bq check(ccall((:gpr_bq_set_lengthscales_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t), handle(bq), out, length(out)))
    return bq
end

"""Signal variance of the posterior (squared output unit)."""
function bq_magn_sigma2(bq::BayesianQuadrature)
    out = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_get_magn_sigma2, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}), handle(bq), out))
    return out[]
end
"""Extra observation-noise variance added to every observation."""
function bq_extra_sigma2(bq::BayesianQuadrature)
    out = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_get_extra_sigma2, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}), handle(bq), out))
    return out[]
end

"""
Pin the signal variance. A trained model is rebuilt with it held and the
length scales kept (an ARD set stays anisotropic); the configured
hyperparameter treatment stays unchanged.
"""
function bq_set_magn_sigma2!(bq::BayesianQuadrature, value::Real)
    GC.@preserve bq check(ccall((:gpr_bq_set_magn_sigma2, lib), Cint,
                (Ptr{Cvoid}, Cdouble), handle(bq), value))
    return bq
end
"""
Set the extra observation-noise variance. A trained model is refit with its
configured hyperparameter treatment.
"""
function bq_set_extra_sigma2!(bq::BayesianQuadrature, value::Real)
    GC.@preserve bq check(ccall((:gpr_bq_set_extra_sigma2, lib), Cint,
                (Ptr{Cvoid}, Cdouble), handle(bq), value))
    return bq
end

"""Posterior mean and variance at n_queries points."""
function bq_predict(bq::BayesianQuadrature, X::AbstractMatrix{<:Real})
    flat, n, d = row_major(X)
    mean = Vector{Float64}(undef, n); variance = similar(mean)
    GC.@preserve bq check(ccall((:gpr_bq_predict_batch_checked, lib), Cint,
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

"""
Kernel mean z_i = integral over the box [lower, upper] of k(x, X_i) dx
at the rows of `X`.
"""
function bq_kernel_mean(bq::BayesianQuadrature, lower, upper, X::AbstractMatrix{<:Real})
    lo, hi, d = _bq_bounds(lower, upper); flat, n, xd = row_major(X)
    d == xd || throw(ArgumentError("bounds do not match X"))
    z = Vector{Float64}(undef, n)
    GC.@preserve bq check(ccall((:gpr_bq_kernel_mean_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble}, Csize_t),
                handle(bq), lo, length(lo), hi, length(hi), flat, length(flat),
                n, d, z, length(z)))
    return z
end

"""Kernel double integral of k over the box (output unit squared times volume squared)."""
function bq_kernel_double_integral(bq::BayesianQuadrature, lower, upper)
    lo, hi, d = _bq_bounds(lower, upper); out = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_kernel_double_integral_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Ptr{Cdouble}),
                handle(bq), lo, length(lo), hi, length(hi), d, out))
    return out[]
end

"""
Select the Bayes-Sard mean model with a gpr_bq_basis_t value;
GPR_BQ_BASIS_FOLLOW_CONFIG (-1) follows the configuration (`use_prior_mean`:
constant when set, none otherwise).
"""
function bq_set_basis!(bq::BayesianQuadrature, basis::Integer)
    GC.@preserve bq check(ccall((:gpr_bq_set_basis, lib), Cint, (Ptr{Cvoid}, Cint),
                handle(bq), Cint(basis)))
    return bq
end

"""Active basis selection (GPR_BQ_BASIS_FOLLOW_CONFIG until a basis is set)."""
function bq_basis(bq::BayesianQuadrature)
    out = Ref{Cint}(0)
    GC.@preserve bq check(ccall((:gpr_bq_get_basis, lib), Cint, (Ptr{Cvoid}, Ptr{Cint}),
                handle(bq), out))
    return out[]
end

"""Integrate against a Lebesgue box, the uniform probability on that box, or a Gaussian."""
function bq_integrate_measure(bq::BayesianQuadrature, kind::Integer, lower, upper, mean, covariance)
    lo = collect(Cdouble, vec(lower)); hi = collect(Cdouble, vec(upper))
    mu = collect(Cdouble, vec(mean)); cov = collect(Cdouble, vec(covariance))
    d = kind == GPR_BQ_MEASURE_GAUSSIAN ? length(mu) : length(lo)
    integral = Ref{Cdouble}(0); variance = Ref{Cdouble}(0); mass = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_integrate_measure_checked, lib), Cint,
                (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                 Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                handle(bq), Cint(kind), lo, length(lo), hi, length(hi),
                mu, length(mu), cov, length(cov), Cint(d), integral, variance, mass))
    return (integral[], variance[], mass[])
end

"""As gpr_bq_integrate_measure_checked, with the uncertainty split by source."""
function bq_integrate_uncertainty(bq::BayesianQuadrature, kind::Integer, lower, upper, mean, covariance)
    lo = collect(Cdouble, vec(lower)); hi = collect(Cdouble, vec(upper))
    mu = collect(Cdouble, vec(mean)); cov = collect(Cdouble, vec(covariance))
    d = kind == GPR_BQ_MEASURE_GAUSSIAN ? length(mu) : length(lo)
    report = Ref(zero_struct(BQUncertainty))
    GC.@preserve bq check(ccall((:gpr_bq_integrate_uncertainty_checked, lib), Cint,
                (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Ptr{BQUncertainty}),
                handle(bq), Cint(kind), lo, length(lo), hi, length(hi),
                mu, length(mu), cov, length(cov), Cint(d), report))
    return report[]
end

"""
Integral mean and variance over a box. Equivalent to
gpr_bq_integrate_report_checked keeping only mean and variance.
"""
function bq_integrate(bq::BayesianQuadrature, lower, upper)
    lo, hi, d = _bq_bounds(lower, upper)
    mean = Ref{Cdouble}(0); variance = Ref{Cdouble}(0)
    GC.@preserve bq check(ccall((:gpr_bq_integrate_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Ptr{Cdouble}, Ptr{Cdouble}),
                handle(bq), lo, length(lo), hi, length(hi), d, mean, variance))
    return (mean=mean[], variance=variance[])
end

"""Integral over a box with the full decomposition of the variance."""
function bq_integrate_report(bq::BayesianQuadrature, lower, upper)
    lo, hi, d = _bq_bounds(lower, upper); report = Ref(zero_struct(BQIntegralReport))
    GC.@preserve bq check(ccall((:gpr_bq_integrate_report_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                 Cint, Ptr{BQIntegralReport}),
                handle(bq), lo, length(lo), hi, length(hi), d, report))
    return report[]
end

"""
Joint posterior of the integrals over [lower, upper_limits[j]] for n_limits
nested upper limits.
"""
function bq_integrate_cumulative(bq::BayesianQuadrature, lower, upper_limits::AbstractMatrix{<:Real})
    lo = Vector{Float64}(lower); upper, n, d = row_major(upper_limits)
    mean = Vector{Float64}(undef, n); covariance = Vector{Float64}(undef, n*n)
    GC.@preserve bq check(ccall((:gpr_bq_integrate_cumulative_checked, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                 Cint, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
                handle(bq), lo, length(lo), upper, length(upper), n, d,
                mean, length(mean), covariance, length(covariance)))
    return (mean=mean, covariance=permutedims(reshape(covariance, n, n)))
end

"""Draw n_draws joint samples of the cumulative integrals, deterministic in `seed`."""
function bq_sample_cumulative(bq::BayesianQuadrature, lower,
                              upper_limits::AbstractMatrix{<:Real}, n_draws::Integer;
                              seed::UInt64=0)
    lo = Vector{Float64}(lower); upper, n, d = row_major(upper_limits)
    draws = Vector{Float64}(undef, n * n_draws)
    GC.@preserve bq check(ccall((:gpr_bq_sample_cumulative_checked, lib), Cint,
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

"""Variance reduction of the integral from one extra observation at each candidate."""
function bq_candidate_variance_reduction(bq::BayesianQuadrature, lower, upper,
                                         candidates::AbstractMatrix{<:Real},
                                         noise=nothing)
    lo, hi, X, nv, n, d = _bq_candidates(bq, lower, upper, candidates, noise)
    out = Vector{Float64}(undef, n)
    noise_ptr = isempty(nv) ? Ptr{Cdouble}(C_NULL) : pointer(nv)
    GC.@preserve nv bq begin
        check(ccall((:gpr_bq_candidate_variance_reduction_checked, lib), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                     Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint,
                     Ptr{Cdouble}, Csize_t),
                    handle(bq), lo, length(lo), hi, length(hi), X, length(X),
                    noise_ptr, length(nv), n, d, out, length(out)))
    end
    return out
end

"""Greedily choose batch_size candidates, each conditioned on the ones chosen before it."""
function bq_select_batch_candidates(bq::BayesianQuadrature, lower, upper,
                                    candidates::AbstractMatrix{<:Real}, noise,
                                    batch_size::Integer)
    lo, hi, X, nv, n, d = _bq_candidates(bq, lower, upper, candidates, noise)
    selected = Vector{Cint}(undef, batch_size); reductions = Vector{Float64}(undef, batch_size)
    noise_ptr = isempty(nv) ? Ptr{Cdouble}(C_NULL) : pointer(nv)
    GC.@preserve nv bq begin
        check(ccall((:gpr_bq_select_batch_candidates_checked, lib), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                     Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint, Cint,
                     Cint, Ptr{Cint}, Csize_t, Ptr{Cdouble}, Csize_t),
                    handle(bq), lo, length(lo), hi, length(hi), X, length(X),
                    noise_ptr, length(nv), n, d, batch_size, selected,
                    length(selected), reductions, length(reductions)))
    end
    return (indices=Int.(selected), reductions=reductions)
end

"""
Closed-form leave-one-out calibration summary at the given central
probability in (0, 1).
"""
function bq_calibrate_loo(bq::BayesianQuadrature, probability::Real)
    report = Ref(zero_struct(CalibrationReport))
    GC.@preserve bq check(ccall((:gpr_bq_calibrate_loo_checked, lib), Cint,
                (Ptr{Cvoid}, Cdouble, Ptr{CalibrationReport}),
                handle(bq), probability, report))
    return report[]
end

"""As gpr_bq_calibrate_loo_checked, and also write every standardized leave-one-out score."""
function bq_calibrate_loo_scores(bq::BayesianQuadrature, probability::Real)
    scores = Vector{Float64}(undef, bq_n_observations(bq))
    report = Ref(zero_struct(BQLooReport))
    GC.@preserve bq check(ccall((:gpr_bq_calibrate_loo_scores_checked, lib), Cint,
                (Ptr{Cvoid}, Cdouble, Ptr{BQLooReport}, Ptr{Cdouble}, Csize_t),
                handle(bq), probability, report, scores, length(scores)))
    return (report=report[], z_scores=scores[1:Int(report[].z_score_count)])
end

function fes_config_defaults()
    out = Ref{FESConfig}()
    check(ccall((:gpr_fes_config_init, lib), Cint, (Ptr{FESConfig}, Csize_t),
                out, sizeof(FESConfig)))
    return out[]
end

function fes_rate_config_defaults()
    out = Ref{FESRateConfig}()
    check(ccall((:gpr_fes_rate_config_init, lib), Cint,
                (Ptr{FESRateConfig}, Csize_t), out, sizeof(FESRateConfig)))
    return out[]
end

"""
Free-energy surrogate over `dimension` collective variables. Point
matrices are `n x dimension`, one row per point; the binding converts them to
the row-major layout of the C API. `grad_noise_var` (`dimension` entries) is
added to each observed gradient component; `nothing` lets the library divide
the value noise by the squared spread of the points along each coordinate.
"""
mutable struct FreeEnergySurrogate
    ptr::Ptr{Cvoid}
    function FreeEnergySurrogate(dimension::Integer;
                                 model::ModelConfig=model_config_defaults(),
                                 config::FESConfig=fes_config_defaults(),
                                 grad_noise_var=nothing)
        mref = Ref(model); fref = Ref(config)
        noise = grad_noise_var === nothing ? nothing : Vector{Float64}(grad_noise_var)
        ptr = GC.@preserve mref fref noise ccall(
            (:gpr_fes_create, lib), Ptr{Cvoid},
            (Cint, Ptr{ModelConfig}, Ptr{FESConfig}, Ptr{Cdouble}, Csize_t),
            Cint(dimension), mref, fref,
            noise === nothing ? Ptr{Cdouble}(0) : pointer(noise),
            noise === nothing ? 0 : length(noise))
        obj = new(check_ptr(ptr))
        finalizer(destroy!, obj)
        return obj
    end
end

function handle(fes::FreeEnergySurrogate)
    fes.ptr == C_NULL && error("this free-energy surrogate handle has been finalized")
    return fes.ptr
end

function destroy!(fes::FreeEnergySurrogate)
    ptr = fes.ptr
    ptr == C_NULL && return nothing
    fes.ptr = C_NULL
    ccall((:gpr_fes_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

fes_dimension(fes::FreeEnergySurrogate) =
    GC.@preserve fes Int(ccall((:gpr_fes_dimension, lib), Cint, (Ptr{Cvoid},), handle(fes)))
fes_n_observations(fes::FreeEnergySurrogate) =
    GC.@preserve fes Int(ccall((:gpr_fes_n_observations, lib), Cint, (Ptr{Cvoid},),
                               handle(fes)))

"""Noise variances from relative sample weights (an approximation that ignores
correlation between samples)."""
function fes_noise_from_weights(weights, reference_variance::Real, min_relative_weight::Real)
    w = Vector{Float64}(weights)
    out = similar(w)
    check(ccall((:gpr_fes_noise_from_weights_checked, lib), Cint,
                (Ptr{Cdouble}, Csize_t, Cdouble, Cdouble, Ptr{Cdouble}, Csize_t, Cint),
                w, length(w), reference_variance, min_relative_weight, out, length(out),
                length(w)))
    return out
end

"""
Train on free energies `F` at the rows of `s`. `grad_F` and `grad_noise_var`
(`n x dimension`) and `grad_present` (`n` booleans) are given together or not
at all; the library rejects a partial set with `GPR_ERR_INVALID_ARG`.
"""
function fes_train!(fes::FreeEnergySurrogate, s::AbstractMatrix{<:Real}, F;
                    F_noise_var=nothing, grad_F=nothing, grad_noise_var=nothing,
                    grad_present=nothing)
    flat, n, d = row_major(s)
    for (name, rows) in (("grad_F", grad_F), ("grad_noise_var", grad_noise_var))
        rows === nothing || size(rows) == (n, d) ||
            throw(ArgumentError("$name must have the shape of s, ($n, $d), not $(size(rows))"))
    end
    grad_present === nothing || length(grad_present) == n ||
        throw(ArgumentError("grad_present must hold one flag per row of s"))
    values = Vector{Float64}(F)
    noise = F_noise_var === nothing ? nothing : Vector{Float64}(F_noise_var)
    grad = grad_F === nothing ? nothing : first(row_major(grad_F))
    grad_noise = grad_noise_var === nothing ? nothing : first(row_major(grad_noise_var))
    flags = grad_present === nothing ? nothing :
        UInt8[p ? 0x01 : 0x00 for p in grad_present]
    GC.@preserve fes values noise grad grad_noise flags check(ccall(
        (:gpr_fes_train_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{UInt8}, Csize_t, Cint, Cint),
        handle(fes), flat, length(flat), values, length(values),
        noise === nothing ? Ptr{Cdouble}(0) : pointer(noise),
        noise === nothing ? 0 : length(noise),
        grad === nothing ? Ptr{Cdouble}(0) : pointer(grad),
        grad === nothing ? 0 : length(grad),
        grad_noise === nothing ? Ptr{Cdouble}(0) : pointer(grad_noise),
        grad_noise === nothing ? 0 : length(grad_noise),
        flags === nothing ? Ptr{UInt8}(0) : pointer(flags),
        flags === nothing ? 0 : length(flags), n, d))
    return fes
end

"""
Posterior mean of F at the rows of `s`; with `gradient=true` its gradient
(`n x dimension`) and with `variance=true` the latent variance of F.
"""
function fes_predict(fes::FreeEnergySurrogate, s::AbstractMatrix{<:Real};
                     gradient::Bool=false, variance::Bool=false)
    flat, n, d = row_major(s)
    mean = Vector{Float64}(undef, n)
    grad = gradient ? Vector{Float64}(undef, n * d) : nothing
    var = variance ? Vector{Float64}(undef, n) : nothing
    GC.@preserve fes grad var check(ccall(
        (:gpr_fes_predict_batch_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t, Cint, Cint),
        handle(fes), flat, length(flat), mean, length(mean),
        grad === nothing ? Ptr{Cdouble}(0) : pointer(grad), grad === nothing ? 0 : length(grad),
        var === nothing ? Ptr{Cdouble}(0) : pointer(var), var === nothing ? 0 : length(var),
        n, d))
    return (mean=mean,
            gradient=grad === nothing ? nothing : permutedims(reshape(grad, d, n)),
            variance=var)
end

"""
Posterior-sampled Kramers rate from path row `reactant` to row `product`
(1-based) of the `n_path x dimension` matrix `path`. `diffusion` holds the
diagonal of the diffusion tensor, one entry per collective variable.
"""
function fes_rate_path(fes::FreeEnergySurrogate, path::AbstractMatrix{<:Real},
                       reactant::Integer, product::Integer,
                       diffusion::AbstractVector{<:Real}, config::FESRateConfig)
    flat, n, d = row_major(path)
    diagonal = Vector{Cdouble}(diffusion)
    cref = Ref(config)
    out = Ref(FESRateReport(sizeof(FESRateReport), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                             0))
    GC.@preserve fes cref check(ccall(
        (:gpr_fes_rate_path_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Cint, Cint, Cint,
         Ptr{Cdouble}, Csize_t, Ptr{FESRateConfig}, Ptr{FESRateReport}),
        handle(fes), flat, length(flat), n, d, Cint(reactant - 1), Cint(product - 1),
        diagonal, length(diagonal), cref, out))
    return out[]
end

"""Extent-checked forms of the training and prediction calls (ABI 1.11)."""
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
        GC.@preserve model ccall((:gpr_model_train_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint, Cint),
              handle(model), flat_r, Csize_t(length(flat_r)),
              flat_e, Csize_t(length(flat_e)),
              flat_g, Csize_t(length(flat_g)), Cint(nobs), Cint(ncoord))
    else
        GC.@preserve model ccall((:gpr_model_train, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint),
              handle(model), flat_r, flat_e, flat_g, Cint(nobs), Cint(ncoord))
    end
    check(status)
    return model
end

"""Fit all supplied rows by prior-free Gaussian marginal likelihood (ABI 1.13)."""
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
        GC.@preserve model ccall((:gpr_model_train_marginal_likelihood_checked, lib), Cint,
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

"""Extent-checked gpr_model_update (ABI 1.11)."""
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
        GC.@preserve model ccall((:gpr_model_update_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint, Cint),
              handle(model), flat_r, Csize_t(length(flat_r)),
              flat_e, Csize_t(length(flat_e)),
              flat_g, Csize_t(length(flat_g)), Cint(nnew), Cint(ncoord))
    else
        GC.@preserve model ccall((:gpr_model_update, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint),
              handle(model), flat_r, flat_e, flat_g, Cint(nnew), Cint(ncoord))
    end
    check(status)
    return model
end

"""Append rows at the fitted hyperparameters by a Cholesky block update (ABI 1.13)."""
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
    status = GC.@preserve model ccall((:gpr_model_append_fixed_checked, lib), Cint,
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

"""Evaluate true-force calibration on held-out rows (ABI 1.13)."""
function model_calibrate_forces(model::Model, positions::AbstractMatrix{<:Real},
                                gradients::AbstractMatrix{<:Real},
                                nominal_probability::Real)
    flat_r, nhold, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nhold, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    rep = Ref(zero_struct(CalibrationReport))
    status = GC.@preserve rep begin
        GC.@preserve model ccall((:gpr_model_calibrate_forces_checked, lib), Cint,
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

"""Closed-form leave-one-out calibration of all training channels (ABI 1.13)."""
function model_calibrate_loo(model::Model, nominal_probability::Real)
    rep = Ref(zero_struct(CalibrationReport))
    status = GC.@preserve rep begin
        GC.@preserve model ccall((:gpr_model_calibrate_loo_checked, lib), Cint,
              (Ptr{Cvoid}, Cdouble, Ptr{CalibrationReport}),
              handle(model), Cdouble(nominal_probability),
              Base.unsafe_convert(Ptr{CalibrationReport}, rep))
    end
    check(status)
    return _calibration_report_named(rep[])
end

"""Extent-checked gpr_model_predict (ABI 1.11)."""
function model_predict(model::Model, query::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = if checked
        GC.@preserve model ccall((:gpr_model_predict_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(length(point)), energy, gradient,
              Csize_t(length(gradient)), Cint(length(point)))
    else
        GC.@preserve model ccall((:gpr_model_predict, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, energy, gradient, Cint(length(point)))
    end
    check(status)
    return (energy=energy[], gradient=gradient)
end

"""Extent-checked gpr_model_predict_variance (ABI 1.11)."""
function model_predict_variance(model::Model, query::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    variance = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = if checked
        GC.@preserve model ccall((:gpr_model_predict_variance_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(length(point)), variance, gradient,
              Csize_t(length(gradient)), Cint(length(point)))
    else
        GC.@preserve model ccall((:gpr_model_predict_variance, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, variance, gradient, Cint(length(point)))
    end
    check(status)
    return (variance=variance[], gradient=gradient)
end

"""Extent-checked gpr_model_predict_full (ABI 1.11)."""
function model_predict_full(model::Model, query::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    n = length(point)
    e = Ref{Cdouble}()
    g = Vector{Float64}(undef, n)
    ve = Ref{Cdouble}()
    vg = Vector{Float64}(undef, n)
    status = if checked
        GC.@preserve model ccall((:gpr_model_predict_full_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(n), e, g, Csize_t(n), ve, vg, Csize_t(n), Cint(n))
    else
        GC.@preserve model ccall((:gpr_model_predict_full, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, e, g, ve, vg, Cint(n))
    end
    check(status)
    return (energy=e[], gradient=g, variance=ve[], gradient_variance=vg)
end

"""Extent-checked gpr_model_predict_batch (ABI 1.11)."""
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
            GC.@preserve model ccall((:gpr_model_predict_batch_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                   Cint, Cint),
                  handle(model), flat_q, Csize_t(length(flat_q)), e_out, Csize_t(length(e_out)),
                  g_out, Csize_t(length(g_out)), ve_ptr, ve_len, vg_ptr, vg_len,
                  Cint(nq), Cint(ncoord))
        else
            GC.@preserve model ccall((:gpr_model_predict_batch, lib), Cint,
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

"""Extent-checked energy-variance enclosure (ABI 1.14)."""
function model_predict_energy_variance_interval(model::Model, queries::AbstractMatrix{<:Real};
                                                checked::Bool=true)
    flat_q, nq, ncoord = row_major(queries)
    lower = Vector{Float64}(undef, nq)
    upper = Vector{Float64}(undef, nq)
    status = if checked
        GC.@preserve model ccall((:gpr_model_predict_energy_variance_interval_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Cint,
               Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
              handle(model), flat_q, Csize_t(length(flat_q)), Cint(nq), Cint(ncoord),
              lower, Csize_t(nq), upper, Csize_t(nq))
    else
        GC.@preserve model ccall((:gpr_model_predict_energy_variance_interval, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}),
              handle(model), flat_q, Cint(nq), Cint(ncoord), lower, upper)
    end
    check(status)
    return (lower=lower, upper=upper)
end

"""Report the condition-floored noise and certificate gap of a trained model (ABI 1.14)."""
function model_noise_floor_report(model::Model)
    out = Ref(zero_struct(NoiseFloorReport))
    status = GC.@preserve out begin
        GC.@preserve model ccall((:gpr_model_get_noise_floor_report, lib), Cint,
              (Ptr{Cvoid}, Ptr{NoiseFloorReport}),
              handle(model), Base.unsafe_convert(Ptr{NoiseFloorReport}, out))
    end
    check(status)
    return out[]
end

"""Dense Hessian of the posterior mean at a query point."""
function model_predict_hessian(model::Model, query::AbstractVector{<:Real};
                               checked::Bool=true)
    point = Vector{Float64}(query)
    n = length(point)
    h = Vector{Float64}(undef, n * n)
    status = if checked
        GC.@preserve model ccall((:gpr_model_predict_hessian_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(n), h, Csize_t(length(h)), Cint(n))
    else
        GC.@preserve model ccall((:gpr_model_predict_hessian, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, h, Cint(n))
    end
    check(status)
    return permutedims(reshape(h, n, n))
end

"""
Extent-checked mean-Hessian action (ABI 1.12). R_query, v and Hv_out must
each hold at least n_coords doubles.
"""
function model_predict_hessian_action(model::Model, query::AbstractVector{<:Real},
                                      direction::AbstractVector{<:Real}; checked::Bool=true)
    point = Vector{Float64}(query)
    v = Vector{Float64}(direction)
    n = length(point)
    hv = Vector{Float64}(undef, n)
    status = if checked
        GC.@preserve model ccall((:gpr_model_predict_hessian_action_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
               Ptr{Cdouble}, Csize_t, Cint),
              handle(model), point, Csize_t(n), v, Csize_t(length(v)),
              hv, Csize_t(n), Cint(n))
    else
        GC.@preserve model ccall((:gpr_model_predict_hessian_action, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
              handle(model), point, v, hv, Cint(n))
    end
    check(status)
    return hv
end

"""Extent-checked prediction-support query (ABI 1.12)."""
function model_prediction_supported(model::Model, query::AbstractVector{<:Real};
                                      checked::Bool=true)
    point = Vector{Float64}(query)
    n = length(point)
    supported = Ref{Cint}(0)
    status = if checked
        GC.@preserve model ccall((:gpr_model_prediction_supported_checked, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cint}),
              handle(model), point, Csize_t(n), Cint(n), supported)
    else
        GC.@preserve model ccall((:gpr_model_prediction_supported, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Ptr{Cint}),
              handle(model), point, Cint(n), supported)
    end
    check(status)
    return supported[] != 0
end

"""Factors of one trained energy prediction. energy is the library prediction."""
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
    status = GC.@preserve model ccall((:gpr_model_prediction_factors, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{Cdouble},
                    Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Ptr{Cint}),
                   handle(model), point, Cint(length(point)), energy, scale, mean,
                   kstar, weights, Cint(cap), order)
    check(status)
    n = Int(order[])
    return (energy=energy[], scale=scale[], mean=mean[],
            kstar=kstar[1:n], weights=weights[1:n])
end

"""Query model type."""
model_type(model::Model) =
    GC.@preserve model ccall((:gpr_model_type, lib), Cint, (Ptr{Cvoid},), handle(model))

"""
    model_fit_iterations(model)

Optimizer iterations of the last train: rgmin's SCG steps plus the L-BFGS
fallback steps that finish a stalled rgmin SCG fit. An INLA train counts the
Newton steps of that mode search instead. A chemistry-factorized grid that
selects a scale reports zero rgmin steps. An atomic-environment fit reports
that optimizer's steps.
"""
model_fit_iterations(model::Model) =
    Int(GC.@preserve model ccall((:gpr_model_fit_iterations, lib), Cint, (Ptr{Cvoid},), handle(model)))

"""
Restarts the last train needed (ABI 1.15).
gpr_model_train_marginal_likelihood_checked restarts once when its first
start fails to converge and reports 1; every other train reports 0.
"""
function model_fit_restarts(model::Model)
    out = Ref{Cint}(0)
    check(GC.@preserve model ccall((:gpr_model_fit_restarts, lib), Cint, (Ptr{Cvoid}, Ptr{Cint}), handle(model), out))
    return Int(out[])
end

"""
Why the last train stopped, as a static string. "budget" when an rgmin fit
exhausts its iteration budget, "library" when it does not. An INLA train uses
those two words for its Newton search: "budget" when the search uses its step
cap without meeting its gradient tolerance, and "library" otherwise: the
gradient test stopped it, or it failed before the cap. A chemistry-factorized
grid that selects a scale reports "library". An atomic-environment fit reports
"budget" or "library" for that optimizer. "restored scg point" when a rejected L-BFGS fallback restores the
SCG point, "wall-clock limit" when the wall is already spent, "non-finite
marginal likelihood" when a failed fit keeps a non-finite input marginal
likelihood, "unset" before any train has run, "missing" for a NULL handle.
"""
model_fit_stop_reason(model::Model) =
    GC.@preserve model unsafe_string(ccall((:gpr_model_fit_stop_reason, lib), Ptr{Cchar}, (Ptr{Cvoid},), handle(model)))

"""A train that installed a posterior and kept its length scales (ABI 2.1)."""
function model_fit_kept(model::Model)
    n = model_n_lengthscales(model)
    failed = Ref{Cint}(0)
    reason = Ref{Ptr{Cchar}}(C_NULL)
    likelihood = Ref{Cdouble}(0)
    scales = Vector{Cdouble}(undef, n)
    status = GC.@preserve model scales ccall((:gpr_model_fit_kept, lib[]), Cint,
        (Ptr{Cvoid}, Ptr{Cint}, Ptr{Ptr{Cchar}}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
        handle(model), failed, reason, likelihood, scales, Cint(n))
    check(status)
    return (failed[] != 0, unsafe_string(reason[]), Float64(likelihood[]), scales)
end

"""Library version, the commit when the build recorded one, and linked libraries."""
build_report() = unsafe_string(ccall((:gpr_build_report, lib[]), Ptr{Cchar}, ()))

"""Requested kernel-tile threads."""
tile_threads() = Int(ccall((:gpr_tile_threads, lib[]), Cint, ()))

function set_tile_threads(threads::Integer)
    check(ccall((:gpr_set_tile_threads, lib[]), Cint, (Cint,), Cint(threads)))
    return nothing
end

"""Set the random-feature count or turn held-out selection on (ABI 1.9)."""
function model_set_rff_features(model::Model, n_features::Integer, force_tol_fraction::Real=0.0)
    check(GC.@preserve model ccall((:gpr_model_set_rff_features, lib), Cint,
                (Ptr{Cvoid}, Cint, Cdouble),
                handle(model), Cint(n_features), Cdouble(force_tol_fraction)))
    return model
end

"""Copy the stored selection. Before a train this is the empty report."""
function model_rff_selection(model::Model)
    out = Ref(zero_struct(RffSelection))
    status = GC.@preserve out begin
        GC.@preserve model ccall((:gpr_model_get_rff_selection, lib), Cint,
              (Ptr{Cvoid}, Ptr{RffSelection}),
              handle(model), Base.unsafe_convert(Ptr{RffSelection}, out))
    end
    check(status)
    return out[]
end

"""Enable or disable rigid-motion nullspace deflation on training factorizations."""
function model_set_rigid_null_deflation(model::Model, enabled::Bool)
    check(GC.@preserve model ccall((:gpr_model_set_rigid_null_deflation, lib), Cint,
                (Ptr{Cvoid}, Cint),
                handle(model), Cint(enabled ? 1 : 0)))
    return model
end

"""Return whether rigid-motion nullspace deflation is enabled."""
function model_rigid_null_deflation(model::Model)
    out = Ref{Cint}(0)
    check(GC.@preserve model ccall((:gpr_model_get_rigid_null_deflation, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cint}), handle(model), out))
    return out[] != 0
end

"""
Set how many training observations the hyperparameter fit uses at most
(ABI 1.29). 0 fits on every one, and the fit is then independent of their
order.
"""
function model_set_fit_rows(model::Model, rows::Integer)
    check(GC.@preserve model ccall((:gpr_model_set_fit_rows, lib), Cint,
                (Ptr{Cvoid}, Cint), handle(model), Cint(rows)))
    return model
end

"""
Number of training observations the next hyperparameter fit uses at most, 0
for every one.
"""
function model_fit_rows(model::Model)
    out = Ref{Cint}(0)
    check(GC.@preserve model ccall((:gpr_model_get_fit_rows, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cint}), handle(model), out))
    return Int(out[])
end

"""Rgpot potential used as the residual prior mean of one model. Empty clears it."""
function model_set_prior_mean_potential(model::Model, spec::AbstractString)
    check(GC.@preserve model ccall((:gpr_model_set_prior_mean_potential, lib[]), Cint,
                (Ptr{Cvoid}, Cstring), handle(model), spec))
    return model
end

"""Number of kernel lengthscale parameters."""
model_n_lengthscales(model::Model) =
    Int(GC.@preserve model ccall((:gpr_model_n_lengthscales, lib), Cint, (Ptr{Cvoid},), handle(model)))

"""Set lengthscale values."""
function model_set_lengthscales(model::Model, values::AbstractVector{<:Real})
    vals = Vector{Float64}(values)
    check(GC.@preserve model ccall((:gpr_model_set_lengthscales, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Cint),
                handle(model), vals, Cint(length(vals))))
    return model
end

"""Set signal variance."""
function model_set_magn_sigma2(model::Model, value::Real)
    check(GC.@preserve model ccall((:gpr_model_set_magn_sigma2, lib), Cint,
                (Ptr{Cvoid}, Cdouble), handle(model), Cdouble(value)))
    return model
end

"""Get physical output-noise variance (sigma2)."""
function model_sigma2(model::Model)
    out = Ref{Cdouble}(0.0)
    check(GC.@preserve model ccall((:gpr_model_get_sigma2, lib), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out))
    return out[]
end

"""
Set a positive finite physical output-noise variance and refresh a trained
model's noise-dependent posterior state.
"""
function model_set_sigma2(model::Model, value::Real)
    check(GC.@preserve model ccall((:gpr_model_set_sigma2, lib), Cint,
                (Ptr{Cvoid}, Cdouble), handle(model), Cdouble(value)))
    return model
end

"""Get the initialized model's numerical diagonal jitter variance."""
function model_jitter(model::Model)
    out = Ref{Cdouble}(0.0)
    check(GC.@preserve model ccall((:gpr_model_get_jitter, lib), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out))
    return out[]
end

"""Select the posterior solver for the next train (ABI 1.19)."""
function model_set_hssvd_backend(model::Model, selection::Integer)
    check(GC.@preserve model ccall((:gpr_model_set_hssvd_backend, lib), Cint,
                (Ptr{Cvoid}, Cint), handle(model), hssvd_selection(selection)))
    return model
end

"""True unless the selected posterior solver is Cholesky (ABI 1.19)."""
function model_hssvd_backend(model::Model)
    out = Ref{Cint}(0)
    check(GC.@preserve model ccall((:gpr_model_get_hssvd_backend, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cint}), handle(model), out))
    return out[] != GPR_HSSVD_BACKEND_CHOLESKY
end

"""Get posterior mean weights (alpha vector). Size = n_obs * (1 + n_coords)."""
function model_alpha(model::Model, capacity::Integer)
    out = Vector{Float64}(undef, max(0, Int(capacity)))
    check(GC.@preserve model ccall((:gpr_model_get_alpha, lib), Cint,
                (Ptr{Cvoid}, Ptr{Cdouble}, Cint), handle(model), out, Cint(capacity)))
    return out
end

"""TP-specific: get signal variance prefactor (valid after training)."""
function model_tp_prefactor(model::Model)
    out = Ref{Cdouble}(0.0)
    check(GC.@preserve model ccall((:gpr_model_tp_prefactor, lib), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out))
    return out[]
end

"""Number of training observations currently stored."""
function model_n_observations(model::Model)
    n = GC.@preserve model ccall((:gpr_model_n_observations, lib), Cint, (Ptr{Cvoid},), handle(model))
    n < 0 && throw_status(ccall((:gpr_last_status, lib), Cint, ()))
    return Int(n)
end

"""Kernel length scales of the model, as a vector."""
function model_lengthscales(model::Model)
    n = GC.@preserve model ccall((:gpr_model_n_lengthscales, lib), Cint,
                                 (Ptr{Cvoid},), handle(model))
    n < 0 && throw_status(ccall((:gpr_last_status, lib), Cint, ()))
    out = Vector{Float64}(undef, Int(n))
    # pointer(out) can be null when n == 0. A dummy keeps
    # gpr_model_get_lengthscales able to reject an uninitialised model.
    dummy = Ref{Cdouble}(0.0)
    GC.@preserve model out dummy begin
        ptr = n == 0 ? Base.unsafe_convert(Ptr{Cdouble}, dummy) : pointer(out)
        status = ccall((:gpr_model_get_lengthscales, lib), Cint,
                       (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), ptr)
        check(status)
    end
    return out
end

"""Get signal variance (magnSigma2)."""
function model_magn_sigma2(model::Model)
    out = Ref{Cdouble}()
    status = GC.@preserve model ccall((:gpr_model_get_magn_sigma2, lib), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}), handle(model), out)
    check(status)
    return out[]
end

"""Muller-Brown 2D potential. xy=[x,y], G_out=[dE/dx,dE/dy]."""
function muller_brown(xy::AbstractVector{<:Real})
    point = Vector{Float64}(xy)
    length(point) == 2 || throw(ArgumentError("Muller-Brown expects two coordinates"))
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, 2)
    status = ccall((:gpr_potential_muller_brown, lib), Cint,
                   (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), point, energy, gradient)
    check(status)
    return (energy=energy[], gradient=gradient)
end

"""Lennard-Jones energy and gradient."""
function lennard_jones(x::AbstractVector{<:Real}; n_atoms::Integer, epsilon::Real=1.0, sigma::Real=1.0)
    point = Vector{Float64}(x)
    length(point) == 3 * Int(n_atoms) ||
        throw(ArgumentError("x must have length 3 * n_atoms"))
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = ccall((:gpr_potential_lj, lib), Cint,
                   (Ptr{Cdouble}, Cint, Cdouble, Cdouble, Ptr{Cdouble}, Ptr{Cdouble}),
                   point, Cint(n_atoms), Cdouble(epsilon), Cdouble(sigma), energy, gradient)
    check(status)
    return (energy=energy[], gradient=gradient)
end

"""LEPS collinear potential. r=[r_AB,r_BC], G_out=[dE/dr_AB,dE/dr_BC]."""
function leps(r::AbstractVector{<:Real})
    point = Vector{Float64}(r)
    length(point) == 2 || throw(ArgumentError("LEPS expects two coordinates"))
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, 2)
    status = ccall((:gpr_potential_leps, lib), Cint,
                   (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), point, energy, gradient)
    check(status)
    return (energy=energy[], gradient=gradient)
end

"""Oracle adapter for the Lennard-Jones potential."""
function oracle_lj(positions::AbstractVector{<:Real}; n_atoms::Integer, epsilon::Real=1.0, sigma::Real=1.0)
    point = Vector{Float64}(positions)
    energy = Ref{Cdouble}(0.0)
    gradient = Vector{Float64}(undef, length(point))
    params = Ref(LjParams(Cint(n_atoms), Cdouble(epsilon), Cdouble(sigma)))
    GC.@preserve params begin
        ccall((:gpr_oracle_lj, lib), Cvoid,
              (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}),
              Cint(length(point)), point, energy, gradient,
              Base.unsafe_convert(Ptr{LjParams}, params))
    end
    return (energy=energy[], gradient=gradient)
end

"""Oracle adapter for Muller-Brown."""
function oracle_muller_brown(positions::AbstractVector{<:Real})
    point = Vector{Float64}(positions)
    energy = Ref{Cdouble}(0.0)
    gradient = Vector{Float64}(undef, length(point))
    ccall((:gpr_oracle_muller_brown, lib), Cvoid,
          (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}),
          Cint(length(point)), point, energy, gradient, C_NULL)
    return (energy=energy[], gradient=gradient)
end

"""Oracle adapter for LEPS."""
function oracle_leps(positions::AbstractVector{<:Real})
    point = Vector{Float64}(positions)
    energy = Ref{Cdouble}(0.0)
    gradient = Vector{Float64}(undef, length(point))
    ccall((:gpr_oracle_leps, lib), Cvoid,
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

# A callback failure is an oracle failure whatever the library returned or
# left as its last status afterwards.
function _throw_callback_error(cb::Callback)
    msg = isempty(cb.message) ? last_error_message() : cb.message
    throw(GPRidgeError(GPR_ERR_ORACLE, status_name(GPR_ERR_ORACLE), msg))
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

function hvp_trampoline(n::Cint, positions_ptr::Ptr{Cdouble}, vector_ptr::Ptr{Cdouble},
                        hv_out::Ptr{Cdouble}, user_data::Ptr{Cvoid})::Cvoid
    cb = unsafe_pointer_to_objref(user_data)::Callback
    n_i = Int(n)
    if cb.failed || n_i <= 0
        for i in 1:max(0, n_i)
            unsafe_store!(hv_out, NaN, i)
        end
        return
    end
    direction = Vector{Float64}(undef, n_i)
    unsafe_copyto!(pointer(direction), vector_ptr, n_i)
    try
        column = Vector{Float64}(vec(cb.fn(direction)))
        length(column) == n_i || error("the hvp length does not match the direction")
        unsafe_copyto!(hv_out, pointer(column), n_i)
    catch err
        _fail!(cb, err)
        for i in 1:n_i
            unsafe_store!(hv_out, NaN, i)
        end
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

"""Julia handle for `gpr_potential_t`."""
mutable struct Potential
    ptr::Ptr{Cvoid}
    cb::Callback
    function Potential(ptr::Ptr{Cvoid}, cb::Callback)
        obj = new(check_ptr(ptr), cb)
        finalizer(destroy!, obj)
        return obj
    end
    function Potential(ptr::Ptr{Cvoid})
        obj = new(check_ptr(ptr), Callback(nothing))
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
    ccall((:gpr_potential_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

"""
Wrap a plain force callback (the gpr_dimer_search signature) as a potential
handle (ABI 1.1).
"""
function potential_from_force(fn)
    cb = Callback(fn)
    ptr = GC.@preserve cb begin
        ccall((:gpr_potential_from_force, lib), Ptr{Cvoid},
              (Ptr{Cvoid}, Ptr{Cvoid}), force_c[], pointer_from_objref(cb))
    end
    return Potential(ptr, cb)
end

"""Wrap a C force-with-uncertainty callback as a PotentialWrapper."""
function potential_from_force_with_uncertainty(fn)
    cb = Callback(fn)
    ptr = GC.@preserve cb begin
        ccall((:gpr_potential_from_force_with_uncertainty, lib), Ptr{Cvoid},
              (Ptr{Cvoid}, Ptr{Cvoid}), force_u_c[], pointer_from_objref(cb))
    end
    return Potential(ptr, cb)
end

"""Evaluate energy, forces, and the energy-noise RMS."""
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
        ccall((:gpr_potential_force, lib), Cint,
              (Ptr{Cvoid}, Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
              handle(pot), Clong(n), pos, z, forces, energy, e_rms, cell)
    end
    pot.cb.failed && _throw_callback_error(pot.cb)
    check(status)
    return (energy=energy[], forces=forces, energy_noise_rms=e_rms[])
end

"""Evaluate energy, forces, and both uncertainty channels."""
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
        ccall((:gpr_potential_force_with_uncertainty, lib), Cint,
              (Ptr{Cvoid}, Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
              handle(pot), Clong(n), pos, z, forces, energy, e_rms, f_rms, cell)
    end
    pot.cb.failed && _throw_callback_error(pot.cb)
    check(status)
    return (energy=energy[], forces=forces, energy_noise_rms=e_rms[], force_noise_rms=f_rms[])
end

function _neb_config(; mode=nothing, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    cfg = ccall((:gpr_neb_config_defaults, lib), NebConfig, ())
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
            ccall((:gpr_neb_result_report, lib), Cint,
                  (Ptr{Cvoid}, Ptr{NebReport}),
                  path, Base.unsafe_convert(Ptr{NebReport}, report))
        end
        check(status_rep)
        n_images = Int(ccall((:gpr_neb_result_n_images, lib), Cint, (Ptr{Cvoid},), path))
        energies = Vector{Float64}(undef, n_images)
        check(ccall((:gpr_neb_result_all_energies, lib), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}, Cint), path, energies, Cint(n_images)))
        positions = Vector{Vector{Float64}}(undef, n_images)
        for image in 1:n_images
            column = Vector{Float64}(undef, n_coords)
            check(ccall((:gpr_neb_result_image_positions, lib), Cint,
                        (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint),
                        path, Cint(image - 1), column, Cint(n_coords)))
            positions[image] = column
        end
        filled = report[]
        barrier = ccall((:gpr_neb_result_barrier, lib), Cdouble, (Ptr{Cvoid},), path)
        # Also query the scalar result accessors directly for full C API coverage.
        res_conv = ccall((:gpr_neb_result_converged, lib), Cint, (Ptr{Cvoid},), path) != 0
        res_status = Int(ccall((:gpr_neb_result_convergence_status, lib), Cint, (Ptr{Cvoid},), path))
        res_calls = Int(ccall((:gpr_neb_result_oracle_calls, lib), Cint, (Ptr{Cvoid},), path))
        res_iters = Int(ccall((:gpr_neb_result_outer_iterations, lib), Cint, (Ptr{Cvoid},), path))
        res_max_img = Int(ccall((:gpr_neb_result_max_energy_image, lib), Cint, (Ptr{Cvoid},), path))
        e0 = Ref{Cdouble}(0.0)
        check(ccall((:gpr_neb_result_image_energy, lib), Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}), path, Cint(0), e0))
        prefactor = _neb_prefactor_halves(path, n_coords)
        return (
            converged=filled.converged != 0 && res_conv,
            convergence_status=res_status,
            gp_used=filled.gp_used != 0,
            # C reports a 0-based image. energies and positions are 1-based.
            max_energy_image=res_max_img < 0 ? res_max_img : res_max_img + 1,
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
            prior_observations=Int(filled.prior_observations),
            index=Int(filled.index),
            certified=filled.certified != 0,
            outer_iterations=res_iters,
            image0_energy=e0[],
            prefactor=prefactor,
        )
    finally
        ccall((:gpr_neb_result_destroy, lib), Cvoid, (Ptr{Cvoid},), path)
    end
end

function _run_oracle(body, oracle)
    callback = Callback(oracle)
    path = C_NULL
    try
        path = GC.@preserve callback begin
            body(pointer_from_objref(callback))
        end
        callback.failed && _throw_callback_error(callback)
        res = check_ptr(path)
        path = C_NULL
        return res
    finally
        if path != C_NULL
            ccall((:gpr_neb_result_destroy, lib), Cvoid, (Ptr{Cvoid},), path)
        end
    end
end

function _finish_neb_potential(pot::Potential, path::Ptr{Cvoid})
    try
        pot.cb.failed && _throw_callback_error(pot.cb)
        res = check_ptr(path)
        path = C_NULL
        return res
    finally
        if path != C_NULL
            ccall((:gpr_neb_result_destroy, lib), Cvoid, (Ptr{Cvoid},), path)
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
            ccall((:gpr_neb_search, lib), Ptr{Cvoid},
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
    local_cfg = ccall((:gpr_local_band_config_defaults, lib), LocalBandConfig, ())
    initial_sweep === nothing || (local_cfg = with(local_cfg; initial_sweep=Cint(initial_sweep)))
    inner_max === nothing || (local_cfg = with(local_cfg; inner_max=Cint(inner_max)))
    refit_iters === nothing || (local_cfg = with(local_cfg; refit_iters=Cint(refit_iters)))
    pref = Ref(cfg)
    local_ref = Ref(local_cfg)
    path = _run_oracle(oracle) do user_data
        GC.@preserve initial final pref local_ref begin
            ccall((:gpr_neb_search_local, lib), Ptr{Cvoid},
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
    band = ccall((:gpr_periodic_band_config_defaults, lib), PeriodicBandConfig, ())
    fmax === nothing || (band = with(band; fmax=Cdouble(fmax)))
    steps === nothing || (band = with(band; steps=Cint(steps)))
    verbose === nothing || (band = with(band; verbose=Cint(verbose)))
    convergence_norm === nothing || (band = with(band; convergence_norm=Cint(convergence_norm)))
    pref = Ref(band)
    path = _run_oracle(oracle) do user_data
        GC.@preserve atoms initial final cell pref begin
            ccall((:gpr_neb_search_periodic, lib), Ptr{Cvoid},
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
    cfg = ccall((:gpr_dimer_config_defaults, lib), DimerConfig, ())
    force_tol === nothing || (cfg = with(cfg; T_dimer=Cdouble(force_tol)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    pref = Ref(cfg)
    saddle = Vector{Float64}(undef, length(initial))
    orient_out = Vector{Float64}(undef, length(initial))
    energy = Ref{Cdouble}()
    report = Ref(with(zero_struct(DimerReport); struct_size=sizeof(DimerReport)))
    callback = Callback(force)
    status = GC.@preserve atoms callback initial orient pref saddle orient_out report begin
        pot = ccall((:gpr_potential_from_force, lib), Ptr{Cvoid},
                    (Ptr{Cvoid}, Ptr{Cvoid}),
                    force_c[], pointer_from_objref(callback))
        pot == C_NULL && throw_status(ccall((:gpr_last_status, lib), Cint, ()))
        try
            ccall((:gpr_dimer_search_report, lib), Cint,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerReport}),
                  pot, handle(atoms), initial, orient,
                  Base.unsafe_convert(Ptr{DimerConfig}, pref),
                  Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
                  saddle, energy, orient_out,
                  Base.unsafe_convert(Ptr{DimerReport}, report))
        finally
            ccall((:gpr_potential_destroy, lib), Cvoid, (Ptr{Cvoid},), pot)
        end
    end
    callback.failed && _throw_callback_error(callback)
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

"""Defaults of `gpr_training_config_t`: no bound and no row callback (ABI 1.28)."""
function training_config_defaults()
    ccall((:gpr_training_config_defaults, lib), TrainingConfig, ())
end

"""
Dimer search through `gpr_dimer_search_training` (ABI 1.28).

`training` is a [`TrainingConfig`](@ref) or `nothing`, which is
[`dimer_search`](@ref). `retain_rows` is a C function pointer.
"""
function dimer_search_training(force, atoms::Atoms, positions, orientation,
                               training::Union{Nothing,TrainingConfig}=nothing;
                               force_tol=nothing, report_level=nothing)
    initial = Vector{Float64}(positions)
    orient = Vector{Float64}(orientation)
    length(initial) == length(orient) && !isempty(initial) ||
        throw(ArgumentError("positions and orientation must be non-empty and the same length"))
    cfg = ccall((:gpr_dimer_config_defaults, lib), DimerConfig, ())
    force_tol === nothing || (cfg = with(cfg; T_dimer=Cdouble(force_tol)))
    report_level === nothing || (cfg = with(cfg; report_level=Cint(report_level)))
    bound = something(training, training_config_defaults())
    bound.struct_size == 0 && (bound = with(bound; struct_size=sizeof(TrainingConfig)))
    pref = Ref(cfg)
    tref = Ref(bound)
    saddle = Vector{Float64}(undef, length(initial))
    orient_out = Vector{Float64}(undef, length(initial))
    energy = Ref{Cdouble}()
    report = Ref(with(zero_struct(DimerReport); struct_size=sizeof(DimerReport)))
    callback = Callback(force)
    status = GC.@preserve atoms callback initial orient pref tref saddle orient_out report begin
        pot = ccall((:gpr_potential_from_force, lib), Ptr{Cvoid},
                    (Ptr{Cvoid}, Ptr{Cvoid}),
                    force_c[], pointer_from_objref(callback))
        pot == C_NULL && throw_status(ccall((:gpr_last_status, lib), Cint, ()))
        try
            ccall((:gpr_dimer_search_training, lib), Cint,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
                   Ptr{TrainingConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerReport}),
                  pot, handle(atoms), initial, orient,
                  Base.unsafe_convert(Ptr{DimerConfig}, pref),
                  training === nothing ? Ptr{TrainingConfig}(C_NULL) :
                      Base.unsafe_convert(Ptr{TrainingConfig}, tref),
                  Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
                  saddle, energy, orient_out,
                  Base.unsafe_convert(Ptr{DimerReport}, report))
        finally
            ccall((:gpr_potential_destroy, lib), Cvoid, (Ptr{Cvoid},), pot)
        end
    end
    callback.failed && _throw_callback_error(callback)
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

"""Ask the next NEB search on this thread to certify the stopped band (ABI 1.6)."""
function neb_request_index_certificate(enable::Bool, step::Real=0.0)
    check(ccall((:gpr_neb_request_index_certificate, lib), Cint,
                (Cint, Cdouble), Cint(enable ? 1 : 0), Cdouble(step)))
    return nothing
end

"""Select the IDPP initializer for the next NEB search on this thread (ABI 1.16)."""
function neb_request_sidpp(enable::Bool)
    check(ccall((:gpr_neb_request_sidpp, lib), Cint, (Cint,),
                Cint(enable ? 1 : 0)))
    return nothing
end

function neb_request_vibrational_stencil(mode::Integer)
    check(ccall((:gpr_neb_request_vibrational_stencil, lib), Cint, (Cint,),
                Cint(mode)))
    return nothing
end

function neb_request_rgmin_method(name::AbstractString)
    check(ccall((:gpr_neb_request_rgmin_method, lib[]), Cint, (Cstring,), name))
    return nothing
end

function neb_request_restart(path::AbstractString)
    check(ccall((:gpr_neb_request_restart, lib[]), Cint, (Cstring,), path))
    return nothing
end

function potential_from_name(name::AbstractString, parameters::AbstractString="")
    ptr = ccall((:gpr_potential_from_name, lib[]), Ptr{Cvoid}, (Cstring, Cstring),
                name, parameters)
    return Potential(ptr)
end

function minimize_potential(pot::Potential, atomic_nrs::AbstractVector{<:Integer},
                            box::AbstractVector{<:Real}, r_init::AbstractVector{<:Real},
                            atoms::Atoms, config::MinimizeConfig)
    n = length(r_init)
    r_final = Vector{Cdouble}(undef, n)
    g_final = Vector{Cdouble}(undef, n)
    energy = Ref{Cdouble}(0)
    converged = Ref{Cint}(0)
    calls = Ref{Cint}(0)
    z = Vector{Cint}(atomic_nrs)
    cell = Vector{Cdouble}(box)
    x = Vector{Cdouble}(r_init)
    status = GC.@preserve pot atoms z cell x r_final g_final config ccall(
        (:gpr_minimize_potential, lib[]), Cint,
        (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Ptr{Cvoid},
         Ptr{MinimizeConfig}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cint}, Ptr{Cint}),
        handle(pot), z, cell, x, Cint(n), handle(atoms),
        Ref(config), r_final, energy, g_final, converged, calls)
    check(status)
    return (r_final, Float64(energy[]), g_final, converged[] != 0, Int(calls[]))
end

"""
gpr_neb_search over a PotentialWrapper. n_coords must be a positive multiple
of 3, and atomic_nrs, box, both endpoints and config must be non-NULL.
"""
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
        p = ccall((:gpr_neb_search_potential, lib), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                   Cint, Cint, Ptr{NebConfig}),
                  handle(pot), z, cell, initial, final, Cint(length(initial)),
                  Cint(n_images), Base.unsafe_convert(Ptr{NebConfig}, pref))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

"""
GP-accelerated NEB (ABI 1.2): the band relaxes on a GP surrogate of the
oracle and the oracle evaluates the images the acquisition selects.
"""
function neb_search_gp(oracle, atoms::Atoms, reactant, product; n_images::Integer,
                       model::Union{ModelConfig, Nothing}=nothing,
                       mode=NEB_GP_OIE, max_outer_iter=nothing, conv_tol=nothing, verbose=nothing)
    initial, final = _endpoints(reactant, product)
    cfg = _neb_config(; mode, max_outer_iter, conv_tol, verbose)
    pref = Ref(cfg)
    mref = model === nothing ? nothing : Ref(model)
    mptr = mref === nothing ? Ptr{ModelConfig}(0) : Base.unsafe_convert(Ptr{ModelConfig}, mref)
    path = _run_oracle(oracle) do user_data
        GC.@preserve atoms initial final pref mref begin
            ccall((:gpr_neb_search_gp, lib), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{ModelConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}),
                  oracle_c[], user_data, handle(atoms), mptr, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref))
        end
    end
    return _consume_neb(path, length(initial))
end

"""gpr_neb_search_gp over a PotentialWrapper handle (ABI 1.2)."""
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
    path = GC.@preserve pot atoms cell initial final pref mref begin
        p = ccall((:gpr_neb_search_gp_potential, lib), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{ModelConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}),
                  handle(pot), handle(atoms), bptr, mptr, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

"""gpr_neb_search_local over a PotentialWrapper (ABI 1.6)."""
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
    path = GC.@preserve pot atoms z cell initial final pref lref begin
        zptr = z === nothing ? Ptr{Cint}(0) : pointer(z)
        bptr = cell === nothing ? Ptr{Cdouble}(0) : pointer(cell)
        aptr = atoms === nothing ? Ptr{Cvoid}(0) : handle(atoms)
        _reset_cb!(pot.cb)
        p = ccall((:gpr_neb_search_local_potential, lib), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cvoid},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}, Ptr{LocalBandConfig}),
                  handle(pot), zptr, bptr, aptr, initial, final, Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref),
                  Base.unsafe_convert(Ptr{LocalBandConfig}, lref))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

"""gpr_neb_search_periodic over a PotentialWrapper (ABI 1.7)."""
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
    path = GC.@preserve pot atoms z cell initial final pref begin
        zptr = z === nothing ? Ptr{Cint}(0) : pointer(z)
        bptr = cell === nothing ? Ptr{Cdouble}(0) : pointer(cell)
        aptr = atoms === nothing ? Ptr{Cvoid}(0) : handle(atoms)
        _reset_cb!(pot.cb)
        p = ccall((:gpr_neb_search_periodic_potential, lib), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cvoid},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{PeriodicBandConfig}, Ptr{LocalBandConfig}),
                  handle(pot), zptr, bptr, aptr, initial, final, Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{PeriodicBandConfig}, pref), Ptr{LocalBandConfig}(0))
        _finish_neb_potential(pot, p)
    end
    return _consume_neb(path, length(initial))
end

"""
GP-NEB with interleaved dimer bursts on the climbing image (ABI 1.2), the
band-to-dimer handover of gprn.
"""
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
        GC.@preserve atoms initial final pref mref oref begin
            ccall((:gpr_ocineb_search, lib), Ptr{Cvoid},
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{ModelConfig},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Ptr{NebConfig}, Ptr{OciNebConfig}),
                  oracle_c[], user_data, handle(atoms), mptr, initial, final,
                  Cint(length(initial)), Cint(n_images),
                  Base.unsafe_convert(Ptr{NebConfig}, pref), optr)
        end
    end
    return _consume_neb(path, length(initial))
end

"""
Set the inner surrogate L-BFGS step cap for the next gpr_minimize call on
this thread (ABI 1.18).
"""
function minimize_request_max_inner_steps(max_inner_steps::Integer)
    check(ccall((:gpr_minimize_request_max_inner_steps, lib), Cint, (Cint,),
                Cint(max_inner_steps)))
    return nothing
end

"""
GP-accelerated geometry minimization. The GP-predicted gradient only
proposes a stop; converged is set when an actual oracle evaluation at that
exact position has gradient norm below conv_tol.
"""
function minimize(oracle, x_init::AbstractVector{<:Real}, atoms::Atoms;
                  conv_tol=nothing, max_iter=nothing, max_oracle_calls=nothing,
                  verbose=nothing, max_inner_steps=nothing)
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
    n_c = Cint(n_coords)
    status = GC.@preserve atoms cb r0 pref r_final g_final e_final conv ncalls begin
        atoms_handle = handle(atoms)
        # The request is spent by the next gpr_minimize call on this thread, so it
        # is made only once nothing before that call can throw: a request left
        # pending by a failed validation would reach an unrelated later search.
        max_inner_steps === nothing || minimize_request_max_inner_steps(max_inner_steps)
        ccall((:gpr_minimize, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint, Ptr{Cvoid}, Ptr{MinimizeConfig},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}),
              oracle_c[], pointer_from_objref(cb), r0, n_c, atoms_handle,
              Base.unsafe_convert(Ptr{MinimizeConfig}, pref),
              r_final, e_final, g_final, conv, ncalls)
    end
    cb.failed && _throw_callback_error(cb)
    check(status)
    return (x_final=r_final, e_final=e_final[], g_final=g_final,
            converged=conv[] != 0, oracle_calls=Int(ncalls[]))
end

"""GP-accelerated dimer saddle point search."""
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
    status = GC.@preserve atoms cb initial orient pref saddle orient_out energy curvature nfc ngc begin
        ccall((:gpr_dimer_search, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}),
              force_c[], pointer_from_objref(cb), handle(atoms), initial, orient,
              Base.unsafe_convert(Ptr{DimerConfig}, pref),
              Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
              saddle, energy, orient_out, curvature, nfc, ngc)
    end
    cb.failed && _throw_callback_error(cb)
    check(status)
    return (positions=saddle, energy=energy[], orientation=orient_out,
            curvature=curvature[], n_force_calls=Int(nfc[]), n_gp_calls=Int(ngc[]))
end

"""Same as gpr_dimer_search, but takes a PotentialWrapper handle."""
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
    status = GC.@preserve pot atoms initial orient pref saddle orient_out energy curvature nfc ngc begin
        ccall((:gpr_dimer_search_potential, lib), Cint,
              (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
               Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}),
              handle(pot), handle(atoms), initial, orient,
              Base.unsafe_convert(Ptr{DimerConfig}, pref),
              Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
              saddle, energy, orient_out, curvature, nfc, ngc)
    end
    pot.cb.failed && _throw_callback_error(pot.cb)
    check(status)
    return (positions=saddle, energy=energy[], orientation=orient_out,
            curvature=curvature[], n_force_calls=Int(nfc[]), n_gp_calls=Int(ngc[]))
end

# ---------------------------------------------------------------------------
# Posterior-mean derivatives and harmonic prefactors (ABI 1.20)
#
# Points, vectors and gradients are matrices with one row per point. Hessians
# are raw and in the model's native units; `project_rigid` projects rigid
# motions. Unit tags are labels: nothing is converted or mass weighted.
# Variances are probabilistic estimates, never certificates.
# ---------------------------------------------------------------------------

"""Defaults of `gpr_derivative_options_t` with `struct_size` set."""
function derivative_options_defaults()
    ccall((:gpr_derivative_options_defaults, lib), DerivativeOptions, ())
end

"""Defaults of `gpr_htst_options_t` with `struct_size` set."""
function htst_options_defaults()
    ccall((:gpr_htst_options_defaults, lib), HtstOptions, ())
end

_sized(x::T) where {T} = with(x; struct_size=sizeof(T))
_derivative_report() = Ref(with(zero_struct(DerivativeReport);
                                struct_size=sizeof(DerivativeReport)))
_htst_half() = Ref(with(zero_struct(HtstHalf); struct_size=sizeof(HtstHalf)))

_point_rows(x::AbstractVector) = (Vector{Float64}(x), 1, length(x))
_point_rows(x::AbstractMatrix) = row_major(x)

function _rows_matrix(flat::Vector{Float64}, nrow::Integer, ncol::Integer)
    permutedims(reshape(flat, Int(ncol), Int(nrow)))
end

function _square_blocks(flat::Vector{Float64}, n_blocks::Integer, n::Integer)
    [_rows_matrix(flat[(b - 1) * n * n + 1:b * n * n], n, n) for b in 1:n_blocks]
end

function _blocks_per_point(n_rows::Integer, n_points::Integer, what::AbstractString)
    n_rows % n_points == 0 ||
        throw(ArgumentError("$(what) must hold the same number of vectors per point"))
    return n_rows ÷ n_points
end

"""
Posterior-mean Hessians at the rows of `points`.

Returns `(hessians, residuals, report)`: one symmetric `d x d` matrix per
point, the `n_points x 6` rigid-generator norms `||H g_k||` of the raw
Hessian when `residuals=true` (else `nothing`), and the `DerivativeReport`.
A point outside `max_energy_std` raises `GPRidgeError` with status
`GPR_ERR_OUT_OF_SUPPORT`.
"""
function model_mean_hessian_batch(model::Model, points;
                                  options::DerivativeOptions=derivative_options_defaults(),
                                  residuals::Bool=false, checked::Bool=true)
    r, n_points, n_coords = _point_rows(points)
    h = Vector{Float64}(undef, n_points * n_coords * n_coords)
    res = residuals ? Vector{Float64}(undef, n_points * 6) : nothing
    res_ptr = res === nothing ? Ptr{Cdouble}(0) : pointer(res)
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r h res opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_mean_hessian_batch_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r, Csize_t(length(r)), Cint(n_points), Cint(n_coords),
                  h, Csize_t(length(h)), res_ptr,
                  Csize_t(res === nothing ? 0 : length(res)), report)
        else
            GC.@preserve model ccall((:gpr_model_mean_hessian_batch, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Cint, Cint,
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r, Cint(n_points), Cint(n_coords), h, res_ptr, report)
        end
    end
    check(status)
    return (hessians=_square_blocks(h, n_points, n_coords),
            residuals=res === nothing ? nothing : _rows_matrix(res, n_points, 6),
            report=report[])
end

"""
Posterior-mean Hessian actions. `vectors` has `n_points * k` rows, the `k`
vectors of each point together; the result has the same shape.
"""
function model_mean_hessian_action_batch(model::Model, points, vectors;
                                         options::DerivativeOptions=derivative_options_defaults(),
                                         checked::Bool=true)
    r, n_points, n_coords = _point_rows(points)
    v, n_rows, n_cols = _point_rows(vectors)
    n_cols == n_coords || throw(ArgumentError("vectors must have $(n_coords) columns"))
    k = _blocks_per_point(n_rows, n_points, "vectors")
    hv = Vector{Float64}(undef, length(v))
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r v hv opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_mean_hessian_action_batch_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Cint, Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r, Csize_t(length(r)), Cint(n_points), Cint(n_coords),
                  v, Csize_t(length(v)), Cint(k), hv, Csize_t(length(hv)), report)
        else
            GC.@preserve model ccall((:gpr_model_mean_hessian_action_batch, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Cint, Cint,
                   Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r, Cint(n_points), Cint(n_coords), v, Cint(k), hv, report)
        end
    end
    check(status)
    return _rows_matrix(hv, n_rows, n_coords)
end

"""
Posterior covariance of `v_i' H w_j`: one `(nl*nr) x (nl*nr)` matrix per
point over the pairs `(i - 1) * nr + j`.
"""
function model_hessian_bilinear_covariance(model::Model, points, left, right;
                                           options::DerivativeOptions=derivative_options_defaults(),
                                           checked::Bool=true)
    r, n_points, n_coords = _point_rows(points)
    v, n_lr, n_lc = _point_rows(left)
    w, n_rr, n_rc = _point_rows(right)
    (n_lc == n_coords && n_rc == n_coords) ||
        throw(ArgumentError("left and right must have $(n_coords) columns"))
    nl = _blocks_per_point(n_lr, n_points, "left")
    nr = _blocks_per_point(n_rr, n_points, "right")
    m = nl * nr
    cov = Vector{Float64}(undef, n_points * m * m)
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r v w cov opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_hessian_bilinear_covariance_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Cint, Ptr{Cdouble}, Csize_t, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r, Csize_t(length(r)), Cint(n_points), Cint(n_coords),
                  v, Csize_t(length(v)), Cint(nl), w, Csize_t(length(w)), Cint(nr),
                  cov, Csize_t(length(cov)), report)
        else
            GC.@preserve model ccall((:gpr_model_hessian_bilinear_covariance, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Cint, Cint,
                   Ptr{Cdouble}, Cint, Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r, Cint(n_points), Cint(n_coords), v, Cint(nl),
                  w, Cint(nr), cov, report)
        end
    end
    check(status)
    return _square_blocks(cov, n_points, m)
end

"""Posterior variance of `tr(A dH)` for one symmetric matrix per point."""
function model_hessian_trace_variance(model::Model, points, matrices;
                                      options::DerivativeOptions=derivative_options_defaults(),
                                      checked::Bool=true)
    r, n_points, n_coords = _point_rows(points)
    mats = matrices isa AbstractMatrix ? [matrices] : collect(matrices)
    length(mats) == n_points ||
        throw(ArgumentError("matrices must hold one matrix per point"))
    a = Float64[]
    for m in mats
        size(m) == (n_coords, n_coords) ||
            throw(ArgumentError("each matrix must be $(n_coords) x $(n_coords)"))
        append!(a, vec(permutedims(Matrix{Float64}(m))))
    end
    out = Vector{Float64}(undef, n_points)
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r a out opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_hessian_trace_variance_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r, Csize_t(length(r)), Cint(n_points), Cint(n_coords),
                  a, Csize_t(length(a)), out, Csize_t(n_points), report)
        else
            GC.@preserve model ccall((:gpr_model_hessian_trace_variance, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Cint, Cint,
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r, Cint(n_points), Cint(n_coords), a, out, report)
        end
    end
    check(status)
    return out
end

"""Posterior variance of the energy and of each gradient component per point."""
function model_posterior_variance_batch(model::Model, points;
                                        options::DerivativeOptions=derivative_options_defaults(),
                                        checked::Bool=true)
    r, n_points, n_coords = _point_rows(points)
    var_e = Vector{Float64}(undef, n_points)
    var_g = Vector{Float64}(undef, n_points * n_coords)
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r var_e var_g opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_posterior_variance_batch_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r, Csize_t(length(r)), Cint(n_points), Cint(n_coords),
                  var_e, Csize_t(n_points), var_g, Csize_t(length(var_g)), report)
        else
            GC.@preserve model ccall((:gpr_model_posterior_variance_batch, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Cint, Cint,
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r, Cint(n_points), Cint(n_coords), var_e, var_g, report)
        end
    end
    check(status)
    return (energy_variance=var_e, gradient_variance=_rows_matrix(var_g, n_points, n_coords))
end

"""
Joint posterior covariance of the energy and gradient channels over the rows
of `points`: a symmetric matrix of order `n_points * (1 + n_coords)`, every
energy first and then each gradient column. It is the covariance of the
latent function, without observation noise or calibration, so its diagonal
is not `model_posterior_variance_batch`.
"""
function model_posterior_covariance_batch(model::Model, points;
                                          options::DerivativeOptions=derivative_options_defaults(),
                                          checked::Bool=true)
    r, n_points, n_coords = _point_rows(points)
    order = n_points * (n_coords + 1)
    cov = Vector{Float64}(undef, order * order)
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r cov opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_posterior_covariance_batch_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r, Csize_t(length(r)), Cint(n_points), Cint(n_coords),
                  cov, Csize_t(length(cov)), report)
        else
            GC.@preserve model ccall((:gpr_model_posterior_covariance_batch, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Cint, Cint,
                   Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r, Cint(n_points), Cint(n_coords), cov, report)
        end
    end
    check(status)
    return _rows_matrix(cov, order, order)
end

"""
Condition on new oracle rows with the hyperparameters fixed, then predict
at `queries`. Equal to a fresh fit at those hyperparameters to roundoff.
"""
function model_condition_fixed(model::Model, positions, energies::AbstractVector{<:Real},
                               gradients, queries;
                               hessian=nothing, hvp=nothing,
                               options::DerivativeOptions=derivative_options_defaults(),
                               checked::Bool=true)
    if hessian !== nothing || hvp !== nothing
        return model_condition_fixed_hessian(model, positions, energies, gradients, queries;
                                             hessian, hvp, options, checked)
    end
    r_new, n_new, n_coords = _point_rows(positions)
    g_new, n_gr, n_gc = _point_rows(gradients)
    r_q, n_query, n_qc = _point_rows(queries)
    (n_gr == n_new && n_gc == n_coords && n_qc == n_coords) ||
        throw(ArgumentError("gradients and queries must match positions"))
    e_new = Vector{Float64}(energies)
    length(e_new) == n_new || throw(ArgumentError("one energy per new row"))
    e = Vector{Float64}(undef, n_query)
    g = Vector{Float64}(undef, n_query * n_coords)
    var_e = Vector{Float64}(undef, n_query)
    var_g = Vector{Float64}(undef, n_query * n_coords)
    opts = Ref(_sized(options))
    report = _derivative_report()
    status = GC.@preserve r_new e_new g_new r_q e g var_e var_g opts report begin
        if checked
            GC.@preserve model ccall((:gpr_model_condition_fixed_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                   Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r_new, Csize_t(length(r_new)), e_new,
                  Csize_t(n_new), g_new, Csize_t(length(g_new)), Cint(n_new),
                  r_q, Csize_t(length(r_q)), Cint(n_query), Cint(n_coords),
                  e, Csize_t(n_query), g, Csize_t(length(g)), var_e, Csize_t(n_query),
                  var_g, Csize_t(length(var_g)), report)
        else
            GC.@preserve model ccall((:gpr_model_condition_fixed, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Ptr{Cdouble},
                   Ptr{Cdouble}, Cint, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble},
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r_new, e_new, g_new, Cint(n_new), r_q,
                  Cint(n_query), Cint(n_coords), e, g, var_e, var_g, report)
        end
    end
    check(status)
    return (energy=e, gradient=_rows_matrix(g, n_query, n_coords), energy_variance=var_e,
            gradient_variance=_rows_matrix(var_g, n_query, n_coords), report=report[])
end

"""
Condition on a fixed point with an optional exact `hessian` or `hvp(direction)`
callback, then predict at `queries`. When recorded, `htst_half` at `positions`
uses the exact Hessian in the Vineyard prefactor instead of GP curvature.
"""
function model_condition_fixed_hessian(model::Model, positions,
                                       energies::AbstractVector{<:Real},
                                       gradients, queries;
                                       hessian=nothing, hvp=nothing,
                                       options::DerivativeOptions=derivative_options_defaults(),
                                       checked::Bool=true)
    r_new, n_new, n_coords = _point_rows(positions)
    g_new, n_gr, n_gc = _point_rows(gradients)
    r_q, n_query, n_qc = _point_rows(queries)
    (n_gr == n_new && n_gc == n_coords && n_qc == n_coords) ||
        throw(ArgumentError("gradients and queries must match positions"))
    e_new = Vector{Float64}(energies)
    length(e_new) == n_new || throw(ArgumentError("one energy per new row"))
    h_flat = if hessian === nothing
        Float64[]
    else
        size(hessian) == (n_coords, n_coords) ||
            throw(ArgumentError("hessian must be $(n_coords) x $(n_coords)"))
        vec(permutedims(Matrix{Float64}(hessian)))
    end
    e = Vector{Float64}(undef, n_query)
    g = Vector{Float64}(undef, n_query * n_coords)
    var_e = Vector{Float64}(undef, n_query)
    var_g = Vector{Float64}(undef, n_query * n_coords)
    opts = Ref(_sized(options))
    report = _derivative_report()
    cb = Callback(hvp)
    fn = hvp === nothing ? C_NULL : hvp_c[]
    status = GC.@preserve r_new e_new g_new h_flat r_q e g var_e var_g opts report cb begin
        h_ptr = hessian === nothing ? Ptr{Cdouble}(0) : pointer(h_flat)
        ud = hvp === nothing ? C_NULL : pointer_from_objref(cb)
        if checked
            GC.@preserve model ccall((:gpr_model_condition_fixed_hessian_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{Cvoid}, Ptr{Cvoid},
                   Ptr{Cdouble}, Csize_t, Cint, Cint,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{DerivativeReport}),
                  handle(model), opts, r_new, Csize_t(length(r_new)), e_new,
                  Csize_t(n_new), g_new, Csize_t(length(g_new)), Cint(n_new),
                  h_ptr, Csize_t(length(h_flat)), fn, ud,
                  r_q, Csize_t(length(r_q)), Cint(n_query), Cint(n_coords),
                  e, Csize_t(n_query), g, Csize_t(length(g)), var_e, Csize_t(n_query),
                  var_g, Csize_t(length(var_g)), report)
        else
            GC.@preserve model ccall((:gpr_model_condition_fixed_hessian, lib), Cint,
                  (Ptr{Cvoid}, Ptr{DerivativeOptions}, Ptr{Cdouble}, Ptr{Cdouble},
                   Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{Cvoid}, Ptr{Cvoid},
                   Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble},
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DerivativeReport}),
                  handle(model), opts, r_new, e_new, g_new, Cint(n_new),
                  h_ptr, fn, ud, r_q, Cint(n_query), Cint(n_coords),
                  e, g, var_e, var_g, report)
        end
    end
    cb.failed && _throw_callback_error(cb)
    check(status)
    return (energy=e, gradient=_rows_matrix(g, n_query, n_coords), energy_variance=var_e,
            gradient_variance=_rows_matrix(var_g, n_query, n_coords), report=report[])
end

_masses(::Nothing) = Float64[]
_masses(m::AbstractVector{<:Real}) = Vector{Float64}(m)
_mass_ptr(m::Vector{Float64}) = isempty(m) ? Ptr{Cdouble}(0) : pointer(m)

"""
The half of a caller's Hessian at `x`: `(half, frequencies)`. `masses` holds
one value per moving atom (`nothing`: unit masses).
"""
function htst_half_from_hessian(hessian::AbstractMatrix{<:Real}, x::AbstractVector{<:Real},
                                kind::Integer; options::HtstOptions=htst_options_defaults(),
                                masses=nothing, checked::Bool=true)
    xc = Vector{Float64}(x)
    n = length(xc)
    size(hessian) == (n, n) || throw(ArgumentError("hessian must be $(n) x $(n)"))
    h = vec(permutedims(Matrix{Float64}(hessian)))
    m = _masses(masses)
    freq = Vector{Float64}(undef, n)
    opts = Ref(_sized(options))
    half = _htst_half()
    status = GC.@preserve xc h m freq opts half begin
        if checked
            ccall((:gpr_htst_half_from_hessian_checked, lib), Cint,
                  (Ptr{HtstOptions}, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cdouble}, Csize_t,
                   Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble}, Csize_t, Ptr{HtstHalf}),
                  opts, _mass_ptr(m), Csize_t(length(m)), Cint(length(m)), h,
                  Csize_t(length(h)), xc, Csize_t(n), Cint(n), Cint(kind), freq,
                  Csize_t(n), half)
        else
            ccall((:gpr_htst_half_from_hessian, lib), Cint,
                  (Ptr{HtstOptions}, Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
                   Cint, Ptr{Cdouble}, Ptr{HtstHalf}),
                  opts, _mass_ptr(m), Cint(length(m)), h, xc, Cint(n), Cint(kind), freq, half)
        end
    end
    check(status)
    return (half=half[], frequencies=freq)
end

"""
The half at `x` from a trained `model` and an `oracle(positions) ->
(energy, gradient)`; the options' mode says which of the two it needs.
Returns `(half, frequencies, measured)`.
"""
function htst_half(x::AbstractVector{<:Real}, kind::Integer; model=nothing, oracle=nothing,
                   options::HtstOptions=htst_options_defaults(), masses=nothing,
                   checked::Bool=true)
    xc = Vector{Float64}(x)
    n = length(xc)
    m = _masses(masses)
    freq = Vector{Float64}(undef, n)
    meas = Vector{Cint}(undef, n)
    opts = Ref(_sized(options))
    half = _htst_half()
    cb = Callback(oracle)
    fn = oracle === nothing ? C_NULL : oracle_c[]
    status = GC.@preserve model xc m freq meas opts half cb begin
        mh = model === nothing ? C_NULL : handle(model::Model)
        ud = oracle === nothing ? C_NULL : pointer_from_objref(cb)
        if checked
            ccall((:gpr_htst_half_checked, lib), Cint,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{HtstOptions}, Ptr{Cdouble},
                   Csize_t, Cint, Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble},
                   Csize_t, Ptr{Cint}, Csize_t, Ptr{HtstHalf}),
                  mh, fn, ud, opts, _mass_ptr(m), Csize_t(length(m)), Cint(length(m)),
                  xc, Csize_t(n), Cint(n), Cint(kind), freq, Csize_t(n), meas,
                  Csize_t(n), half)
        else
            ccall((:gpr_htst_half, lib), Cint,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{HtstOptions}, Ptr{Cdouble},
                   Cint, Ptr{Cdouble}, Cint, Cint, Ptr{Cdouble}, Ptr{Cint}, Ptr{HtstHalf}),
                  mh, fn, ud, opts, _mass_ptr(m), Cint(length(m)), xc, Cint(n),
                  Cint(kind), freq, meas, half)
        end
    end
    cb.failed && _throw_callback_error(cb)
    check(status)
    return (half=half[], frequencies=freq, measured=meas .!= 0)
end

"""
`ln nu = minimum.ln_sum - saddle.ln_sum` and its GP-variance spread. Halves
computed with different `omega_scale` throw `GPR_ERR_UNIT_MISMATCH`.
"""
function htst_ln_prefactor(minimum::HtstHalf, saddle::HtstHalf)
    lo = Ref(minimum)
    hi = Ref(saddle)
    ln_nu = Ref{Cdouble}(0.0)
    ln_nu_std = Ref{Cdouble}(0.0)
    check(ccall((:gpr_htst_ln_prefactor, lib), Cint,
                (Ptr{HtstHalf}, Ptr{HtstHalf}, Ptr{Cdouble}, Ptr{Cdouble}),
                lo, hi, ln_nu, ln_nu_std))
    return (ln_nu=ln_nu[], ln_nu_std=ln_nu_std[])
end

"""
Opt the searches that follow on this thread into prefactor halves.
Searches stay off until this call. `nothing` sets enabled and SURROGATE,
which adds no oracle call.
"""
function request_prefactor(options::Union{Nothing,HtstOptions}=nothing; masses=nothing)
    m = _masses(masses)
    opts = options === nothing ? nothing : Ref(_sized(options))
    status = GC.@preserve m opts begin
        ptr = opts === nothing ? Ptr{HtstOptions}(0) :
              Base.unsafe_convert(Ptr{HtstOptions}, opts)
        ccall((:gpr_request_prefactor, lib), Cint,
              (Ptr{HtstOptions}, Ptr{Cdouble}, Cint), ptr, _mass_ptr(m), Cint(length(m)))
    end
    check(status)
    return nothing
end

"""
A half (`GPR_HTST_REACTANT`, `GPR_HTST_TRANSITION`, `GPR_HTST_PRODUCT`) of
the last search on this thread: `(half, frequencies, measured)`, the last
two `nothing` without `n_coords`.
"""
function search_prefactor(point::Integer; n_coords=nothing, checked::Bool=true)
    n = n_coords === nothing ? 0 : Int(n_coords)
    freq = n_coords === nothing ? nothing : Vector{Float64}(undef, n)
    meas = n_coords === nothing ? nothing : Vector{Cint}(undef, n)
    half = _htst_half()
    status = GC.@preserve freq meas half begin
        fp = freq === nothing ? Ptr{Cdouble}(0) : pointer(freq)
        mp = meas === nothing ? Ptr{Cint}(0) : pointer(meas)
        if checked
            ccall((:gpr_search_prefactor_checked, lib), Cint,
                  (Cint, Ptr{HtstHalf}, Ptr{Cdouble}, Csize_t, Ptr{Cint}, Csize_t, Cint),
                  Cint(point), half, fp, Csize_t(n), mp, Csize_t(n), Cint(n))
        else
            ccall((:gpr_search_prefactor, lib), Cint,
                  (Cint, Ptr{HtstHalf}, Ptr{Cdouble}, Ptr{Cint}, Cint),
                  Cint(point), half, fp, mp, Cint(n))
        end
    end
    check(status)
    return (half=half[], frequencies=freq, measured=meas === nothing ? nothing : meas .!= 0)
end

# The three halves of a GP NEB result; `nothing` for a point it did not compute.
function _neb_prefactor_halves(path::Ptr{Cvoid}, n_coords::Int)
    function one(point)
        half = _htst_half()
        status = ccall((:gpr_neb_result_prefactor, lib), Cint,
                       (Ptr{Cvoid}, Cint, Ptr{HtstHalf}, Ptr{Cdouble}, Ptr{Cint}, Cint),
                       path, Cint(point), half, Ptr{Cdouble}(0), Ptr{Cint}(0), Cint(0))
        Int(status) == 0 || return nothing
        # The probe reports the half's own length. Frozen atoms make it
        # shorter than the caller's full coordinate count.
        m = Int(half[].n_coords)
        m > 0 || return nothing
        freq = Vector{Float64}(undef, m)
        meas = Vector{Cint}(undef, m)
        check(ccall((:gpr_neb_result_prefactor_checked, lib), Cint,
                    (Ptr{Cvoid}, Cint, Ptr{HtstHalf}, Ptr{Cdouble}, Csize_t, Ptr{Cint},
                     Csize_t, Cint),
                    path, Cint(point), half, freq, Csize_t(m), meas,
                    Csize_t(m), Cint(m)))
        return (half=half[], frequencies=freq, measured=meas .!= 0)
    end
    return (reactant=one(GPR_HTST_REACTANT), transition=one(GPR_HTST_TRANSITION),
            product=one(GPR_HTST_PRODUCT))
end

# Scalar surrogate and parameter search (ABI 1.26)

optional_pointer(values) = values === nothing ? Ptr{Cdouble}(0) : pointer(values)
optional_length(values) = values === nothing ? 0 : length(values)

"""
Scalar Gaussian process over `dimension` coordinates for a noisy oracle.
`kernel` is `GPR_BQ_KERNEL_SE`, `GPR_BQ_KERNEL_MATERN32_ISOTROPIC` or
`GPR_BQ_KERNEL_MATERN52_ISOTROPIC`. Point matrices are `n x dimension`, one
row per point.
"""
mutable struct ScalarSurrogate
    ptr::Ptr{Cvoid}
    dimension::Int
    function ScalarSurrogate(dimension::Integer; kernel::Integer=GPR_BQ_KERNEL_SE)
        ptr = ccall((:gpr_sgp_create, lib), Ptr{Cvoid}, (Cint, Cint),
                    Cint(dimension), Cint(kernel))
        obj = new(check_ptr(ptr), Int(dimension))
        finalizer(destroy!, obj)
        return obj
    end
end

function handle(sgp::ScalarSurrogate)
    sgp.ptr == C_NULL && error("this scalar surrogate handle has been finalized")
    return sgp.ptr
end

function destroy!(sgp::ScalarSurrogate)
    ptr = sgp.ptr
    ptr == C_NULL && return nothing
    sgp.ptr = C_NULL
    ccall((:gpr_sgp_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

sgp_n_observations(sgp::ScalarSurrogate) =
    GC.@preserve sgp Int(ccall((:gpr_sgp_n_observations, lib), Cint, (Ptr{Cvoid},),
                               handle(sgp)))

function sgp_set_kernel!(sgp::ScalarSurrogate, kernel::Integer)
    GC.@preserve sgp check(ccall((:gpr_sgp_set_kernel, lib), Cint, (Ptr{Cvoid}, Cint),
                                 handle(sgp), Cint(kernel)))
    return sgp
end

"""Select the mean: `GPR_BQ_BASIS_NONE`, `GPR_BQ_BASIS_CONSTANT` or
`GPR_BQ_BASIS_AFFINE`."""
function sgp_set_mean_basis!(sgp::ScalarSurrogate, basis::Integer)
    GC.@preserve sgp check(ccall((:gpr_sgp_set_mean_basis, lib), Cint,
                                 (Ptr{Cvoid}, Cint), handle(sgp), Cint(basis)))
    return sgp
end

function sgp_set_hyperparameters!(sgp::ScalarSurrogate, length_scales,
                                  signal_variance::Real, noise_variance::Real)
    scales = Vector{Float64}(length_scales isa Real ? [length_scales] : length_scales)
    GC.@preserve sgp scales check(ccall(
        (:gpr_sgp_set_hyperparameters_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cdouble, Cdouble),
        handle(sgp), scales, length(scales), signal_variance, noise_variance))
    return sgp
end

function sgp_hyperparameters(sgp::ScalarSurrogate)
    scales = Vector{Float64}(undef, sgp.dimension)
    signal = Ref{Cdouble}(0.0)
    noise = Ref{Cdouble}(0.0)
    GC.@preserve sgp scales check(ccall(
        (:gpr_sgp_get_hyperparameters_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}),
        handle(sgp), scales, length(scales), signal, noise))
    return (length_scales=scales, signal_variance=signal[], noise_variance=noise[])
end

"""Append the rows of `x` with values `y`. `noise_var` holds one variance per
row; `nothing` selects the shared noise variance."""
function sgp_observe!(sgp::ScalarSurrogate, x::AbstractMatrix{<:Real}, y;
                      noise_var=nothing)
    flat, n, d = row_major(x)
    values = Vector{Float64}(y)
    noise = noise_var === nothing ? nothing : Vector{Float64}(noise_var)
    GC.@preserve sgp flat values noise check(ccall(
        (:gpr_sgp_observe_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
         Cint, Cint),
        handle(sgp), flat, length(flat), values, length(values),
        optional_pointer(noise), optional_length(noise), Cint(n), Cint(d)))
    return sgp
end

"""Condition on the rows and return the log marginal likelihood. With
`optimize` the hyperparameters are first fitted from `n_starts` starts."""
function sgp_fit!(sgp::ScalarSurrogate; optimize::Bool=false, n_starts::Integer=8)
    likelihood = Ref{Cdouble}(0.0)
    GC.@preserve sgp check(ccall((:gpr_sgp_fit_checked, lib), Cint,
                                 (Ptr{Cvoid}, Cint, Cint, Ptr{Cdouble}),
                                 handle(sgp), Cint(optimize), Cint(n_starts), likelihood))
    return likelihood[]
end

"""Mean and standard deviation at the rows of `x`. A zero `query_noise_var`
gives the latent standard deviation."""
function sgp_predict(sgp::ScalarSurrogate, x::AbstractMatrix{<:Real};
                     query_noise_var::Real=0.0)
    flat, n, d = row_major(x)
    mean = Vector{Float64}(undef, n)
    std = Vector{Float64}(undef, n)
    GC.@preserve sgp flat mean std check(ccall(
        (:gpr_sgp_predict_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Cint, Cdouble, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t),
        handle(sgp), flat, length(flat), Cint(n), Cint(d), query_noise_var,
        mean, length(mean), std, length(std)))
    return (mean=mean, std=std)
end

"""Decrease in latent predictive variance at `query` from separately lowering
each observed row's noise variance by `reductions` (ABI 1.27)."""
function sgp_noise_reduction(sgp::ScalarSurrogate,
                             query::AbstractVector{<:Real},
                             reductions::AbstractVector{<:Real})
    q = Float64.(query)
    red = Float64.(reductions)
    gains = Vector{Float64}(undef, length(red))
    GC.@preserve sgp q red gains check(ccall(
        (:gpr_sgp_noise_reduction_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t),
        handle(sgp), q, length(q), red, length(red), gains, length(gains)))
    return gains
end

"""
Gaussian process for the energy of one molecule that learns energies,
gradients and Hessians (ABI 1.30). `atom_types` holds one label per atom,
such as the atomic number. Position and gradient matrices are
`n x 3*n_atoms`, one row per geometry; Hessian arrays are
`3*n_atoms x 3*n_atoms x n`.
"""
mutable struct HessianSurrogate
    ptr::Ptr{Cvoid}
    n_coords::Int
    function HessianSurrogate(atom_types::AbstractVector{<:Integer})
        types = Vector{Cint}(atom_types)
        ptr = GC.@preserve types ccall((:gpr_hgp_create, lib), Ptr{Cvoid},
                                       (Ptr{Cint}, Csize_t), types, length(types))
        obj = new(check_ptr(ptr), 3 * length(types))
        finalizer(destroy!, obj)
        return obj
    end
end

function handle(hgp::HessianSurrogate)
    hgp.ptr == C_NULL && error("this Hessian surrogate handle has been finalized")
    return hgp.ptr
end

function destroy!(hgp::HessianSurrogate)
    ptr = hgp.ptr
    ptr == C_NULL && return nothing
    hgp.ptr = C_NULL
    ccall((:gpr_hgp_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

hgp_n_observations(hgp::HessianSurrogate) =
    GC.@preserve hgp Int(ccall((:gpr_hgp_n_observations, lib), Cint, (Ptr{Cvoid},),
                               handle(hgp)))

"""Length scales, ordered by pair of atom types, and the signal variance."""
function hgp_hyperparameters(hgp::HessianSurrogate)
    count = Ref{Cint}(0)
    signal = Ref{Cdouble}(0.0)
    signature_status(scales, len) = GC.@preserve hgp scales ccall(
        (:gpr_hgp_get_hyperparameters_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cint}, Ptr{Cdouble}),
        handle(hgp), scales, len, count, signal)
    check(signature_status(Ptr{Cdouble}(0), 0))
    scales = Vector{Float64}(undef, count[])
    check(signature_status(scales, length(scales)))
    return (length_scales=scales, signal_variance=signal[])
end

"""Append geometries, all with a Hessian or all without. The noises are
standard deviations of the given values."""
function hgp_observe!(hgp::HessianSurrogate, positions::AbstractMatrix{<:Real},
                      energies, gradients::AbstractMatrix{<:Real}; hessians=nothing,
                      noise_energy::Real=0.0, noise_gradient::Real=0.0,
                      noise_hessian::Real=0.0)
    x, n, d = row_major(positions)
    g, _, _ = row_major(gradients)
    e = Vector{Float64}(energies)
    h = hessians === nothing ? nothing : Vector{Float64}(vec(hessians))
    GC.@preserve hgp x e g h check(ccall(
        (:gpr_hgp_observe_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t, Cint, Cint, Cdouble, Cdouble, Cdouble),
        handle(hgp), x, length(x), e, length(e), g, length(g),
        optional_pointer(h), optional_length(h), Cint(n), Cint(d),
        noise_energy, noise_gradient, noise_hessian))
    return hgp
end

"""Condition on the geometries and return the log marginal likelihood. With
`optimize` the length scales are fitted first."""
function hgp_fit!(hgp::HessianSurrogate; optimize::Bool=true)
    likelihood = Ref{Cdouble}(0.0)
    GC.@preserve hgp check(ccall((:gpr_hgp_fit_checked, lib), Cint,
                                 (Ptr{Cvoid}, Cint, Ptr{Cdouble}),
                                 handle(hgp), Cint(optimize), likelihood))
    return likelihood[]
end

"""Posterior energies, gradients (one row per geometry), Hessians and the
standard deviations of the energies."""
function hgp_predict(hgp::HessianSurrogate, positions::AbstractMatrix{<:Real})
    x, n, d = row_major(positions)
    energy = Vector{Float64}(undef, n)
    gradient = Matrix{Float64}(undef, d, n)
    hessian = Array{Float64,3}(undef, d, d, n)
    std = Vector{Float64}(undef, n)
    GC.@preserve hgp x energy gradient hessian std check(ccall(
        (:gpr_hgp_predict_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Cint, Cint, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t),
        handle(hgp), x, length(x), Cint(n), Cint(d), energy, length(energy),
        gradient, length(gradient), hessian, length(hessian), std, length(std)))
    return (energy=energy, gradient=permutedims(gradient), hessian=hessian, std=std)
end

"""
Ask-and-tell minimization over the box `lower` to `upper`. `axis_kind` holds
one `GPR_PSEARCH_AXIS_*` value per axis, or `nothing` for linear axes. With
`noisy` the incumbent is the smallest posterior mean.
"""
mutable struct ParameterSearch
    ptr::Ptr{Cvoid}
    dimension::Int
    function ParameterSearch(lower, upper; axis_kind=nothing,
                             kernel::Integer=GPR_BQ_KERNEL_SE, noisy::Bool=false)
        lo = Vector{Float64}(lower)
        hi = Vector{Float64}(upper)
        kinds = axis_kind === nothing ? nothing : Vector{Cint}(axis_kind)
        ptr = GC.@preserve lo hi kinds ccall(
            (:gpr_psearch_create, lib), Ptr{Cvoid},
            (Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cint}, Csize_t, Cint, Cint,
             Cint),
            lo, length(lo), hi, length(hi),
            kinds === nothing ? Ptr{Cint}(0) : pointer(kinds),
            kinds === nothing ? 0 : length(kinds),
            Cint(length(lo)), Cint(kernel), Cint(noisy))
        obj = new(check_ptr(ptr), length(lo))
        finalizer(destroy!, obj)
        return obj
    end
end

function handle(search::ParameterSearch)
    search.ptr == C_NULL && error("this parameter search handle has been finalized")
    return search.ptr
end

function destroy!(search::ParameterSearch)
    ptr = search.ptr
    ptr == C_NULL && return nothing
    search.ptr = C_NULL
    ccall((:gpr_psearch_destroy, lib), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

"""Restrict the one-based `axis` to `values`; `categorical` marks unordered
labels. Call before the first observation or proposal."""
function psearch_set_allowed_values!(search::ParameterSearch, axis::Integer, values;
                                     categorical::Bool=false)
    allowed = Vector{Float64}(values)
    GC.@preserve search allowed check(ccall(
        (:gpr_psearch_set_allowed_values_checked, lib), Cint,
        (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Csize_t, Cint),
        handle(search), Cint(axis - 1), allowed, length(allowed), Cint(categorical)))
    return search
end

"""Report the rows of `x` with losses `y`. `constraint` is feasible at or
below zero."""
function psearch_observe!(search::ParameterSearch, x::AbstractMatrix{<:Real}, y;
                          noise_var=nothing, constraint=nothing)
    flat, n, d = row_major(x)
    values = Vector{Float64}(y)
    noise = noise_var === nothing ? nothing : Vector{Float64}(noise_var)
    margin = constraint === nothing ? nothing : Vector{Float64}(constraint)
    GC.@preserve search flat values noise margin check(ccall(
        (:gpr_psearch_observe_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t,
         Ptr{Cdouble}, Csize_t, Cint, Cint),
        handle(search), flat, length(flat), values, length(values),
        optional_pointer(noise), optional_length(noise),
        optional_pointer(margin), optional_length(margin), Cint(n), Cint(d)))
    return search
end

"""Up to `q` parameter vectors to evaluate next, one per row."""
function psearch_propose(search::ParameterSearch, q::Integer)
    d = search.dimension
    flat = Vector{Float64}(undef, max(q, 0) * d)
    proposed = Ref{Cint}(0)
    GC.@preserve search flat check(ccall(
        (:gpr_psearch_propose_checked, lib), Cint,
        (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Csize_t, Cint, Ptr{Cint}),
        handle(search), Cint(q), flat, length(flat), Cint(d), proposed))
    rows = Int(proposed[])
    out = Matrix{Float64}(undef, rows, d)
    for row in 1:rows, col in 1:d
        out[row, col] = flat[(row - 1) * d + col]
    end
    return out
end

"""The incumbent parameters and its loss (the posterior mean for a noisy
search)."""
function psearch_best(search::ParameterSearch)
    x = Vector{Float64}(undef, search.dimension)
    loss = Ref{Cdouble}(0.0)
    GC.@preserve search x check(ccall(
        (:gpr_psearch_best_checked, lib), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}),
        handle(search), x, length(x), loss))
    return (x=x, loss=loss[])
end
