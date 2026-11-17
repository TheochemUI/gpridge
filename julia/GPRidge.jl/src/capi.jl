const GPR_C_ABI_MAJOR = 1
const GPR_C_ABI_MINOR = 7
const GPR_MODEL_GP = Cint(0)
const GPR_MODEL_TP = Cint(1)
const NEB_STANDARD = Cint(0)
const NEB_AIE = Cint(1)
const NEB_OIE = Cint(2)
const NEB_GP_AIE = Cint(3)
const NEB_GP_OIE = Cint(4)
const NEB_GP_LOCAL = Cint(5)
const NORM_L2 = Cint(0)
const NORM_LINF = Cint(1)
const NORM_MAX_ATOM = Cint(2)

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

status_name(status::Integer) =
    unsafe_string(ccall((:gpr_status_name, lib[]), Ptr{Cchar}, (Cint,), Cint(status)))

backend_name() = unsafe_string(ccall((:gpr_backend_name, lib[]), Ptr{Cchar}, ()))

linalg_mode() = unsafe_string(ccall((:gpr_linalg_mode, lib[]), Ptr{Cchar}, ()))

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
        ptr = ccall((:gpr_atoms_create, lib[]), Ptr{Cvoid}, (Ptr{AtomsConfig},),
                    Base.unsafe_convert(Ptr{AtomsConfig}, pref))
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

function model_train(model::Model, positions::AbstractMatrix{<:Real},
                     energies::AbstractVector{<:Real}, gradients::AbstractMatrix{<:Real})
    flat_r, nobs, ncoord = row_major(positions)
    flat_g, grow, gcol = row_major(gradients)
    (grow, gcol) == (nobs, ncoord) ||
        throw(ArgumentError("gradients must have the same shape as positions"))
    length(energies) == nobs ||
        throw(ArgumentError("energies must have one value per observation"))
    flat_e = Vector{Float64}(energies)
    status = ccall((:gpr_model_train, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint),
                   handle(model), flat_r, flat_e, flat_g, Cint(nobs), Cint(ncoord))
    check(status)
    return model
end

function model_predict(model::Model, query::AbstractVector{<:Real})
    point = Vector{Float64}(query)
    energy = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = ccall((:gpr_model_predict, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
                   handle(model), point, energy, gradient, Cint(length(point)))
    check(status)
    return (energy=energy[], gradient=gradient)
end

function model_predict_variance(model::Model, query::AbstractVector{<:Real})
    point = Vector{Float64}(query)
    variance = Ref{Cdouble}()
    gradient = Vector{Float64}(undef, length(point))
    status = ccall((:gpr_model_predict_variance, lib[]), Cint,
                   (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint),
                   handle(model), point, variance, gradient, Cint(length(point)))
    check(status)
    return (variance=variance[], gradient=gradient)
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
        check(ccall((:gpr_neb_result_report, lib[]), Cint,
                    (Ptr{Cvoid}, Ptr{NebReport}),
                    path, Base.unsafe_convert(Ptr{NebReport}, report)))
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
        return (
            converged=filled.converged != 0,
            convergence_status=Int(filled.convergence_status),
            n_images=n_images,
            energies=energies,
            positions=positions,
            barrier=barrier,
            oracle_calls=Int(filled.oracle_calls),
            oracle_calls_to_convergence=Int(filled.oracle_calls_to_convergence),
            n_certificate_calls=Int(filled.n_certificate_calls),
            index=Int(filled.index),
            certified=filled.certified != 0,
            outer_iterations=Int(filled.outer_iterations),
        )
    finally
        ccall((:gpr_neb_result_destroy, lib[]), Cvoid, (Ptr{Cvoid},), path)
    end
end

function _run_oracle(body, oracle)
    callback = Callback(oracle)
    path = GC.@preserve callback begin
        body(pointer_from_objref(callback))
    end
    callback.failed && error(callback.message)
    return check_ptr(path)
end

"""
Nudged elastic band through `gpr_neb_search`.

`oracle(positions)` returns `(energy, gradient)`. `mode` is a `NEB_*` code.
A GP mode raises `GPRidgeError` with the C message.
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
        status = ccall((:gpr_dimer_search_report, lib[]), Cint,
                       (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerConfig},
                        Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint,
                        Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{DimerReport}),
                       pot, handle(atoms), initial, orient,
                       Base.unsafe_convert(Ptr{DimerConfig}, pref),
                       Ptr{Cdouble}(0), Ptr{Cdouble}(0), Ptr{Cdouble}(0), Cint(0),
                       saddle, energy, orient_out,
                       Base.unsafe_convert(Ptr{DimerReport}, report))
        ccall((:gpr_potential_destroy, lib[]), Cvoid, (Ptr{Cvoid},), pot)
        status
    end
    callback.failed && error(callback.message)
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
        energy=energy[],
        energy_zero_level=filled.energy_zero_level,
        positions=saddle,
        orientation=orient_out,
    )
end
