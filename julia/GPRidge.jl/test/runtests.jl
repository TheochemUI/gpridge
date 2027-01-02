using Test
using GPRidge

include("compiled_modules.jl")

# Optimizer iterations of the five-row Lennard-Jones fit at max_iter = 25: the
# MAP fit, and the marginal-likelihood fit that follows it. The count is the
# SCG steps plus the L-BFGS fallback. This fit stops with "library".
function fit_pins(stop_reason)
    stop_reason == "library" && return (map=18, marginal_likelihood=28)
    stop_reason == "tolerances" && return (map=14, marginal_likelihood=18)
    error("unpinned fit stop reason: $stop_reason")
end

@testset "C errors" begin
    err = try
        atoms_create(; n_atoms=4, actdist_fro=-1.0)
        nothing
    catch caught
        caught
    end
    @test err isa GPRidgeError
    @test occursin("actdist_fro", err.message)
    @test err.message == last_error_message()
    @test err.status_name == "GPR_ERR_INVALID_ARG"
    @test err.status_name == status_name(err.status)

    err = try
        neb_search(x -> (0.0, x), [0.0, 0.0], [1.0, 0.0]; n_images=1, mode=NEB_GP_OIE)
        nothing
    catch caught
        caught
    end
    @test err isa GPRidgeError
    @test occursin("gpr_neb_search_gp", err.message)
    @test err.message == last_error_message()
    @test err.status_name == "GPR_ERR_INVALID_ARG"

    out = neb_search(
        x -> (sum(x .* x) / 2, x),
        [0.0, 0.0, 0.0, 0.4, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.6, 0.0, 0.0];
        n_images=2,
        max_outer_iter=3,
        conv_tol=1.0,
    )
    @test out.n_images >= 2
    @test out.gp_used
end

@testset "atoms" begin
    simple = atoms_simple(5)
    @test atoms_n_moving(simple) == 5
    @test atoms_n_pairtypes(simple) == 1
    frozen = atoms_create(;
        n_atoms=4,
        frozen=[0, 1, 0, 1],
        types=[0, 1, 0, 1],
        atomic_numbers=[1, 29, 1, 29],
    )
    @test atoms_n_moving(frozen) == 2
    @test atoms_n_pairtypes(frozen) == 3
end

@testset "Bayesian quadrature runtime surface" begin
    public_api = names(GPRidge)
    for name in (
        :BQConfig, :BQIntegralReport, :BQUncertainty, :BQLooReport, :BQFitReport,
        :GPR_BQ_KERNEL_SE, :GPR_BQ_HYPER_FIXED, :GPR_BQ_MEASURE_GAUSSIAN,
        :GPR_BQ_BASIS_AFFINE, :bq_set_basis!, :bq_basis,
        :bq_integrate_measure, :bq_integrate_uncertainty,
    )
        @test name in public_api
    end
    bq = BayesianQuadrature()
    x = reshape([0.0, 0.2, 0.5, 0.75, 1.0], :, 1)
    y = vec(x) .^ 2
    noise = [1e-6, 2e-6, 4e-6, 8e-6, 16e-6]
    bq_train!(bq, x, y, noise)
    integral = bq_integrate(bq, [0.0], [1.0])
    tolerance = 1e-13
    @test isapprox(integral.mean, 0.3357620041489735; atol=tolerance, rtol=0.0)
    @test isapprox(
        integral.variance, 6.6371206824763728e-5; atol=tolerance, rtol=0.0
    )
    limits = reshape([0.2, 0.5, 0.8, 1.0], :, 1)
    draws = bq_sample_cumulative(bq, [0.0], limits, 3; seed=UInt64(0x5eed))
    @test size(draws) == (3, 4)
    reference_draws = [
        0.011793572578657029 0.036262934735942817 0.17268114691429148 0.33107283105076507
        0.0078152101282961579 0.031999031457987458 0.16181680117922043 0.33719084200326394
        0.0051005035037447726 0.036773139046359538 0.16950851442775566 0.32635966793189652
    ]
    @test isapprox(draws, reference_draws; atol=tolerance, rtol=0.0)
    candidates = reshape([0.1, 0.4, 0.9], :, 1)
    reductions = bq_candidate_variance_reduction(
        bq, [0.0], [1.0], candidates, nothing
    )
    @test length(reductions) == 3
    selected = bq_select_batch_candidates(
        bq, [0.0], [1.0], candidates, nothing, 2
    )
    @test length(selected.indices) == 2
    report = bq_calibrate_loo(bq, 0.9)
    @test report.components == 5
    scores = bq_calibrate_loo_scores(bq, 0.9)
    @test scores.report.summary.components == 5
    @test length(scores.z_scores) == 5
end

# Every gpr_bq_* function is reached with a closed-form value. One noiseless
# observation (x0 = 0.3, y = 1.5) of a squared-exponential process with signal
# variance 2 and length scale 0.5 and no mean basis. The same constants are
# pinned in the C, C++, Python, Rust, R and Fortran tests.
function bq_test_config(; kwargs...)
    base = bq_config_defaults()
    values = Dict(name => getfield(base, name) for name in fieldnames(BQConfig))
    defaults = (dimension=1, kernel=GPR_BQ_KERNEL_SE, hyper_mode=GPR_BQ_HYPER_FIXED,
                magn_sigma2=2.0, lengthscale=0.5, use_prior_mean=0)
    for (name, value) in pairs(merge(defaults, (; kwargs...)))
        values[name] = convert(fieldtype(BQConfig, name), value)
    end
    return BQConfig((values[name] for name in fieldnames(BQConfig))...)
end

function bq_scenario(; kwargs...)
    bq = BayesianQuadrature(bq_test_config(; kwargs...))
    bq_train!(bq, reshape([0.3], 1, 1), [1.5], [0.0])
    return bq
end

bq_status(f) = try
    f()
    nothing
catch caught
    caught isa GPRidgeError ? Int(caught.status) : rethrow()
end

const BQ_CLOSED_FORM = 1e-10

@testset "Bayesian quadrature closed forms through every binding call" begin
    ard = BayesianQuadrature(bq_test_config(; dimension=3, ard=1))
    @test bq_dimension(ard) == 3
    @test bq_n_lengthscales(ard) == 3
    @test bq_n_observations(ard) == 0
    @test bq_n_lengthscales(BayesianQuadrature(bq_test_config(; dimension=3, ard=0))) == 1
    @test bq_status(() -> BayesianQuadrature(bq_test_config(; dimension=0))) ==
          Int(GPR_ERR_INVALID_ARG)

    bq = bq_scenario()
    at_x0 = bq_predict(bq, reshape([0.3], 1, 1))
    @test isapprox(at_x0.mean[1], 1.5; atol=BQ_CLOSED_FORM, rtol=0.0)
    @test isapprox(at_x0.variance[1], 0.0; atol=BQ_CLOSED_FORM, rtol=0.0)
    away = bq_predict(bq, reshape([0.8], 1, 1))
    @test isapprox(away.mean[1], 0.9097959895689501; atol=BQ_CLOSED_FORM, rtol=0.0)
    @test isapprox(away.variance[1], 1.2642411176571153; atol=BQ_CLOSED_FORM, rtol=0.0)
    z = bq_kernel_mean(bq, [0.0], [1.0], reshape([0.3], 1, 1))
    @test isapprox(z[1], 1.6167507298728494; atol=BQ_CLOSED_FORM, rtol=0.0)
    @test isapprox(bq_kernel_double_integral(bq, [0.0], [1.0]), 1.527911309881829;
                   atol=BQ_CLOSED_FORM, rtol=0.0)

    @test bq_magn_sigma2(bq) == 2.0
    @test bq_extra_sigma2(bq) == 0.0
    @test bq_lengthscales(bq) == [0.5]
    bq_set_lengthscales!(bq, [0.25])
    @test bq_lengthscales(bq) == [0.25]
    @test bq_magn_sigma2(bq) == 2.0
    @test isapprox(bq_predict(bq, reshape([0.8], 1, 1)).mean[1], 0.20300292485491905;
                   atol=BQ_CLOSED_FORM, rtol=0.0)
    bq_set_magn_sigma2!(bq, 3.0)
    @test bq_magn_sigma2(bq) == 3.0
    @test bq_lengthscales(bq) == [0.25]
    @test isapprox(bq_predict(bq, reshape([0.8], 1, 1)).variance[1], 2.9450530833337973;
                   atol=BQ_CLOSED_FORM, rtol=0.0)
    bq_set_extra_sigma2!(bq, 0.5)
    @test bq_extra_sigma2(bq) == 0.5
    pinned = bq_predict(bq, reshape([0.3], 1, 1))
    @test isapprox(pinned.mean[1], 1.2857142857142858; atol=BQ_CLOSED_FORM, rtol=0.0)
    @test isapprox(pinned.variance[1], 0.4285714285714284; atol=BQ_CLOSED_FORM, rtol=0.0)
    invalid = Int(GPR_ERR_INVALID_ARG)
    @test bq_status(() -> bq_set_lengthscales!(bq, [-1.0])) == invalid
    @test bq_status(() -> bq_set_magn_sigma2!(bq, 0.0)) == invalid
    @test bq_status(() -> bq_set_extra_sigma2!(bq, -0.5)) == invalid
    @test bq_magn_sigma2(bq) == 3.0
end

@testset "Bayesian quadrature signal variance keeps trained ARD scales" begin
    bq = BayesianQuadrature(bq_test_config(; dimension=2, ard=1,
                                           hyper_mode=GPR_BQ_HYPER_ML, magn_sigma2=0.0))
    x = [0.10 0.15; 0.85 0.20; 0.30 0.80; 0.70 0.75; 0.50 0.45; 0.05 0.60]
    bq_train!(bq, x, sin.(6.0 .* x[:, 1]) .+ 0.2 .* x[:, 2], fill(1e-6, 6))
    trained = bq_lengthscales(bq)
    @test abs(trained[1] - trained[2]) > 1e-3
    bq_set_magn_sigma2!(bq, 2.5)
    @test bq_lengthscales(bq) == trained
    signal = bq_magn_sigma2(bq)
    bq_set_lengthscales!(bq, trained)
    @test bq_magn_sigma2(bq) == signal
end

@testset "Bayesian quadrature reset and basis" begin
    bq = bq_scenario()
    @test bq_n_observations(bq) == 1
    bq_reset!(bq, bq_test_config(; dimension=2, ard=1))
    @test bq_n_observations(bq) == 0
    @test bq_dimension(bq) == 2
    @test bq_n_lengthscales(bq) == 2
    @test bq_status(() -> bq_integrate(bq, [0.0, 0.0], [1.0, 1.0])) ==
          Int(GPR_ERR_NOT_TRAINED)
    @test bq_status(() -> bq_reset!(bq, bq_test_config(; dimension=0))) ==
          Int(GPR_ERR_INVALID_ARG)
    @test bq_dimension(bq) == 2

    bq = bq_scenario()
    @test bq_basis(bq) == GPR_BQ_BASIS_FOLLOW_CONFIG
    for wanted in (GPR_BQ_BASIS_CONSTANT, GPR_BQ_BASIS_NONE, GPR_BQ_BASIS_FOLLOW_CONFIG)
        bq_set_basis!(bq, wanted)
        @test bq_basis(bq) == wanted
    end
    @test bq_status(() -> bq_set_basis!(bq, GPR_BQ_BASIS_AFFINE)) ==
          Int(GPR_ERR_INVALID_ARG)
    @test bq_basis(bq) == GPR_BQ_BASIS_FOLLOW_CONFIG
end

@testset "Bayesian quadrature measures integrate exactly" begin
    bq = BayesianQuadrature(bq_test_config(; use_prior_mean=1))
    bq_train!(bq, reshape([0.2, 0.5, 0.8], 3, 1), fill(3.7, 3), zeros(3))
    mean, _, mass = bq_integrate_measure(bq, GPR_BQ_MEASURE_GAUSSIAN, [0.0], [2.0],
                                         [0.4], [0.09])
    @test isapprox(mean, 3.7; atol=1e-12, rtol=0.0)
    @test mass == 1.0
    mean, _, mass = bq_integrate_measure(bq, GPR_BQ_MEASURE_LEBESGUE_BOX, [0.0], [2.0],
                                         Float64[], Float64[])
    @test isapprox(mean, 7.4; atol=1e-12, rtol=0.0)
    @test mass == 2.0
    mean, _, _ = bq_integrate_measure(bq, GPR_BQ_MEASURE_UNIFORM_BOX, [0.0], [2.0],
                                      Float64[], Float64[])
    @test isapprox(mean, 3.7; atol=1e-12, rtol=0.0)
    uncertainty = bq_integrate_uncertainty(bq, GPR_BQ_MEASURE_GAUSSIAN, [0.0], [2.0],
                                           [0.4], [0.09])
    @test isapprox(uncertainty.mean, 3.7; atol=1e-12, rtol=0.0)
    @test uncertainty.measure_mass == 1.0

    affine = BayesianQuadrature(bq_test_config())
    bq_set_basis!(affine, GPR_BQ_BASIS_AFFINE)
    bq_train!(affine, reshape([0.1, 0.4, 0.9], 3, 1), [1.3, 1.9, 2.9], zeros(3))
    line, _, _ = bq_integrate_measure(affine, GPR_BQ_MEASURE_GAUSSIAN, [0.0], [1.0],
                                      [0.5], [0.04])
    @test isapprox(line, 2.1; atol=1e-12, rtol=0.0)
end

@testset "Bayesian quadrature append, fit, selection and calibration" begin
    bq = BayesianQuadrature(bq_test_config(; magn_sigma2=1.0, lengthscale=0.4))
    bq_train!(bq, reshape([0.0, 0.3, 0.6], 3, 1), [0.0, 0.09, 0.36], fill(1e-8, 3))
    bq_append!(bq, reshape([0.9, 1.0], 2, 1), [0.81, 1.0], fill(1e-8, 2); refit=false)
    @test bq_n_observations(bq) == 5
    @test bq_lengthscales(bq) == [0.4]
    @test isapprox(bq_predict(bq, reshape([1.0], 1, 1)).mean[1], 1.0; atol=1e-5, rtol=0.0)
    fit = bq_fit_hyperparameters!(bq, GPR_BQ_HYPER_ML)
    @test fit.report.n_lengthscales == 1
    @test fit.report.failed_trials == 0
    @test fit.lengthscales == bq_lengthscales(bq)
    @test fit.report.signal_variance == bq_magn_sigma2(bq)
    @test isfinite(fit.report.objective)

    bq = BayesianQuadrature(bq_test_config(; use_prior_mean=1))
    bq_train!(bq, reshape([0.1, 0.9], 2, 1), [0.2, 0.4], fill(1e-6, 2))
    candidates = reshape([0.15, 0.5, 0.52, 0.95], 4, 1)
    reductions = bq_candidate_variance_reduction(bq, [0.0], [1.0], candidates, nothing)
    selected = bq_select_batch_candidates(bq, [0.0], [1.0], candidates, nothing, 2)
    best = argmax(reductions) - 1
    @test selected.indices[1] == best
    @test isapprox(selected.reductions[1], reductions[best + 1]; atol=1e-12, rtol=0.0)
    @test selected.indices[2] != selected.indices[1]

    bq = BayesianQuadrature(bq_test_config(; use_prior_mean=1))
    bq_train!(bq, reshape([0.0, 0.25, 0.5, 0.75, 1.0], 5, 1),
              [-0.6, -0.1, 0.4, 0.9, 1.4], [0.0, 1e-4, 2e-4, 1e-4, 0.0])
    integral = bq_integrate(bq, [0.0], [1.0])
    report = bq_integrate_report(bq, [0.0], [1.0])
    @test report.mean == integral.mean
    limits = reshape([0.25, 0.75, 1.0], 3, 1)
    cumulative = bq_integrate_cumulative(bq, [0.0], limits)
    @test length(cumulative.mean) == 3
    @test isapprox(cumulative.covariance[3, 3], integral.variance; atol=1e-10, rtol=0.0)
    first_draws = bq_sample_cumulative(bq, [0.0], limits, 4; seed=UInt64(7))
    @test first_draws == bq_sample_cumulative(bq, [0.0], limits, 4; seed=UInt64(7))
    @test bq_calibrate_loo(bq, 0.9).components == 5
    @test length(bq_calibrate_loo_scores(bq, 0.9).z_scores) == 5
end

@testset "Bayesian quadrature explicit box" begin
    bq = BayesianQuadrature(bq_test_config(; use_prior_mean=1))
    bq_train_bounded!(bq, reshape([0.2, 0.5, 0.8], 3, 1), fill(3.7, 3), zeros(3),
                      [0.0], [2.0])
    @test bq_n_observations(bq) == 3
    @test isapprox(bq_integrate(bq, [0.0], [2.0]).mean, 7.4; atol=1e-12, rtol=0.0)
    @test bq_status(() -> bq_append!(bq, reshape([2.5], 1, 1), [3.7], [0.0])) ==
          Int(GPR_ERR_INVALID_ARG)
    @test bq_n_observations(bq) == 3
    GPRidge.destroy!(bq)
    @test_throws ErrorException bq_dimension(bq)
end

# A handle read by handle(bq) is a raw pointer, so the Julia object that owns
# it must stay reachable until the C call returns, or its finalizer may free
# the handle first. This checks the source of every wrapper that passes one:
# structural, because a collection between handle(bq) and the call cannot be
# provoked on demand.
@testset "Bayesian quadrature calls keep the handle owner alive" begin
    source = read(joinpath(dirname(pathof(GPRidge)), "capi.jl"), String)
    lines = split(source, '\n')
    calls = [i for i in eachindex(lines)
             if occursin("ccall((:gpr_bq_", lines[i]) &&
                !occursin("gpr_bq_config_defaults", lines[i]) &&
                !occursin("gpr_bq_create", lines[i]) &&
                !occursin("gpr_bq_destroy", lines[i])]
    @test length(calls) == 29
    unprotected = [i for i in calls
                   if !any(occursin(r"GC\.@preserve[^\n]*\bbq\b", lines[j])
                           for j in max(1, i - 2):i)]
    @test isempty(unprotected)
end

@testset "uninitialised model length scales" begin
    # gpr_model_n_lengthscales is 0 before model_init, and
    # gpr_model_get_lengthscales returns GPR_ERR_INVALID_ARG for that model.
    model = model_create(GPR_MODEL_GP)
    err = try
        model_lengthscales(model)
        nothing
    catch caught
        caught
    end
    @test err isa GPRidgeError
    @test err.status_name == "GPR_ERR_INVALID_ARG"
    @test err.message == last_error_message()
    @test err.status_name == status_name(err.status)
end

# Julia 1.12 and later read locals and globals into temporaries before they use
# them, and Julia 1.13 writes the target of a ccall as a tuple expression. The
# checks below read the form of Julia 1.10, so put both back.
function _plain_lowered(ci)
    function plain(arg)
        if arg isa Core.SSAValue
            def = ci.code[arg.id]
            return def isa Core.SlotNumber || def isa GlobalRef ? def : arg
        elseif arg isa Expr
            return Expr(arg.head, map(plain, arg.args)...)
        end
        return arg
    end
    function plain_target(stmt)
        stmt isa Expr || return stmt
        if stmt.head === :(=)
            return Expr(:(=), stmt.args[1], plain_target(stmt.args[2]))
        elseif stmt.head === :foreigncall && stmt.args[1] isa Expr &&
               stmt.args[1].head === :tuple
            name = GlobalRef(Core, :tuple)
            return Expr(:foreigncall, Expr(:call, name, stmt.args[1].args...),
                        stmt.args[2:end]...)
        end
        return stmt
    end
    ci.code = Any[plain_target(plain(stmt)) for stmt in ci.code]
    return ci
end

# handle(model) is a raw pointer, so the model must stay reachable until each
# C call in model_lengthscales returns, or its finalizer may free the handle
# first. Inspect the lowered IR so the test checks the compiler's GC preserve
# regions directly rather than matching source text.
@testset "model_lengthscales keeps the model handle alive" begin
    ci = _plain_lowered(only(code_lowered(model_lengthscales, (Model,))))
    slot_for(name::Symbol) = Core.SlotNumber(findfirst(==(name), ci.slotnames))
    model_slot = slot_for(:model)
    out_slot = slot_for(:out)
    dummy_slot = slot_for(:dummy)

    active = Dict{Int, Set{Any}}()
    preserved = Dict{Symbol, Set{Any}}()
    for (idx, stmt) in enumerate(ci.code)
        if stmt isa Expr && stmt.head === :gc_preserve_begin
            active[idx] = Set{Any}(stmt.args)
        elseif stmt isa Expr && stmt.head === :gc_preserve_end
            for tok in stmt.args
                tok isa Core.SSAValue && delete!(active, tok.id)
            end
        else
            fcall = if stmt isa Expr && stmt.head === :foreigncall
                stmt
            elseif stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 &&
                   stmt.args[2] isa Expr && stmt.args[2].head === :foreigncall
                stmt.args[2]
            else
                nothing
            end
            if fcall !== nothing
                target = fcall.args[1]
                sym = if target isa Expr && target.head === :call && length(target.args) >= 2 &&
                         target.args[2] isa QuoteNode && target.args[2].value isa Symbol
                    target.args[2].value
                elseif target isa Tuple && !isempty(target) && target[1] isa Symbol
                    target[1]
                else
                    nothing
                end
                if sym !== nothing
                    roots = Set{Any}()
                    for s in values(active)
                        union!(roots, s)
                    end
                    preserved[sym] = roots
                end
            end
        end
    end

    @test haskey(preserved, :gpr_model_n_lengthscales)
    @test model_slot in preserved[:gpr_model_n_lengthscales]
    @test haskey(preserved, :gpr_model_get_lengthscales)
    @test model_slot in preserved[:gpr_model_get_lengthscales]
    @test out_slot in preserved[:gpr_model_get_lengthscales]
    @test dummy_slot in preserved[:gpr_model_get_lengthscales]
    @test isempty(active)
end

# The Julia reference trains a Lennard-Jones model and predicts at the first
# row (docs/orgmode/reference/bindings/r_julia.org). model_init, model_train
# and model_predict pass handle(model), a raw pointer, into ccall. The
# finalizer on Model frees that pointer when the object is collected, so the
# model has to stay reachable until each of those calls returns. The same
# rule covers every other model_* wrapper. model_init also passes
# handle(atoms). Atoms has the same finalizer, and gpr_model_init reads
# atoms->config, so that call roots the atoms slot as well. A collection in
# that window cannot be provoked on demand; the lowered IR is the check, as
# for model_lengthscales.
function _foreign_preserves(ci)
    active = Dict{Int, Set{Any}}()
    found = Tuple{Symbol, Set{Any}}[]
    for (idx, stmt) in enumerate(ci.code)
        if stmt isa Expr && stmt.head === :gc_preserve_begin
            active[idx] = Set{Any}(stmt.args)
        elseif stmt isa Expr && stmt.head === :gc_preserve_end
            for tok in stmt.args
                tok isa Core.SSAValue && delete!(active, tok.id)
            end
        else
            fcall = if stmt isa Expr && stmt.head === :foreigncall
                stmt
            elseif stmt isa Expr && stmt.head === :(=) && length(stmt.args) == 2 &&
                   stmt.args[2] isa Expr && stmt.args[2].head === :foreigncall
                stmt.args[2]
            else
                nothing
            end
            fcall === nothing && continue
            target = fcall.args[1]
            sym = if target isa Expr && target.head === :call && length(target.args) >= 2 &&
                     target.args[2] isa QuoteNode && target.args[2].value isa Symbol
                target.args[2].value
            elseif target isa Tuple && !isempty(target) && target[1] isa Symbol
                target[1]
            else
                nothing
            end
            sym === nothing && continue
            roots = Set{Any}()
            for rooted in values(active)
                union!(roots, rooted)
            end
            push!(found, (sym, roots))
        end
    end
    return found
end

function _body_methods(m::Method)
    isempty(Base.kwarg_decl(m)) && return Method[m]
    return collect(methods(Base.bodyfunction(m)))
end

function _lowered_method(m::Method)
    sig = Base.unwrap_unionall(m.sig)
    f = sig.parameters[1].instance
    argt = Tuple{sig.parameters[2:end]...}
    return _plain_lowered(only(code_lowered(f, argt)))
end

@testset "model calls keep the model handle alive" begin
    # gpr_model_create builds the handle. gpr_model_config_defaults takes no
    # model. Every other gpr_model_* ccall in a model_* wrapper passes one.
    skip_syms = Set((:gpr_model_create, :gpr_model_destroy, :gpr_model_config_defaults))
    source = read(joinpath(dirname(pathof(GPRidge)), "capi.jl"), String)
    source_calls = 0
    cursor = 1
    while true
        found_at = findnext("ccall((:gpr_model_", source, cursor)
        found_at === nothing && break
        open_at = findnext('(', source, first(found_at))
        depth = 0
        close_at = open_at
        while close_at <= lastindex(source)
            ch = source[close_at]
            if ch == '('
                depth += 1
            elseif ch == ')'
                depth -= 1
                depth == 0 && break
            end
            close_at = nextind(source, close_at)
        end
        expr = source[first(found_at):close_at]
        occursin("handle(model)", expr) && (source_calls += 1)
        cursor = nextind(source, close_at)
    end

    gaps = Tuple{String, Symbol}[]
    seen = Set{Tuple{String, Symbol}}()
    ir_calls = 0
    init_atoms_slot = nothing
    init_atoms_roots = Set{Any}()
    for name in sort!(String.(names(GPRidge)))
        startswith(name, "model_") || continue
        f = getproperty(GPRidge, Symbol(name))
        f isa Function || continue
        for m in methods(f)
            m.module == GPRidge || continue
            sig = Base.unwrap_unionall(m.sig)
            any(==(Model), sig.parameters) || continue
            for bm in _body_methods(m)
                ci = _lowered_method(bm)
                slot = findfirst(==(:model), ci.slotnames)
                if slot === nothing
                    push!(gaps, (name, :model))
                    continue
                end
                model_slot = Core.SlotNumber(slot)
                atoms_idx = findfirst(==(:atoms), ci.slotnames)
                atoms_slot = atoms_idx === nothing ? nothing : Core.SlotNumber(atoms_idx)
                for (sym, roots) in _foreign_preserves(ci)
                    startswith(string(sym), "gpr_model_") || continue
                    sym in skip_syms && continue
                    ir_calls += 1
                    push!(seen, (name, sym))
                    rooted = model_slot in roots
                    if (name, sym) == ("model_init", :gpr_model_init)
                        init_atoms_slot = atoms_slot
                        init_atoms_roots = copy(roots)
                        rooted = rooted && atoms_slot !== nothing && atoms_slot in roots
                    end
                    rooted || push!(gaps, (name, sym))
                end
            end
        end
    end
    @test source_calls == ir_calls
    if !isempty(gaps)
        println("unprotected model ccalls: ", length(gaps))
        for (name, sym) in gaps
            println("  ", name, " ", sym)
        end
    end
    @test isempty(gaps)
    # Documented Lennard-Jones sequence: model_init, model_train, model_predict.
    for pair in (("model_init", :gpr_model_init),
                 ("model_train", :gpr_model_train),
                 ("model_train", :gpr_model_train_checked),
                 ("model_predict", :gpr_model_predict),
                 ("model_predict", :gpr_model_predict_checked))
        @test pair in seen
        @test !(pair in gaps)
    end
    # ("model_init", :gpr_model_init) roots the atoms slot, not only model.
    @test init_atoms_slot !== nothing
    @test init_atoms_slot in init_atoms_roots

    # htst_half accepts a Model via keyword argument and passes handle(model)
    # into gpr_htst_half[_checked]; model must stay rooted across both calls.
    htst_seen = Set{Symbol}()
    htst_gaps = Symbol[]
    for m in methods(htst_half)
        m.module == GPRidge || continue
        for bm in _body_methods(m)
            ci = _lowered_method(bm)
            slot = findfirst(==(:model), ci.slotnames)
            @test slot !== nothing
            model_slot = Core.SlotNumber(slot)
            for (sym, roots) in _foreign_preserves(ci)
                sym in (:gpr_htst_half, :gpr_htst_half_checked) || continue
                push!(htst_seen, sym)
                (model_slot in roots) || push!(htst_gaps, sym)
            end
        end
    end
    @test :gpr_htst_half in htst_seen
    @test :gpr_htst_half_checked in htst_seen
    @test isempty(htst_gaps)

    # model_fit_stop_reason keeps :model rooted across unsafe_string as well.
    stop_ci = _plain_lowered(only(code_lowered(model_fit_stop_reason, (Model,))))
    stop_model_slot = Core.SlotNumber(findfirst(==(:model), stop_ci.slotnames))
    stop_active = Dict{Int, Set{Any}}()
    stop_str_rooted = false
    for (idx, stmt) in enumerate(stop_ci.code)
        if stmt isa Expr && stmt.head === :gc_preserve_begin
            stop_active[idx] = Set{Any}(stmt.args)
        elseif stmt isa Expr && stmt.head === :gc_preserve_end
            for tok in stmt.args
                tok isa Core.SSAValue && delete!(stop_active, tok.id)
            end
        elseif stmt isa Expr && stmt.head === :call && !isempty(stmt.args) &&
               stmt.args[1] == GlobalRef(GPRidge, :unsafe_string)
            stop_str_rooted = any(s -> stop_model_slot in s, values(stop_active))
        end
    end
    @test stop_str_rooted
end

function _root_names(ci, roots)
    out = Set{Symbol}()
    for r in roots
        if r isa Core.SlotNumber
            push!(out, ci.slotnames[r.id])
        elseif r isa Core.SSAValue
            stmt = ci.code[r.id]
            if stmt isa Expr && stmt.head === :call && length(stmt.args) >= 3 &&
               stmt.args[1] == GlobalRef(Core, :getfield) && stmt.args[3] isa QuoteNode
                push!(out, stmt.args[3].value)
            end
        end
    end
    return out
end

function _handle_var(ci, expr)
    if expr isa Expr && expr.head === :(=) && length(expr.args) == 2
        return _handle_var(ci, expr.args[2])
    end
    if expr isa Expr && expr.head === :call && length(expr.args) == 2 &&
       expr.args[1] == GlobalRef(GPRidge, :handle)
        arg = expr.args[2]
        if arg isa Core.SlotNumber
            return ci.slotnames[arg.id]
        elseif arg isa Core.SSAValue
            def = ci.code[arg.id]
            if def isa Expr && def.head === :call && length(def.args) >= 3 &&
               def.args[1] == GlobalRef(Core, :getfield) && def.args[3] isa QuoteNode
                return def.args[3].value
            elseif def isa Expr && def.head === :call && length(def.args) >= 2 &&
                   def.args[1] == GlobalRef(Core, :typeassert) && def.args[2] isa Core.SlotNumber
                return ci.slotnames[def.args[2].id]
            end
        end
    end
    return nothing
end

@testset "all handle-passing ccalls keep their handle owners alive" begin
    # Helper ccalls inside wrappers that do not take the wrapper's handle.
    non_handle_syms = Set((:gpr_last_status, :gpr_model_config_defaults,
                           :gpr_dimer_config_defaults, :gpr_potential_from_force,
                           :gpr_potential_destroy))
    seen_methods = Set{Method}()
    atoms_syms = Set{Symbol}()
    gaps = Tuple{String, Symbol, Set{Symbol}}[]
    for name in sort!(names(GPRidge; all=true))
        isdefined(GPRidge, name) || continue
        val = getproperty(GPRidge, name)
        ms = if val isa Function
            collect(methods(val))
        elseif val isa Type && val <: Function
            [mm.method for mm in Base._methods_by_ftype(Tuple{val, Vararg{Any}}, -1, Base.get_world_counter())]
        else
            Method[]
        end
        for m in ms
            m.module == GPRidge || continue
            m in seen_methods && continue
            push!(seen_methods, m)
            ci = _plain_lowered(Base.uncompressed_ast(m))
            handled = Set{Symbol}()
            for stmt in ci.code
                v = _handle_var(ci, stmt)
                v !== nothing && push!(handled, v)
            end
            isempty(handled) && continue
            for (sym, roots) in _foreign_preserves(ci)
                sym in non_handle_syms && continue
                rnames = _root_names(ci, roots)
                missing_h = setdiff(handled, rnames)
                if :atoms in handled
                    push!(atoms_syms, sym)
                end
                isempty(missing_h) || push!(gaps, (string(m.name), sym, missing_h))
            end
        end
    end
    @test isempty(gaps)
    expected_atoms_syms = Set((
        :gpr_atoms_n_moving,
        :gpr_atoms_n_pairtypes,
        :gpr_model_init,
        :gpr_neb_search_periodic,
        :gpr_dimer_search_report,
        :gpr_neb_search_gp,
        :gpr_neb_search_gp_potential,
        :gpr_neb_search_local_potential,
        :gpr_neb_search_periodic_potential,
        :gpr_ocineb_search,
        :gpr_minimize,
        :gpr_dimer_search,
        :gpr_dimer_search_potential,
    ))
    @test issubset(expected_atoms_syms, atoms_syms)

    # Dynamic check: triggering GC inside an oracle callback must not finalize
    # an Atoms handle while minimize is in flight.
    atoms_finalized = Ref(false)
    seen_finalized = Ref(false)
    function _make_tmp_atoms(flag::Ref{Bool})
        a = atoms_simple(2)
        finalizer(_ -> (flag[] = true), a)
        return a
    end
    lj_gc = function (x)
        GC.gc(true)
        atoms_finalized[] && (seen_finalized[] = true)
        pot = lennard_jones(x; n_atoms=2)
        return pot.energy, pot.gradient
    end
    minimize(lj_gc, [0.0, 0.0, 0.0, 1.2, 0.0, 0.0], _make_tmp_atoms(atoms_finalized);
             conv_tol=1e-2, max_iter=2, verbose=0)
    @test !seen_finalized[]
end

@testset "model" begin
    n_obs = 4
    n_coords = 6
    positions = zeros(n_obs, n_coords)
    energies = zeros(n_obs)
    gradients = zeros(n_obs, n_coords)
    for i in 1:n_obs
        x = zeros(n_coords)
        x[4] = 1 + 0.15 * (i - 1)
        x[5] = 0.05 * (i - 1)
        pot = lennard_jones(x; n_atoms=2)
        positions[i, :] = x
        energies[i] = pot.energy
        gradients[i, :] = pot.gradient
    end
    atoms = atoms_simple(2)
    model = model_create(GPR_MODEL_GP)
    model_init(model, atoms; max_iter=200, report_level=0)
    model_train(model, positions, energies, gradients)
    @test model_n_observations(model) == n_obs
    @test length(model_lengthscales(model)) > 0
    @test isfinite(model_magn_sigma2(model))
    pred = model_predict(model, positions[1, :])
    @test abs(pred.energy - energies[1]) < 1e-2
    @test length(pred.gradient) == n_coords
    variance = model_predict_variance(model, positions[1, :])
    @test variance.variance >= 0
    @test length(variance.gradient) == n_coords
end

@testset "use_hssvd_backend reaches the C API as a gpr_hssvd_backend_t" begin
    n_obs = 5
    positions = zeros(n_obs, 6)
    energies = zeros(n_obs)
    gradients = zeros(n_obs, 6)
    for i in 1:n_obs
        x = [0.0, 0.0, 0.0, 1.0 + 0.12 * (i - 1), 0.04 * (i - 1), 0.0]
        pot = lennard_jones(x; n_atoms=2)
        positions[i, :] = x
        energies[i] = pot.energy
        gradients[i, :] = pot.gradient
    end
    atoms = atoms_simple(2)
    model = model_create(GPR_MODEL_GP)
    model_init(model, atoms; max_iter=25, use_hssvd_backend=GPR_HSSVD_BACKEND_CHOLESKY)
    @test !model_hssvd_backend(model)
    model_train(model, positions, energies, gradients)
    @test !model_hssvd_backend(model)
    @test isfinite(model_predict(model, [0.0, 0.0, 0.0, 1.2, 0.02, 0.0]).energy)

    for invalid in (-1, 3, 7)
        err = try
            model_init(model, atoms; use_hssvd_backend=invalid)
            nothing
        catch caught
            caught
        end
        @test err isa GPRidgeError
        @test err.status_name == "GPR_ERR_INVALID_ARG"
        @test occursin("use_hssvd_backend", err.message)
        @test model_n_observations(model) == n_obs
        err = try
            model_set_hssvd_backend(model, invalid)
            nothing
        catch caught
            caught
        end
        @test err isa GPRidgeError
        @test err.status_name == "GPR_ERR_INVALID_ARG"
        @test !model_hssvd_backend(model)
    end
    @test_throws InexactError model_set_hssvd_backend(model, Int64(2)^40)
    @test !model_hssvd_backend(model)

    model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_HSSVD)
    @test model_hssvd_backend(model)
    model_set_hssvd_backend(model, 2)
    @test !model_hssvd_backend(model)
    model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_DEFAULT)
    @test GPR_HSSVD_BACKEND_DEFAULT == 0
    @test model_hssvd_backend(model)
    model_init(model, atoms; use_hssvd_backend=false)
    @test !model_hssvd_backend(model)
    model_init(model, atoms; use_hssvd_backend=GPR_HSSVD_BACKEND_DEFAULT)
    @test model_hssvd_backend(model)
end

@testset "Muller-Brown" begin
    oracle = function (x)
        pot = muller_brown(x)
        return pot.energy, pot.gradient
    end
    result = neb_search(
        oracle,
        [-0.558224, 1.441726],
        [0.623499, 0.028038];
        n_images=7,
        mode=NEB_STANDARD,
        max_outer_iter=400,
        conv_tol=0.5,
        verbose=0,
    )
    @test result.converged
    @test result.n_images == 9
    @test length(result.energies) == 9
    @test abs(result.barrier - 106) < 12
    @test result.oracle_calls > 0
end

@testset "local band" begin
    oracle = x -> (0.5 * sum(abs2, x), x)
    result = neb_search_local(
        oracle, [0.4, 0.0, 0.0], [-0.2, 0.0, 0.0];
        n_images=1,
        max_outer_iter=2,
        conv_tol=1.0,
        verbose=0,
        initial_sweep=0,
        inner_max=1,
        refit_iters=0,
    )
    @test result.oracle_calls >=
          result.oracle_calls_to_convergence + result.n_certificate_calls
end

@testset "periodic band" begin
    reactant = [0.4, 0.0, 0.0, 0.2, 0.0, 0.0]
    product = [-0.3, 0.0, 0.0, 0.2, 0.0, 0.0]
    atoms = atoms_create(; n_atoms=2, frozen=[0, 1], atomic_numbers=[1, 1])
    oracle = x -> (0.5 * sum(abs2, x), x)
    result = neb_search_periodic(
        oracle, atoms, [8.0, 0, 0, 0, 8, 0, 0, 0, 8], reactant, product;
        n_images=3, fmax=0.05, steps=40, verbose=0, convergence_norm=NORM_L2,
    )
    @test result.n_certificate_calls == 0
    @test !result.certified
    @test length(result.positions) == result.n_images
    for image in result.positions
        @test image[4:6] == product[4:6]
    end
end

@testset "dimer" begin
    force = function (positions, atomic_numbers)
        dx = positions[4] - positions[1]
        dy = positions[5] - positions[2]
        dz = positions[6] - positions[3]
        r = sqrt(dx * dx + dy * dy + dz * dz)
        d = r - 3
        energy = 0.25 * d^4 - 0.5 * d^2
        dE = d^3 - d
        scale = -dE / r
        forces = zeros(length(positions))
        forces[1] = -scale * dx
        forces[2] = -scale * dy
        forces[3] = -scale * dz
        forces[4] = scale * dx
        forces[5] = scale * dy
        forces[6] = scale * dz
        return energy, forces
    end
    result = dimer_search(
        force, atoms_simple(2), [0.0, 0, 0, 0, 0, 3.3],
        [0.0, 0, -sqrt(0.5), 0, 0, sqrt(0.5)];
        force_tol=1e-3, report_level=0,
    )
    dx = result.positions[4] - result.positions[1]
    dy = result.positions[5] - result.positions[2]
    dz = result.positions[6] - result.positions[3]
    @test result.converged
    @test result.stop_name == "force_converged"
    @test abs(sqrt(dx * dx + dy * dy + dz * dz) - 3) < 0.02
    @test result.curvature < 0
    @test abs(result.energy + result.energy_zero_level) < 1e-4
    @test result.n_force_calls > 0
end

@testset "layout" begin
    GPRidge.check_layout()
    @test !isempty(version())
end

@testset "C API parity (ABI 1.13 to 1.20): HVP, support, RFF, uncertainty, certificate, minimize" begin
    maj, min = abi_version()
    @test maj == GPR_C_ABI_MAJOR
    @test min >= GPR_C_ABI_MINOR
    @test omp_max_threads() >= 1
    @test GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP == 12

    n_obs = 5
    n_coords = 6
    positions = zeros(n_obs, n_coords)
    energies = zeros(n_obs)
    gradients = zeros(n_obs, n_coords)
    for i in 1:n_obs
        x = zeros(n_coords)
        x[4] = 1.0 + 0.12 * (i - 1)
        x[5] = 0.04 * (i - 1)
        pot = lennard_jones(x; n_atoms=2)
        positions[i, :] = x
        energies[i] = pot.energy
        gradients[i, :] = pot.gradient
    end

    atoms = atoms_simple(2)
    model = model_create(GPR_MODEL_GP)
    model_init(model, atoms; max_iter=25, report_level=0)

    q0 = [0.0, 0.0, 0.0, 1.2, 0.02, 0.0]
    @test !model_prediction_supported(model, q0)

    set_linalg_threads(1)
    train_phase_reset()
    model_train(model, positions, energies, gradients)
    set_linalg_threads(2)
    # MAP pin for stop reason "library": 18.
    pins = fit_pins(model_fit_stop_reason(model))
    @test model_fit_iterations(model) == pins.map
    @test !isempty(model_fit_stop_reason(model))
    leaves = train_phase_read_leaves()
    @test leaves.condition_s >= 0.0

    @test model_prediction_supported(model, q0)
    @test !model_prediction_supported(model, [0.0, 0.0, 0.0, 20.0, 0.0, 0.0])

    H = model_predict_hessian(model, q0)
    v = [0.1, -0.2, 0.3, 0.7, -0.4, 0.2]
    hv = model_predict_hessian_action(model, q0, v)
    @test isapprox(H * v, hv; atol=1e-8)

    pf = model_prediction_factors(model, q0)
    @test isfinite(pf.energy)
    @test !isempty(pf.kstar)
    @test length(pf.kstar) == length(pf.weights)

    iv = model_predict_energy_variance_interval(model, reshape(q0, 1, :))
    @test length(iv.lower) == 1
    @test iv.lower[1] <= iv.upper[1]
    noise = model_noise_floor_report(model)
    @test noise.sigma2_floored >= noise.sigma2_requested
    @test noise.sigma2_interval >= noise.sigma2_floored

    model_set_rff_features(model, 0, 0.0)
    sel = model_rff_selection(model)
    @test sel.automatic == 0

    model_set_sigma2(model, 1e-4)
    @test isapprox(model_sigma2(model), 1e-4; atol=1e-12)
    @test model_jitter(model) > 0.0
    @test model_hssvd_backend(model)
    model_set_hssvd_backend(model, false)
    @test !model_hssvd_backend(model)
    model_set_hssvd_backend(model, true)
    @test length(model_alpha(model, n_obs * (1 + n_coords))) == n_obs * (1 + n_coords)

    @test !model_rigid_null_deflation(model)
    if backend_name() in ("scalapack", "slate")
        @test_throws GPRidgeError model_set_rigid_null_deflation(model, true)
        @test !model_rigid_null_deflation(model)
    else
        model_set_rigid_null_deflation(model, true)
        @test model_rigid_null_deflation(model)
    end
    model_set_rigid_null_deflation(model, false)
    @test !model_rigid_null_deflation(model)

    @test model_fit_rows(model) == 5
    model_set_fit_rows(model, 0)
    @test_throws GPRidgeError model_set_fit_rows(model, -1)
    @test model_fit_rows(model) == 0
    model_set_fit_rows(model, 5)
    @test model_fit_rows(model) == 5

    ml = model_train_marginal_likelihood(model, positions, energies, gradients)
    @test ml.n_lengthscales > 0
    # Marginal-likelihood pin for stop reason "library": 28 (+/- 3 across BLAS).
    @test abs(ml.optimizer_iterations - pins.marginal_likelihood) <= 3
    @test model_fit_iterations(model) == ml.optimizer_iterations
    @test model_fit_restarts(model) == 0
    # Fifteen iterations stop the first start short of convergence.
    restart_model = model_create(GPR_MODEL_GP)
    model_init(restart_model, atoms; max_iter=15, report_level=0)
    ml_restart = model_train_marginal_likelihood(restart_model, positions, energies, gradients)
    @test model_fit_restarts(restart_model) == 1
    @test ml_restart.optimizer_iterations == model_fit_iterations(restart_model)
    held_out = model_calibrate_forces(
        model, positions[1:1, :], gradients[1:1, :], 0.8
    )
    @test held_out.components > 0
    loo = model_calibrate_loo(model, 0.8)
    @test loo.components > 0
    model_append_fixed(
        model, positions[1:1, :], energies[1:1], gradients[1:1, :]
    )
    @test model_n_observations(model) == n_obs + 1

    # Morse potential with uncertainty channels (rgpot surface contract)
    morse_u = function (pos, _z)
        d = pos[4:6] .- pos[1:3]
        r = sqrt(sum(abs2, d))
        ex = exp(-1.5 * (r - 2.5))
        one_minus = 1.0 - ex
        energy = 0.5 * one_minus^2 - 0.5
        de_dr = 2.0 * 0.5 * 1.5 * one_minus * ex
        inv_r = r > 0 ? 1.0 / r : 0.0
        f1 = (de_dr * inv_r) .* d
        return energy, vcat(f1, -f1), 1e-4, 2e-4
    end
    pot = potential_from_force_with_uncertainty(morse_u)
    res_u = potential_force_with_uncertainty(pot, [0.0, 0, 0, 2.7, 0, 0], [29, 29])
    @test isapprox(res_u.energy_noise_rms, 1e-4; atol=1e-12)
    @test isapprox(res_u.force_noise_rms, 2e-4; atol=1e-12)

    # Uncertified force stop on flat plateau
    plateau = dimer_search(
        (pos, _z) -> (0.0, zeros(length(pos))),
        atoms,
        [0.0, 0, 0, 2.7, 0, 0],
        [0.0, 0, 0, 1.0, 0, 0];
        force_tol=0.1,
        report_level=0,
    )
    @test !plateau.converged
    @test plateau.stop == GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP
    @test plateau.stop_name == "uncertified_force_stop"
    @test !plateau.certified
    @test plateau.n_certificate_calls > 0

    # Minimize on LJ
    min_res = minimize(
        x -> oracle_lj(x; n_atoms=2),
        [0.0, 0.0, 0.0, 1.35, 0.0, 0.0],
        atoms;
        conv_tol=1e-2,
        max_oracle_calls=25,
        verbose=0,
    )
    @test 0 < min_res.oracle_calls <= 25
    @test isfinite(min_res.e_final)
end

@testset "named potentials, prior means and build settings" begin
    @test occursin(string(version()), build_report())
    threads = tile_threads()
    set_tile_threads(1)
    @test tile_threads() == 1
    set_tile_threads(threads)
    @test tile_threads() == threads

    neb_request_rgmin_method("lbfgs")
    @test_throws GPRidgeError neb_request_rgmin_method("newton")
    @test_throws GPRidgeError neb_request_restart(joinpath(mktempdir(), "missing.npz"))
    neb_request_restart("")

    z = [1, 1]
    box = vec([20.0 0 0; 0 20 0; 0 0 20])
    x0 = [0.0, 0.0, 0.0, 1.2, 0.0, 0.0]
    lj = potential_from_name("lj")
    weak = potential_from_name("morse", "De=1 a=1.5 re=1.0 cutoff=8")
    strong = potential_from_name("morse", "De=2 a=1.5 re=1.0 cutoff=8")
    @test potential_force(lj, x0, z, box).energy < 0
    @test potential_force(weak, x0, z, box).energy != potential_force(strong, x0, z, box).energy
    @test_throws GPRidgeError potential_from_name("not-a-potential")

    config = GPRidge.with(minimize_config_defaults(); verbose=Cint(0))
    relaxed, energy, gradient, converged, calls =
        minimize_potential(lj, z, box, x0, atoms_simple(2), config)
    @test converged
    @test calls > 0
    @test energy <= potential_force(lj, x0, z, box).energy
    @test length(relaxed) == length(gradient) == 6

    @test set_prior_mean_potential("lj") === nothing
    @test set_prior_mean_potential("") === nothing

    model = model_create()
    model_init(model, atoms_simple(2); report_level=0)
    @test model_set_prior_mean_potential(model, "lj") === model
    @test_throws GPRidgeError model_set_prior_mean_potential(model, "lj:u0=bad")
    bonds = [1.1, 1.3, 1.5]
    positions = zeros(3, 6)
    positions[:, 4] = bonds
    forces = [potential_force(weak, positions[i, :], z) for i in 1:3]
    model_train(model, positions, [f.energy for f in forces],
                -permutedims(reduce(hcat, [f.forces for f in forces])))
    kept = model_fit_kept(model)
    @test kept[1] isa Bool
    @test !isempty(kept[2])
    @test kept[3] isa Float64
    @test kept[4] == model_lengthscales(model)
end

@testset "minimize max_inner_steps request is spent only by its own call" begin
    atoms = atoms_simple(2)
    x0 = [0.0, 0.0, 0.0, 1.4, 0.0, 0.0]
    lj(x) = oracle_lj(x; n_atoms=2)
    # One outer cycle. With a single inner step the surrogate reaches neither
    # the trust boundary nor its own minimum, so only the initial design is
    # measured; the default cap reaches one of them and measures once more.
    capped = minimize(lj, x0, atoms; conv_tol=1e-3, max_iter=1, verbose=0,
                      max_inner_steps=1)
    default = minimize(lj, x0, atoms; conv_tol=1e-3, max_iter=1, verbose=0)
    @test capped.oracle_calls < default.oracle_calls

    # A call that fails before reaching the library must not leave its request
    # pending for the next search on this thread.
    dead = atoms_simple(2)
    GPRidge.destroy!(dead)
    @test_throws ErrorException minimize(lj, x0, dead; max_inner_steps=1)
    after_failure = minimize(lj, x0, atoms; conv_tol=1e-3, max_iter=1, verbose=0)
    @test after_failure.oracle_calls == default.oracle_calls

    @test_throws GPRidgeError minimize(lj, x0, atoms; max_inner_steps=0)
end

@testset "oracle callback errors" begin
    atoms = atoms_simple(2)

    err_neb = try
        neb_search(x -> error("boom in neb"), [0.0, 0.0], [1.0, 0.0]; n_images=1, mode=NEB_STANDARD)
        nothing
    catch e
        e
    end
    @test err_neb isa GPRidgeError
    @test err_neb.status == GPR_ERR_ORACLE
    @test err_neb.status_name == "GPR_ERR_ORACLE"
    @test occursin("boom in neb", err_neb.message)

    err_dimer = try
        dimer_search((pos, _z) -> error("boom in dimer"), atoms, [0.0, 0.0, 0.0, 2.7, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        nothing
    catch e
        e
    end
    @test err_dimer isa GPRidgeError
    @test err_dimer.status == GPR_ERR_ORACLE
    @test err_dimer.status_name == "GPR_ERR_ORACLE"
    @test occursin("boom in dimer", err_dimer.message)

    err_min = try
        minimize(x -> error("boom in minimize"), [0.0, 0.0, 0.0, 1.35, 0.0, 0.0], atoms)
        nothing
    catch e
        e
    end
    @test err_min isa GPRidgeError
    @test err_min.status == GPR_ERR_ORACLE
    @test err_min.status_name == "GPR_ERR_ORACLE"
    @test occursin("boom in minimize", err_min.message)

    pot = potential_from_force((pos, _z) -> error("boom in pot"))
    err_pot = try
        potential_force(pot, [0.0, 0.0, 0.0, 2.7, 0.0, 0.0], [29, 29])
        nothing
    catch e
        e
    end
    @test err_pot isa GPRidgeError
    @test err_pot.status == GPR_ERR_ORACLE
    @test err_pot.status_name == "GPR_ERR_ORACLE"
    @test occursin("boom in pot", err_pot.message)
end

fes_well(s) = (s[:, 1] .^ 2 .- 1) .^ 2 .+ s[:, 2] .^ 2
fes_well_gradient(s) = hcat(4 .* s[:, 1] .* (s[:, 1] .^ 2 .- 1), 2 .* s[:, 2])

@testset "free-energy surrogate on the double well" begin
    config = fes_config_defaults()
    @test config.struct_size == sizeof(FESConfig)
    @test config.ard == 0
    s = hcat(vec([x for x in -1.5:0.5:1.5, y in -1.0:0.5:1.0]),
             vec([y for x in -1.5:0.5:1.5, y in -1.0:0.5:1.0]))
    fes = FreeEnergySurrogate(2)
    @test fes_dimension(fes) == 2
    @test fes_n_observations(fes) == 0
    @test bq_status(() -> fes_predict(fes, s)) == Int(GPR_ERR_NOT_TRAINED)
    fes_train!(fes, s, fes_well(s); F_noise_var=fill(1e-6, size(s, 1)),
               grad_F=fes_well_gradient(s), grad_noise_var=fill(1e-6, size(s)),
               grad_present=trues(size(s, 1)))
    @test fes_n_observations(fes) == 35
    @test bq_status(() -> fes_train!(fes, s, fes_well(s);
                                     grad_F=fes_well_gradient(s))) ==
          Int(GPR_ERR_INVALID_ARG)
    @test fes_n_observations(fes) == 35
    # A transposed gradient holds as many entries as the right one.
    @test_throws ArgumentError fes_train!(fes, s, fes_well(s);
        grad_F=permutedims(fes_well_gradient(s)), grad_noise_var=fill(1e-6, size(s)),
        grad_present=trues(size(s, 1)))
    @test_throws ArgumentError fes_train!(fes, s, fes_well(s);
        grad_F=fes_well_gradient(s), grad_noise_var=fill(1e-6, (size(s, 2), size(s, 1))),
        grad_present=trues(size(s, 1)))
    @test_throws ArgumentError fes_train!(fes, s, fes_well(s);
        grad_F=fes_well_gradient(s), grad_noise_var=fill(1e-6, size(s)),
        grad_present=trues(size(s, 1) + 1))
    @test fes_n_observations(fes) == 35

    query = [-0.7 0.2; 0.3 -0.4]
    prediction = fes_predict(fes, query; gradient=true, variance=true)
    @test maximum(abs.(prediction.mean .- fes_well(query))) < 2e-2
    @test size(prediction.gradient) == (2, 2)
    @test maximum(abs.(prediction.gradient .- fes_well_gradient(query))) < 5e-2
    @test all(0 .<= prediction.variance .< 1e-3)
    @test fes_predict(fes, query).gradient === nothing

    defaults = fes_rate_config_defaults()
    @test defaults.posterior_samples == 2048
    @test defaults.saddle_tolerance == 1e-6
    rate = FESRateConfig(sizeof(FESRateConfig), 256, UInt64(17), 4.0,
                         defaults.credible_mass, defaults.saddle_tolerance)
    path = hcat(collect(range(-1.0, 1.0; length=9)), zeros(9))
    report = fes_rate_path(fes, path, 1, 9, [1.0, 1.0], rate)
    @test report.samples_requested == 256
    @test report.samples_accepted >= 231
    @test abs(report.barrier_mean - 1.0) < 0.05
    @test report.rate_lower <= report.rate_mean <= report.rate_upper
    @test report.saddle_gradient_norm <= rate.saddle_tolerance
    @test fes_rate_path(fes, path, 1, 9, [1.0, 1.0], rate) == report
    uphill = [-1.0 0.0; -1.0 0.4; -1.0 0.8]
    @test bq_status(() -> fes_rate_path(fes, uphill, 1, 3, [1.0, 1.0], rate)) ==
          Int(GPR_ERR_NOT_CONVERGED)
    @test bq_status(() -> fes_rate_path(fes, path, 0, 9, [1.0, 1.0], rate)) ==
          Int(GPR_ERR_INVALID_ARG)
    @test bq_status(() -> fes_rate_path(fes, path, 1, 9, [1.0], rate)) ==
          Int(GPR_ERR_INVALID_ARG)
    anisotropic = fes_rate_path(fes, path, 1, 9, [3.0, 0.25], rate)
    @test isapprox(anisotropic.rate_mean, 3 * report.rate_mean; rtol=1e-3)
    @test fes_noise_from_weights([4.0, 2.0, 1.0], 0.01, 0.1) ≈ [0.01, 0.02, 0.04]
    finalize(fes)
    @test_throws ErrorException fes_dimension(fes)
end

@testset "free-energy gradient noise per variable" begin
    @test bq_status(() -> FreeEnergySurrogate(2; grad_noise_var=[1e-4, 1e-4, 1e-4])) ==
          Int(GPR_ERR_INVALID_ARG)
    s = hcat(vec([x for x in -1.5:0.5:1.5, y in -1.0:0.5:1.0]),
             vec([y for x in -1.5:0.5:1.5, y in -1.0:0.5:1.0]))
    means = map(([1e-6, 1e2], nothing)) do noise
        fes = FreeEnergySurrogate(2; grad_noise_var=noise)
        fes_train!(fes, s, fes_well(s); F_noise_var=fill(1e-6, size(s, 1)),
                   grad_F=fes_well_gradient(s), grad_noise_var=fill(1e-6, size(s)),
                   grad_present=trues(size(s, 1)))
        fes_predict(fes, [0.3 0.55]).mean[1]
    end
    @test means[1] != means[2]
end

@testset "oracle callback errors outrank a later C status" begin
    atoms = atoms_simple(2)
    start = [0.0, 0.0, 0.0, 2.7, 0.0, 0.0]
    stop = [0.0, 0.0, 0.0, 3.2, 0.0, 0.0]
    box = [8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0]

    # The callback's own library call is refused, which leaves
    # GPR_ERR_INVALID_ARG as the thread's last status. The callback then fails
    # on its third call, after the search has taken its first steps.
    function leave_invalid_arg()
        refused = try
            neb_search(x -> (0.0, x), [0.0, 0.0], [1.0, 0.0]; n_images=0, mode=NEB_STANDARD)
            nothing
        catch caught
            caught
        end
        refused isa GPRidgeError && refused.status == GPR_ERR_INVALID_ARG ||
            error("the refused call did not leave GPR_ERR_INVALID_ARG")
    end
    function failing(result)
        calls = Ref(0)
        return (args...) -> begin
            calls[] += 1
            if calls[] >= 3
                leave_invalid_arg()
                error("boom after the first calls")
            end
            return result(args...)
        end
    end
    failing_oracle() = failing(x -> (0.5 * sum(abs2, x), x))
    failing_force() = failing((pos, _z) -> (0.5 * sum(abs2, pos), -pos))

    function oracle_error(call)
        return try
            call()
            nothing
        catch caught
            caught
        end
    end
    function check_oracle_error(err)
        @test err isa GPRidgeError
        @test err.status == GPR_ERR_ORACLE
        @test err.status_name == "GPR_ERR_ORACLE"
        @test occursin("boom after the first calls", err.message)
    end

    check_oracle_error(oracle_error(() -> neb_search(
        failing_oracle(), [0.0, 0.0, 0.0], [1.0, 0.0, 0.0];
        n_images=3, mode=NEB_GP_OIE, verbose=0)))
    check_oracle_error(oracle_error(() -> neb_search_gp(
        failing_oracle(), atoms, start, stop; n_images=3, verbose=0)))
    check_oracle_error(oracle_error(() -> ocineb_search(
        failing_oracle(), atoms, start, stop; n_images=3, verbose=0)))
    check_oracle_error(oracle_error(() -> neb_search_potential(
        potential_from_force(failing_force()), [29, 29], box, start, stop;
        n_images=3)))
    check_oracle_error(oracle_error(() -> neb_search_gp_potential(
        potential_from_force(failing_force()), atoms, start, stop;
        n_images=3, box=box)))
end

@testset "runtime library relocation" begin
    src_lib = GPRidge.library_path()
    src_dir = dirname(src_lib)
    lib_name = basename(src_lib)
    pkg_dir = dirname(dirname(pathof(GPRidge)))
    julia_exe = Base.julia_cmd()

    mktempdir() do tmp
        depot = joinpath(tmp, "depot")
        dir_a = joinpath(tmp, "loc_a")
        dir_b = joinpath(tmp, "loc_b")
        mkpath(depot)
        mkpath(dir_a)
        mkpath(dir_b)

        function stage_library(dest_dir)
            dest_lib = joinpath(dest_dir, lib_name)
            cp(src_lib, dest_lib)
            for entry in readdir(src_dir)
                entry == lib_name && continue
                src_entry = joinpath(src_dir, entry)
                if startswith(entry, "lib") || entry == "subprojects"
                    symlink(src_entry, joinpath(dest_dir, entry))
                end
            end
            return dest_lib
        end

        lib_a = stage_library(dir_a)
        lib_b = stage_library(dir_b)

        env_a = copy(ENV)
        env_a["JULIA_DEPOT_PATH"] = depot
        env_a["GPRIDGE_LIBRARY"] = lib_a
        out_a = readchomp(setenv(
            `$julia_exe --startup-file=no --project=$pkg_dir -e 'using GPRidge; println(GPRidge.version()); println(GPRidge.bq_config_defaults().dimension)'`,
            env_a,
        ))
        @test occursin(version(), out_a)

        rm(dir_a; recursive=true)
        @test !ispath(lib_a)

        env_b = copy(ENV)
        env_b["JULIA_DEPOT_PATH"] = depot
        env_b["GPRIDGE_LIBRARY"] = lib_b
        reuse = compiled_modules_reuse_flag()
        out_b = readchomp(setenv(
            `$julia_exe --startup-file=no $reuse --project=$pkg_dir -e 'using GPRidge; println(GPRidge.version()); println(GPRidge.bq_config_defaults().dimension); GPRidge.neb_request_sidpp(false)'`,
            env_b,
        ))
        @test occursin(version(), out_b)
        @test endswith(out_b, "\n1")
    end
end

function lj_dimer_model()
    r_min = 2.0^(1 / 6)
    positions = zeros(7, 6)
    energies = zeros(7)
    gradients = zeros(7, 6)
    for i in 1:7
        x = [0.0, 0.0, 0.0, r_min + 0.03 * (i - 4), 0.01 * (i - 1), 0.0]
        pot = lennard_jones(x; n_atoms=2)
        positions[i, :] = x
        energies[i] = pot.energy
        gradients[i, :] = pot.gradient
    end
    model = model_create(GPR_MODEL_GP)
    model_init(model, atoms_simple(2); max_iter=25, report_level=0)
    model_train(model, positions, energies, gradients)
    return model, r_min
end

@testset "posterior-mean derivatives" begin
    model, r_min = lj_dimer_model()
    x0 = [0.0, 0.0, 0.0, r_min, 0.0, 0.0]
    out = model_mean_hessian_batch(model, x0; residuals=true)
    h = out.hessians[1]
    @test size(h) == (6, 6)
    @test maximum(abs.(h - h')) <= 1e-12 * maximum(abs.(h))
    @test size(out.residuals) == (1, 6)
    @test maximum(out.residuals[1, 1:3]) < 1e-9 * maximum(abs.(h))
    @test out.report.energy_unit == GPR_ENERGY_UNIT_NATIVE
    @test out.report.projected == 0

    v = [0.1, -0.2, 0.3, 0.7, -0.4, 0.2]
    for checked in (true, false)
        hv = vec(model_mean_hessian_action_batch(model, x0, v; checked))
        @test maximum(abs.(hv - h * v)) <= 1e-12 * maximum(abs.(h * v)) + 1e-12
    end

    e3 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    cov = model_hessian_bilinear_covariance(model, x0, e3, e3)
    a = zeros(6, 6)
    a[4, 4] = 1.0
    trace = model_hessian_trace_variance(model, x0, a)
    @test isapprox(cov[1][1, 1], trace[1]; rtol=1e-10)

    var = model_posterior_variance_batch(model, x0)
    @test length(var.energy_variance) == 1
    @test all(var.gradient_variance .>= 0)

    joint = model_posterior_covariance_batch(model, x0)
    @test size(joint) == (7, 7)
    @test all(isfinite, joint)
    @test joint == permutedims(joint)

    strict = GPRidge.with(derivative_options_defaults(); max_energy_std=1e-12)
    err = try
        model_mean_hessian_batch(model, [0.0, 0.0, 0.0, 3.0, 0.0, 0.0]; options=strict)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError
    @test err.status == GPR_ERR_OUT_OF_SUPPORT
    @test err.status_name == "GPR_ERR_OUT_OF_SUPPORT"

    x1 = [0.0, 0.0, 0.0, r_min + 0.12, 0.0, 0.0]
    p1 = lennard_jones(x1; n_atoms=2)
    cond = model_condition_fixed(model, x1, [p1.energy], p1.gradient, x0)
    @test model_n_observations(model) == 8
    @test cond.report.factor_appended in (0, 1)
end

@testset "ln prefactor refuses halves of different omega_scale" begin
    native = GPRidge.with(htst_options_defaults(); project_translation=Cint(0),
                          project_rotation=Cint(0))
    scaled = GPRidge.with(native; omega_scale=9.82269385e13)
    x = [0.2, -0.1, 0.4]
    h_min = [1.0 0.0 0.0; 0.0 3.0 0.0; 0.0 0.0 5.0]
    h_sad = [-2.0 0.0 0.0; 0.0 3.0 0.0; 0.0 0.0 5.0]
    minimum = htst_half_from_hessian(h_min, x, GPR_HTST_MINIMUM; options=scaled).half
    saddle = htst_half_from_hessian(h_sad, x, GPR_HTST_SADDLE; options=native).half
    @test minimum.omega_scale == 9.82269385e13
    @test saddle.omega_scale == 1.0
    err = try
        htst_ln_prefactor(minimum, saddle)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError && err.status == GPR_ERR_UNIT_MISMATCH
    scaled_saddle = htst_half_from_hessian(h_sad, x, GPR_HTST_SADDLE; options=scaled).half
    @test isapprox(htst_ln_prefactor(minimum, scaled_saddle).ln_nu,
                   log(9.82269385e13 / (2pi)); atol=1e-12)
end

@testset "harmonic prefactor halves" begin
    model, r_min = lj_dimer_model()
    x0 = [0.0, 0.0, 0.0, r_min, 0.0, 0.0]
    calls = Ref(0)
    oracle = x -> begin
        calls[] += 1
        pot = lennard_jones(x; n_atoms=2)
        (pot.energy, pot.gradient)
    end
    k = 72 / r_min^2
    analytic = log(sqrt(2k) / (2pi))

    h = model_mean_hessian_batch(model, x0).hessians[1]
    from_h = htst_half_from_hessian(h, x0, GPR_HTST_MINIMUM)
    @test from_h.half.n_modes == 1
    @test from_h.half.n_projected == 5

    opts = GPRidge.with(htst_options_defaults(); mode=GPR_HTST_MEASURED)
    measured = htst_half(x0, GPR_HTST_MINIMUM; oracle, options=opts)
    @test measured.half.oracle_calls == 12
    @test calls[] == 12
    # Central differences with h = 1e-3 on the LJ well: O(h^2) truncation.
    @test abs(measured.half.ln_sum - analytic) < 1e-4
    @test measured.measured[1]

    refined = htst_half(x0, GPR_HTST_MINIMUM; model, oracle, checked=false)
    @test refined.half.source == GPR_HTST_SOURCE_REFINED
    @test abs(refined.half.ln_sum - analytic) < 1e-3

    err = try
        htst_ln_prefactor(measured.half, refined.half)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError && err.status == GPR_ERR_INVALID_ARG

    err = try
        htst_half(x0, GPR_HTST_MINIMUM; oracle=x -> error("boom"), options=opts)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError && err.status == GPR_ERR_ORACLE

    # Condition with exact Hessian or HVP callback (and fail-before on asymmetry).
    p0 = lennard_jones(x0; n_atoms=2)
    h_exact = zeros(6, 6)
    h_exact[1, 1] = k
    h_exact[1, 4] = -k
    h_exact[4, 1] = -k
    h_exact[4, 4] = k
    h_asym = copy(h_exact)
    h_asym[1, 2] = 1.0
    n_before = model_n_observations(model)
    err = try
        model_condition_fixed(model, x0, [p0.energy], p0.gradient, x0; hessian=h_asym)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError && err.status == GPR_ERR_INVALID_ARG
    @test model_n_observations(model) == n_before

    model_condition_fixed_hessian(model, x0, [p0.energy], p0.gradient, x0; hessian=h_exact)
    @test model_n_observations(model) == n_before + 1
    cond_half = htst_half(x0, GPR_HTST_MINIMUM; model)
    @test cond_half.half.source == GPR_HTST_SOURCE_CONDITIONED
    @test cond_half.half.oracle_calls == 0
    @test isapprox(cond_half.half.ln_sum, analytic; atol=1e-12)

    hvp_err = try
        model_condition_fixed_hessian(
            model, x0, [p0.energy], p0.gradient, x0;
            hvp=v -> error("boom in hvp"),
        )
        nothing
    catch e
        e
    end
    @test hvp_err isa GPRidgeError && hvp_err.status == GPR_ERR_ORACLE
    @test occursin("boom in hvp", hvp_err.message)
end

@testset "search prefactors" begin
    request_prefactor()
    out = neb_search(
        x -> (sum(x .* x) / 2, x),
        [0.0, 0.0, 0.0, 0.4, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.6, 0.0, 0.0];
        n_images=2, max_outer_iter=3, conv_tol=1.0,
    )
    for point in (:reactant, :transition, :product)
        half = getfield(out.prefactor, point)
        @test half !== nothing
        @test half.half.source == GPR_HTST_SOURCE_SURROGATE
        @test half.half.oracle_calls == 0
        @test length(half.frequencies) == 6
    end
    @test out.prefactor.transition.half.kind == GPR_HTST_SADDLE
    again = search_prefactor(GPR_HTST_TRANSITION; n_coords=6)
    @test again.half.ln_sum == out.prefactor.transition.half.ln_sum

    lj = x -> begin
        pot = lennard_jones(x; n_atoms=2)
        (pot.energy, pot.gradient)
    end
    minimize(lj, [0.0, 0.0, 0.0, 1.2, 0.0, 0.0], atoms_simple(2); conv_tol=1e-3, verbose=0)
    half = search_prefactor(GPR_HTST_REACTANT; checked=false)
    @test half.half.kind == GPR_HTST_MINIMUM
    @test half.half.oracle_calls == 0
    @test half.frequencies === nothing
    err = try
        search_prefactor(GPR_HTST_TRANSITION)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError && err.status == GPR_ERR_UNSUPPORTED

    request_prefactor(GPRidge.with(htst_options_defaults(); enabled=0))
    minimize(lj, [0.0, 0.0, 0.0, 1.2, 0.0, 0.0], atoms_simple(2); conv_tol=1e-3, verbose=0)
    err = try
        search_prefactor(GPR_HTST_REACTANT)
        nothing
    catch e
        e
    end
    @test err isa GPRidgeError && err.status == GPR_ERR_UNSUPPORTED
    request_prefactor()
end

@testset "scalar surrogate and parameter search" begin
    x = reshape(collect(range(0.0, 1.0; length=12)), 12, 1)
    y = sin.(6.0 .* x[:, 1])
    sgp = ScalarSurrogate(1; kernel=GPR_BQ_KERNEL_MATERN52_ISOTROPIC)
    @test sgp_n_observations(sgp) == 0
    sgp_set_hyperparameters!(sgp, 0.3, 1.0, 0.5)
    sgp_observe!(sgp, x, y; noise_var=fill(1e-6, 12))
    @test sgp_n_observations(sgp) == 12
    @test isfinite(sgp_fit!(sgp))
    latent = sgp_predict(sgp, x[3:3, :])
    @test abs(latent.mean[1] - y[3]) < 1e-3
    noisy = sgp_predict(sgp, x[3:3, :]; query_noise_var=0.04)
    @test isapprox(noisy.std[1]^2, latent.std[1]^2 + 0.04; atol=1e-10)
    sgp_set_kernel!(sgp, GPR_BQ_KERNEL_SE)
    sgp_set_mean_basis!(sgp, GPR_BQ_BASIS_CONSTANT)
    @test isfinite(sgp_fit!(sgp; optimize=true, n_starts=2))
    @test length(sgp_hyperparameters(sgp).length_scales) == 1

    search = ParameterSearch([0.0, 1.0], [1.0, 9.0];
                             axis_kind=[GPR_PSEARCH_AXIS_LINEAR, GPR_PSEARCH_AXIS_INTEGER])
    psearch_set_allowed_values!(search, 2, [1.0, 3.0, 9.0])
    batch = psearch_propose(search, 3)
    @test size(batch) == (3, 2)
    @test all(in([1.0, 3.0, 9.0]), batch[:, 2])
    losses = batch[:, 1] .+ batch[:, 2]
    psearch_observe!(search, batch, losses)
    @test psearch_best(search).loss == minimum(losses)
    @test size(psearch_propose(search, 2)) == (2, 2)
end

@testset "Hessian surrogate" begin
    # A Morse diatomic along z.
    function bond(r)
        u = exp(-(r - 1.4))
        slope, curvature = 0.34 * (u - u^2), 0.34 * (2u^2 - u)
        block = [slope/r 0 0; 0 slope/r 0; 0 0 curvature]
        return ([0.0 0 0 0 0 r], 0.17 * (u^2 - 2u), [0.0 0 -slope 0 0 slope],
                [block -block; -block block])
    end
    hgp = HessianSurrogate([1, 1])
    @test hgp_n_observations(hgp) == 0
    for r in (1.2, 1.7)
        x, e, g, h = bond(r)
        hgp_observe!(hgp, x, [e], g; hessians=h)
    end
    x, e, g, _ = bond(1.45)
    hgp_observe!(hgp, x, [e], g)
    @test hgp_n_observations(hgp) == 3
    @test isfinite(hgp_fit!(hgp))
    @test length(hgp_hyperparameters(hgp).length_scales) == 1
    x, e, g, h = bond(1.2)
    found = hgp_predict(hgp, x)
    @test isapprox(found.energy[1], e; atol=1e-6)
    @test isapprox(found.gradient, g; atol=1e-7)
    @test isapprox(found.hessian[:, :, 1], h; atol=1e-5)
    x, e, _, h = bond(1.55)
    found = hgp_predict(hgp, x)
    @test isapprox(found.energy[1], e; atol=1e-4)
    @test isapprox(found.hessian[6, 6, 1], h[6, 6]; atol=1e-2)
    @test_throws Exception HessianSurrogate([1])
end
