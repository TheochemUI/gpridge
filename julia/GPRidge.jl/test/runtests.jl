using Test
using GPRidge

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

@testset "ABI 1.13 parity: HVP, support, RFF, uncertainty, certificate, minimize" begin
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

    set_library_serial(true)
    train_phase_reset()
    model_train(model, positions, energies, gradients)
    set_library_serial(false)
    map_iters = model_fit_iterations(model)
    @test map_iters in (18, 14)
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
    @test length(model_alpha(model, n_obs * (1 + n_coords))) == n_obs * (1 + n_coords)

    ml = model_train_marginal_likelihood(model, positions, energies, gradients)
    @test ml.n_lengthscales > 0
    # Rgmin counts SCG steps plus the L-BFGS fallback (MAP 18 -> 28).
    # Builtin SCG reports its own steps (MAP 14 -> 18).
    expected_ml_iters = map_iters == 18 ? 28 : 18
    @test ml.optimizer_iterations == expected_ml_iters
    @test model_fit_iterations(model) == expected_ml_iters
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

function dimer_row(distance)
    x = [0.0, 0.0, 0.0, distance, 0.0, 0.0]
    pot = lennard_jones(x; n_atoms=2)
    return (position=x, energy=pot.energy, gradient=pot.gradient)
end

function fitted_dimer_model()
    rows = [dimer_row(d) for d in (0.95, 1.05, 1.2, 1.4, 1.7)]
    model = model_create(GPR_MODEL_GP)
    model_init(model, atoms_simple(2); max_iter=100, report_level=0)
    model_train_marginal_likelihood(
        model,
        permutedims(hcat((r.position for r in rows)...)),
        [r.energy for r in rows],
        permutedims(hcat((r.gradient for r in rows)...)),
    )
    return model, rows
end

# The gate calls of a model driven through the C API by ccall, without the
# package's wrappers.
raw_lib() = GPRidge.lib[]

function raw_rows_agree(model, row)
    verdict = Ref{Cint}(-7)
    evidence = Ref{Cdouble}(-7.0)
    energy = [row.energy]
    status = GC.@preserve model ccall(
        (:gpr_model_rows_agree_checked, raw_lib()), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble},
         Csize_t, Cint, Cint, Cint, Ptr{Cint}, Ptr{Cdouble}),
        GPRidge.handle(model), row.position, Csize_t(6), energy, Csize_t(1),
        row.gradient, Csize_t(6), Cint(1), Cint(6), Cint(GPR_NORM_L2), verdict,
        evidence)
    @test status == GPR_SUCCESS
    return verdict[], evidence[]
end

function raw_append_fixed(model, row)
    energy = [row.energy]
    status = GC.@preserve model ccall(
        (:gpr_model_append_fixed_checked, raw_lib()), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble},
         Csize_t, Cint, Cint),
        GPRidge.handle(model), row.position, Csize_t(6), energy, Csize_t(1),
        row.gradient, Csize_t(6), Cint(1), Cint(6))
    @test status == GPR_SUCCESS
end

function raw_train_warm(model, rows)
    positions = reduce(vcat, (r.position for r in rows))
    energies = [r.energy for r in rows]
    gradients = reduce(vcat, (r.gradient for r in rows))
    status = GC.@preserve model ccall(
        (:gpr_model_train_warm_checked, raw_lib()), Cint,
        (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Cdouble}, Csize_t, Ptr{Cdouble},
         Csize_t, Cint, Cint),
        GPRidge.handle(model), positions, Csize_t(length(positions)), energies,
        Csize_t(length(energies)), gradients, Csize_t(length(gradients)),
        Cint(length(rows)), Cint(6))
    @test status == GPR_SUCCESS
end

function raw_hyperparameters(model)
    lengthscale = Ref{Cdouble}(0.0)
    magn_sigma2 = Ref{Cdouble}(0.0)
    sigma2 = Ref{Cdouble}(0.0)
    GC.@preserve model begin
        @test ccall((:gpr_model_n_lengthscales, raw_lib()), Cint, (Ptr{Cvoid},),
                    GPRidge.handle(model)) == 1
        @test ccall((:gpr_model_get_lengthscales, raw_lib()), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}), GPRidge.handle(model),
                    lengthscale) == GPR_SUCCESS
        @test ccall((:gpr_model_get_magn_sigma2, raw_lib()), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}), GPRidge.handle(model),
                    magn_sigma2) == GPR_SUCCESS
        @test ccall((:gpr_model_get_sigma2, raw_lib()), Cint,
                    (Ptr{Cvoid}, Ptr{Cdouble}), GPRidge.handle(model),
                    sigma2) == GPR_SUCCESS
    end
    return lengthscale[], magn_sigma2[], sigma2[]
end

# The fitted hyperparameters, and so the evidence totals, depend on the
# optimizer and the BLAS of the build, so the package is compared with a model
# whose gate calls go through the C API by ccall in the same process: the same
# calls on the same rows return the same bits. The verdicts, the laws of the
# one-nat budget and the call counts hold for every build.
@testset "evidence gate: verdicts, budget laws and call counts" begin
    model, rows = fitted_dimer_model()
    reference, _ = fitted_dimer_model()
    oracle_calls = length(rows)
    fitted_lengthscale = model_lengthscales(model)[1]
    expected_verdict = [GPR_ROWS_CONSISTENT, GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED]
    @test model_lengthscales(model)[1] === raw_hyperparameters(reference)[1]
    appends = 0
    warm_refits = 0
    previous_total = 0.0
    for (k, distance) in enumerate((1.3, 1.5, 0.8))
        row = dimer_row(distance)
        oracle_calls += 1
        push!(rows, row)
        judged = model_rows_agree(
            model, reshape(row.position, 1, :), [row.energy],
            reshape(row.gradient, 1, :),
        )
        @test judged.verdict == expected_verdict[k]
        reference_verdict, reference_evidence = raw_rows_agree(reference, row)
        @test judged.verdict == reference_verdict
        @test judged.evidence_nats === reference_evidence
        @test (judged.verdict == GPR_ROWS_CONTRADICTED) == (judged.evidence_nats >= 1.0)
        @test judged.evidence_nats >= previous_total
        previous_total = judged.evidence_nats
        @test model_n_observations(model) == length(rows) - 1
        if judged.verdict == GPR_ROWS_CONSISTENT
            model_append_fixed(
                model, reshape(row.position, 1, :), [row.energy],
                reshape(row.gradient, 1, :),
            )
            raw_append_fixed(reference, row)
            appends += 1
        else
            model_train_warm(
                model,
                permutedims(hcat((r.position for r in rows)...)),
                [r.energy for r in rows],
                permutedims(hcat((r.gradient for r in rows)...)),
            )
            raw_train_warm(reference, rows)
            warm_refits += 1
            previous_total = 0.0
        end
        @test model_n_observations(model) == length(rows)
    end
    @test appends == 2
    @test warm_refits == 1
    @test oracle_calls == 8
    refitted_lengthscale = model_lengthscales(model)[1]
    @test isfinite(refitted_lengthscale) && refitted_lengthscale > 0.0
    @test abs(refitted_lengthscale - fitted_lengthscale) > 1e-3
    lengthscale, magn_sigma2, sigma2 = raw_hyperparameters(reference)
    @test model_lengthscales(model)[1] === lengthscale
    @test model_magn_sigma2(model) === magn_sigma2
    @test model_sigma2(model) === sigma2
end

# Exact forces with an energy a hundred posterior spreads off contradict the
# posterior with exactly (100^2 - 1) / 2 nats, whichever optimizer fitted it.
@testset "evidence gate judges the energy and refuses a missing one" begin
    model, _ = fitted_dimer_model()
    row = dimer_row(1.3)
    posterior = model_predict_full(model, row.position)
    @test posterior.variance > 0.0
    judged = model_rows_agree(
        model, reshape(row.position, 1, :),
        [posterior.energy + 100.0 * sqrt(posterior.variance)],
        reshape(posterior.gradient, 1, :),
    )
    @test judged.verdict == GPR_ROWS_CONTRADICTED
    @test isapprox(judged.evidence_nats, 4999.5; rtol=1e-12)
    @test_throws ArgumentError model_rows_agree(
        model, reshape(row.position, 1, :), Float64[],
        reshape(row.gradient, 1, :),
    )
end

@testset "evidence gate refuses a destroyed model" begin
    model, rows = fitted_dimer_model()
    row = dimer_row(1.3)
    GPRidge.destroy!(model)
    @test_throws ErrorException model_rows_agree(
        model, reshape(row.position, 1, :), [row.energy],
        reshape(row.gradient, 1, :),
    )
    @test_throws ErrorException model_train_warm(
        model,
        permutedims(hcat((r.position for r in rows)...)),
        [r.energy for r in rows],
        permutedims(hcat((r.gradient for r in rows)...)),
    )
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
