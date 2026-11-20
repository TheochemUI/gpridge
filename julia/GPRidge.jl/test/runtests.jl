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

# The fitted hyperparameters, and so the evidence totals, depend on the
# optimizer of the build (rgmin or the compatibility solver). The verdicts, the
# laws of the one-nat budget and the call counts do not, and are what these
# tests assert; the exact totals are pinned per configuration by the C and C++
# tests.
@testset "evidence gate: verdicts, budget laws and call counts" begin
    model, rows = fitted_dimer_model()
    oracle_calls = length(rows)
    fitted_lengthscale = model_lengthscales(model)[1]
    expected_verdict = [GPR_ROWS_CONSISTENT, GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED]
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
        @test (judged.verdict == GPR_ROWS_CONTRADICTED) == (judged.evidence_nats >= 1.0)
        @test judged.evidence_nats >= previous_total
        previous_total = judged.evidence_nats
        @test model_n_observations(model) == length(rows) - 1
        if judged.verdict == GPR_ROWS_CONSISTENT
            model_append_fixed(
                model, reshape(row.position, 1, :), [row.energy],
                reshape(row.gradient, 1, :),
            )
            appends += 1
        else
            model_train_warm(
                model,
                permutedims(hcat((r.position for r in rows)...)),
                [r.energy for r in rows],
                permutedims(hcat((r.gradient for r in rows)...)),
            )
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
    @test isapprox(judged.evidence_nats, 4999.5; rtol=1e-6)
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
