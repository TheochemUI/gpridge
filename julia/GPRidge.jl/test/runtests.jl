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
