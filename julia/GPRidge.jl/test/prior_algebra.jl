function _identity_warp(x::Cdouble, y::Ptr{Cdouble}, dy::Ptr{Cdouble}, ::Ptr{Cvoid})
    unsafe_store!(y, x)
    unsafe_store!(dy, 1.0)
    return nothing
end

function _identity_feature(x::Ptr{Cdouble}, n_in::Cint, phi::Ptr{Cdouble}, ::Cint,
                           jacobian::Ptr{Cdouble}, ::Ptr{Cvoid})
    for i in 1:n_in
        unsafe_store!(phi, unsafe_load(x, i), i)
        for j in 1:n_in
            unsafe_store!(jacobian, i == j ? 1.0 : 0.0, (i - 1) * n_in + j)
        end
    end
    return nothing
end

@testset "prior algebra" begin
    # Shared cross-binding fixture: mirrors the C tests in
    # tests/gpr/capi/CapiPriorAlgebraTest.cpp (atoms_simple(2), sigma2 = 1e-8,
    # library defaults otherwise). The pinned doubles are the C++ reference
    # implementation's output captured from the same build.
    fixture_R = [0.0 0.0 0.0 1.10 0.0 0.0;
                 0.0 0.0 0.0 1.25 0.0 0.0]
    fixture_E = [-0.8, -0.95]
    fixture_G = [-1.2 0.0 0.0 1.2 0.0 0.0;
                 0.4 0.0 0.0 -0.4 0.0 0.0]
    fixture_query = [0.0, 0.0, 0.0, 1.18, 0.0, 0.0]
    # SCG stops at 1e-4 in objective and parameter displacement. This remains
    # five orders tighter while allowing BLAS-dependent variation in its last
    # accepted iterate.
    scg_prediction_tolerance = 1e-9

    function fixture_model(prior)
        atoms = atoms_simple(2)
        model = model_create(GPR_MODEL_GP)
        model_init(model, atoms; max_iter=400, report_level=0)
        model_set_sigma2(model, 1e-8)
        model_set_prior!(model, prior)
        model_train(model, fixture_R, fixture_E, fixture_G)
        return model
    end

    @testset "constant prior mean" begin
        model = fixture_model(prior_mean_constant(-4.25))
        pred = model_predict(model, fixture_query)
        @test pred.energy ≈ -0.87040865435168646 atol = scg_prediction_tolerance
        @test pred.gradient[1] ≈ 1.4084846859597875 atol = scg_prediction_tolerance
        @test pred.gradient[4] ≈ -1.4084846859597875 atol = scg_prediction_tolerance

        far = model_predict(model, [0.0, 0.0, 0.0, 50.0, 0.0, 0.0])
        @test far.energy ≈ -4.25 atol = 1e-3
    end

    @testset "linear prior mean" begin
        slope = [0.25, -0.4, 0.15, -0.25, 0.4, -0.15]
        intercept = -2.3
        r_train = [0.1 0.2 -0.3 0.5 -0.1 0.4;
                   -0.2 0.3 0.1 -0.4 0.2 0.6;
                   0.3 -0.1 0.2 0.1 -0.3 0.2]
        e_train = r_train * slope .+ intercept
        g_train = repeat(reshape(slope, 1, :), 3, 1)

        atoms = atoms_simple(2)
        model = model_create(GPR_MODEL_GP)
        model_init(model, atoms; max_iter=400, report_level=0)
        model_set_sigma2(model, 1e-8)
        model_set_prior!(model, prior_mean_linear(slope, intercept))
        model_train(model, r_train, e_train, g_train)

        query = [1.2, -0.8, 0.5, 9.4, -1.1, 0.7]
        pred = model_predict(model, query)
        @test pred.energy ≈ -4.5 atol = 1e-8
        @test pred.gradient ≈ slope atol = 1e-8
    end

    @testset "rgpot prior mean" begin
        model = fixture_model(prior_mean_rgpot("lj", 1.0))
        pred = model_predict(model, fixture_query)
        @test pred.energy ≈ -0.82280506332880321 atol = scg_prediction_tolerance
        @test pred.gradient[1] ≈ 2.2249136732771033 atol = scg_prediction_tolerance
        @test pred.gradient[4] ≈ -2.2249136732771033 atol = scg_prediction_tolerance
    end

    @testset "callback potential prior mean" begin
        harmonic = (positions, _numbers) ->
            (0.5 * sum(abs2, positions), -positions)
        pot = potential_from_force(harmonic)
        atoms = atoms_simple(2)
        model = fixture_model(prior_mean_potential(pot, atoms, 1.0))
        pred = model_predict(model, fixture_query)
        @test pred.energy ≈ -0.86075693516939045 atol = scg_prediction_tolerance
        @test pred.gradient[1] ≈ 3.4208118768151627 atol = scg_prediction_tolerance
        @test pred.gradient[4] ≈ -2.2408118768151626 atol = scg_prediction_tolerance
    end

    @testset "with_kernel composes the prior and the kernel" begin
        se = kernel_squared_exponential([0.8, 1.1, 0.8, 1.1, 0.8, 1.1], 1.3)
        lin = kernel_linear(fill(0.3, 6))
        with_se = prior_with_kernel(prior_mean_constant(-4.25), se)
        prior = prior_with_kernel(with_se, lin)
        pred = model_predict(fixture_model(prior), fixture_query)
        # The kernel summands enter the trained covariance, so the posterior
        # moves away from the bare constant-mean value.
        @test abs(pred.energy - -0.87040865435168646) > 1e-3
        @test pred.energy ≈ -0.85619093413502512 atol = scg_prediction_tolerance
        @test pred.gradient[1] ≈ 1.6728549007147691 atol = scg_prediction_tolerance
        @test pred.gradient[4] ≈ -1.6786576542746396 atol = scg_prediction_tolerance

        # Composition sums: se + linear differs from se alone.
        se_pred = model_predict(fixture_model(with_se), fixture_query)
        @test abs(pred.energy - se_pred.energy) > 1e-6
        @test se_pred.energy ≈ -0.86254988899732377 atol = scg_prediction_tolerance
    end

    @testset "set_prior_merge rejects expert merges" begin
        model = fixture_model(prior_mean_constant(-4.25))
        err = try
            model_set_prior_merge!(model, "bcm"); nothing
        catch e
            e
        end
        @test err isa GPRidgeError && err.status == GPR_ERR_UNSUPPORTED
        err = try
            model_set_prior_merge!(model, "multifidelity-lj"); nothing
        catch e
            e
        end
        @test err isa GPRidgeError && err.status == GPR_ERR_INVALID_ARG
        @test model_set_prior_merge!(model, "off") === nothing
    end

    @testset "kernel transforms" begin
        left = [0.3, -0.2]
        right = [-0.1, 0.4]
        se = kernel_squared_exponential([0.8, 1.1], 1.3)
        k = kernel_covariance(se, left, 1, right, 1, 2)[1]

        total = kernel_sum(se, kernel_constant(0.5, 2))
        @test kernel_covariance(total, left, 1, right, 1, 2)[1] ≈ k + 0.5 atol = 1e-12
        k01 = kernel_covariance(se, left, 1, right, 1, 2; left_channel=0, right_channel=1)[1]
        scaled = kernel_scale(2.5, se)
        @test kernel_covariance(scaled, left, 1, right, 1, 2;
                                left_channel=0, right_channel=1)[1] ≈ 2.5 * k01 atol = 1e-12

        active = kernel_active_dims(kernel_squared_exponential([0.8], 1.3), [0], 2)
        @test kernel_covariance(active, left, 1, right, 1, 2)[1] ≈
              1.3 * exp(-0.5 * ((left[1] - right[1]) / 0.8)^2) atol = 1e-12

        identity_warp = @cfunction(_identity_warp, Cvoid,
                                   (Cdouble, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
        warped = kernel_warp_raw(se, identity_warp)
        @test kernel_covariance(warped, left, 1, right, 1, 2)[1] ≈ k atol = 1e-12

        identity_feature = @cfunction(_identity_feature, Cvoid,
                                      (Ptr{Cdouble}, Cint, Ptr{Cdouble}, Cint, Ptr{Cdouble}, Ptr{Cvoid}))
        pulled = kernel_change_of_variables_raw(se, 2, 2, identity_feature)
        k10 = kernel_covariance(se, left, 1, right, 1, 2; left_channel=1)[1]
        @test kernel_covariance(pulled, left, 1, right, 1, 2; left_channel=1)[1] ≈ k10 atol = 1e-12

        # The swap-invariant energy block ignores the order of x_1 and x_2.
        swapped = kernel_invariant_swap(se, 0, 1, 2)
        @test kernel_covariance(swapped, left, 1, right, 1, 2)[1] ≈
              kernel_covariance(swapped, reverse(left), 1, right, 1, 2)[1] atol = 1e-12

        periodic = kernel_periodize(se, [0.0, 0.0, 1.0, 0.0, -1.0, 0.0], 3, 2)
        @test kernel_covariance(periodic, left, 1, right, 1, 2)[1] ==
              kernel_covariance(periodic, right, 1, left, 1, 2)[1]
        @test_throws GPRidgeError kernel_periodize(se, [0.0, 0.0, 1.0], 3, 2)
    end

    @testset "atom kernels" begin
        atoms = atoms_create(; n_atoms=2, types=[0, 1], atomic_numbers=[18, 10])
        x = [0.1, 0.2, -0.1, 1.2, 0.1, 0.0]
        y = [0.3, -0.2, 0.4, 1.0, -0.1, 0.2]
        neon = kernel_squared_exponential([0.8, 1.1, 0.9], 1.3)
        species = kernel_species_active_dims(neon, atoms, 10)
        @test kernel_covariance(species, x, 1, y, 1, 6)[1] ≈
              kernel_covariance(neon, x[4:6], 1, y[4:6], 1, 3)[1] atol = 1e-12

        # Inverse distances are translation invariant.
        inverse = kernel_inverse_distance(kernel_squared_exponential([0.5], 1.0), atoms)
        @test kernel_covariance(inverse, x .+ 0.37, 1, y, 1, 6)[1] ≈
              kernel_covariance(inverse, x, 1, y, 1, 6)[1] atol = 1e-12
    end

    @testset "Kennedy-O'Hagan fits and committee" begin
        x_low = collect(0.0:0.45:1.8)
        e_low = 0.4 .* sin.(x_low) .- 0.1 .* x_low .^ 2
        x_high = [0.0, 0.9, 1.8]
        e_high = 0.7 .* sin.(x_high) .+ 0.05 .* x_high .^ 2
        koh = koh_create()
        koh_fit!(koh, x_low, e_low, 5, x_high, e_high, 3, 1)
        @test isfinite(koh_rho(koh))
        pred = koh_predict(koh, x_high, 3, 1)
        @test maximum(abs.(pred.mean .- e_high)) < 1e-3

        slope = [0.4, -0.3]
        xs = [-0.8, -0.6, -0.2, 0.3, 0.1, -0.5, 0.5, 0.2, 0.7, -0.4]
        es = [1.5 * (slope[1] * xs[2i - 1] + slope[2] * xs[2i] + 0.1) + 0.2 * xs[2i - 1]
              for i in 1:5]
        surface_koh = koh_create()
        koh_fit_surface!(surface_koh, prior_mean_linear(slope, 0.1), nothing, xs, es, 5, 2)
        surface_pred = koh_predict(surface_koh, xs, 5, 2)
        @test maximum(abs.(surface_pred.mean .- es)) < 1e-3
        se2 = kernel_squared_exponential([0.8, 1.1], 1.0)
        @test_throws GPRidgeError koh_fit_surface!(surface_koh, prior_multifidelity(0.5, se2, se2),
                                                   nothing, xs, es, 5, 2; optimize=false)

        # One product-of-experts member reproduces its own posterior.
        committee = committee_create(GPRidge.GPR_EXPERT_POE)
        committee_add_model!(committee, fixture_model(prior_mean_constant(-4.25)))
        merged = committee_predict(committee, fixture_query)
        @test merged.energy ≈ -0.87040865435168646 atol = scg_prediction_tolerance
        @test merged.energy_variance > 0.0
    end

    @testset "multifidelity covariance" begin
        left = [0.3, -0.2]
        right = [-0.1, 0.4]
        low = kernel_squared_exponential([0.8, 1.1], 1.3)
        delta = kernel_matern52([0.8, 1.1], 0.7)
        prior = prior_multifidelity(0.6, low, delta)

        cov00 = prior_multifidelity_covariance(prior, 0, 0, left, 1, left, 1, 2)
        cov01 = prior_multifidelity_covariance(prior, 0, 1, left, 1, right, 1, 2)
        cov11 = prior_multifidelity_covariance(prior, 1, 1, right, 1, right, 1, 2)
        @test cov00[1] ≈ 1.3 atol = 1e-12
        @test cov01[1] ≈ 0.59320117384984894 atol = 1e-12
        @test cov11[1] ≈ 1.1679999999999999 atol = 1e-12

        # Analytic Kennedy-O'Hagan structure against the kernel algebra.
        k_low_lr = kernel_covariance(low, left, 1, right, 1, 2)
        k_low_rr = kernel_covariance(low, right, 1, right, 1, 2)
        k_delta_rr = kernel_covariance(delta, right, 1, right, 1, 2)
        @test cov01[1] ≈ 0.6 * k_low_lr[1] atol = 1e-12
        @test cov11[1] ≈ 0.36 * k_low_rr[1] + k_delta_rr[1] atol = 1e-12
    end

    @testset "expert merges" begin
        poe = prior_merge_experts(GPRidge.GPR_EXPERT_POE, [1.0, 3.0], [0.5, 0.5])
        @test poe.mean ≈ 2.0 atol = 1e-12
        @test poe.variance ≈ 0.25 atol = 1e-12

        bcm = prior_merge_experts(GPRidge.GPR_EXPERT_BCM, [1.0, 3.0], [0.5, 0.5];
                                  prior_mean=2.0, prior_variance=1.0)
        @test bcm.mean ≈ 2.0 atol = 1e-12
        @test bcm.variance > 0.0
    end

    @testset "learned expert weights" begin
        targets = [1.0, 2.0, 3.0, 4.0]
        cal_means = [1.01, 5.0, 1.99, 5.0, 3.02, 5.0, 3.98, 5.0]
        cal_vars = repeat([0.02, 0.05], 4)
        weights = prior_learn_expert_weights(targets, cal_means, cal_vars, 4, 2)
        @test sum(weights) ≈ 1.0 atol = 1e-12
        @test weights[1] > 0.85
    end

    @testset "prior evaluations accounting" begin
        before = prior_evaluations()
        model = fixture_model(prior_mean_rgpot("lj", 1.0))
        # Training evaluates the prior surface once per observation and
        # channel: exactly 6, matching the C and C++ accounting pins.
        @test prior_evaluations() - before == 6
        model_predict(model, fixture_query)
        @test prior_evaluations() - before == 7
    end

    @testset "prior handles destroy cleanly" begin
        prior = prior_mean_constant(-4.25)
        composed = prior_with_kernel(prior, kernel_squared_exponential([0.8, 1.1], 1.3))
        prior = nothing
        composed = nothing
        GC.gc()
        # The library stays sound after the handles are gone.
        poe = prior_merge_experts(GPRidge.GPR_EXPERT_POE, [1.0, 3.0], [0.5, 0.5])
        @test poe.mean ≈ 2.0 atol = 1e-12
    end
end
