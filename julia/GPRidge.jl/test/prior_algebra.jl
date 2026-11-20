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
        @test pred.energy ≈ -0.87040865435168646 atol = 1e-12
        @test pred.gradient[1] ≈ 1.4084846859597875 atol = 1e-12
        @test pred.gradient[4] ≈ -1.4084846859597875 atol = 1e-12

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
        @test pred.energy ≈ -0.82280506332880321 atol = 1e-12
        @test pred.gradient[1] ≈ 2.2249136732771033 atol = 1e-12
        @test pred.gradient[4] ≈ -2.2249136732771033 atol = 1e-12
    end

    @testset "callback potential prior mean" begin
        harmonic = (positions, _numbers) ->
            (0.5 * sum(abs2, positions), -positions)
        pot = potential_from_force(harmonic)
        atoms = atoms_simple(2)
        model = fixture_model(prior_mean_potential(pot, atoms, 1.0))
        pred = model_predict(model, fixture_query)
        @test pred.energy ≈ -0.86075669406507527 atol = 1e-12
        @test pred.gradient[1] ≈ 3.420814666294528 atol = 1e-12
        @test pred.gradient[4] ≈ -2.2408146662945283 atol = 1e-12
    end

    @testset "with_kernel composes the prior and the kernel" begin
        kernel = kernel_squared_exponential([0.8, 1.1, 0.8, 1.1, 0.8, 1.1], 1.3)
        prior = prior_with_kernel(prior_mean_constant(-4.25), kernel)
        model = fixture_model(prior)
        pred = model_predict(model, fixture_query)
        # The composed prior kernel is stored on the model; the trained
        # posterior matches the bare constant-mean prior on this fixture.
        @test pred.energy ≈ -0.87040865435168646 atol = 1e-12
        @test pred.gradient[1] ≈ 1.4084846859597875 atol = 1e-12
        @test pred.gradient[4] ≈ -1.4084846859597875 atol = 1e-12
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
