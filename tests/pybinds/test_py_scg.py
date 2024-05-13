import pyegpr as egpr
import numpy as np
import pytest

TOL_TEST = 1e-03


def test_scg(test_refdat):
    auxpath = test_refdat / "gpr" / "ml"
    w = np.array([-18.7861445569979e000, -7.02546595438817e000, -7.02546595438817e000])
    y = np.array(
        [
            0.00000000000000e000,
            370.498489473903e-006,
            22.2174753484639e-003,
            21.4452456338877e-003,
            -22.2402530044595e-003,
            -33.1231900862804e-003,
            18.5353722102027e-003,
            28.3157675762483e-003,
            -17.3837548235882e-003,
            -15.8030003032378e-003,
            21.9137885404279e-003,
            20.8628464314946e-003,
            -25.8161071576406e-003,
            -38.3251019392285e-003,
        ]
    )
    x = np.zeros([14, 6])
    x_ind = np.zeros([14, 1])
    w_ref = np.array(
        [-11.7150224969728e000, 15.3888257106399e-003, -3.44764255084076e000]
    )
    tmp_matrix = np.loadtxt(auxpath / "InputX1.dat").reshape(14, 7)
    tmp = egpr.fieldDouble().assignFromEigenMatrix(tmp_matrix)
    x = tmp_matrix[:, :-1]
    x_ind = tmp_matrix[:, -1]
    conf_info = egpr.AtomsConfiguration()
    conf_info.atoms_froz_active.positions = np.loadtxt(
        auxpath / "ConfigurationFrozen.dat"
    )
    # ONLY assignments via = will work
    # Also cannot create and assign in one go
    tmp_isfro = egpr.fieldIndex()
    tmp_id = egpr.fieldIndex()
    tmp_atmnrs = egpr.fieldIndex()
    tmp_type = egpr.fieldIndex()
    tmp_pairtype = egpr.fieldInt()
    tmp_type.assignFromEigenMatrix(np.array([0, 1]))
    tmp_pairtype.assignFromEigenMatrix(np.array([0, 1, 1, None]).reshape(2, 2))
    # breakpoint()
    # conf_info.atoms_mov.type = tmp_type
    conf_info.n_pt = 2
    conf_info.pairtype = tmp_pairtype

    parameters_prior = egpr.PriorBase()
    parameters_prior.mu = 0.0
    parameters_prior.s2 = 1.0
    parameters_prior.nu = 20.0

    gpr_parameters = egpr.GPRSetup()
    gpr_parameters.jitter_sigma2 = 0.0

    gprmod = egpr.GaussianProcessRegression()
    gprmod.getSexpAtCovarianceFunction().setPriorParametersGaussian(parameters_prior)
    gprmod.getSexpAtCovarianceFunction().setPriorParametersSqrtt(parameters_prior)
    gprmod.getSexpAtCovarianceFunction().setMagnSigma2(6.93874748072254e-009)
    gprmod.getSexpAtCovarianceFunction().setLengthScale(888.953211438594e-006)
    gprmod.getSexpAtCovarianceFunction().setConfInfo(conf_info)
    gprmod.getConstantCovarianceFunction().setConstSigma2(1.0)
    gprmod.setParameters(gpr_parameters)

    settings = egpr.OptimizationAlgorithmSettings()
    settings.check_derivative = False
    settings.lambda_limit = 1e20
    settings.max_iter = 400
    settings.tolerance_func = 1e-4
    settings.tolerance_sol = 1e-4
    settings.report_level = 0

    egstruct = egpr.EnergyAndGradient()

    scg = egpr.SCG()
    # # scg.optimize()
    # scg.gpr_model = gprmod
    # breakpoint()
    # scg.optimize(x, x_ind, y, w)
    # print(x)
