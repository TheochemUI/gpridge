# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Exact conditioning of correlated surrogate eigenvalue errors.

For E = W diag(e) W.T, independent e_k do not give independent E_ab.
The unique symmetric entries have loading B_(ab),k = W_ak W_bk and
covariance B V B.T. Independent coupling errors add a diagonal D.
Conditioning C = D + B V B.T must retain its off-diagonal covariances.

The checks use exact rational arithmetic. A two-dimensional counterexample
compares the stated eigenvalue-error prior with independent entry marginals.
A second check verifies conditioning through a latent system of order d,
without factoring the full covariance of d(d+1)/2 matrix entries.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def condition(covariance, observation, noise, residual):
    cross = covariance * observation.T
    gain = cross * (observation * cross + noise).inv()
    return gain * residual, covariance - gain * cross.T


def main():
    rotation = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    entries = [(0, 0), (0, 1), (1, 1)]
    loading = sp.Matrix(
        [[rotation[a, k] * rotation[b, k] for k in range(2)] for a, b in entries]
    )
    covariance = loading * loading.T
    assert covariance[0, 2] == sp.Rational(1, 2)
    equal_diagonals = sp.Matrix([[1, 0, -1]])
    assert equal_diagonals * covariance * equal_diagonals.T == sp.zeros(1)

    # The first column observes E_00 and E_10 with variance 1/10 each.
    observation = sp.Matrix([[1, 0, 0], [0, 1, 0]])
    noise = sp.eye(2) / 10
    residual = sp.Matrix([1, 0])
    mean, posterior = condition(covariance, observation, noise, residual)
    diagonal = sp.diag(*covariance.diagonal())
    diagonal_mean, diagonal_posterior = condition(
        diagonal, observation, noise, residual
    )
    assert mean == sp.Matrix([sp.Rational(5, 6), 0, sp.Rational(5, 6)])
    assert diagonal_mean == sp.Matrix([sp.Rational(5, 6), 0, 0])
    assert posterior[2, 2] == sp.Rational(1, 12)
    assert diagonal_posterior[2, 2] == sp.Rational(1, 2)
    assert equal_diagonals * posterior * equal_diagonals.T == sp.zeros(1)
    assert (equal_diagonals * diagonal_posterior * equal_diagonals.T)[0] == sp.Rational(
        7, 12
    )

    # Observing a diagonal entry cannot reduce the orthogonal off-diagonal
    # uncertainty, however precise that observation becomes. Forming normal
    # equations can lose this nullspace in finite precision.
    fine_noise = sp.Symbol("fine_noise", positive=True)
    one_entry = sp.Matrix([[1, 0, 0]])
    one_mean, one_posterior = condition(
        covariance, one_entry, sp.Matrix([[fine_noise]]), sp.Matrix([1])
    )
    assert one_mean[1] == 0
    assert one_posterior[1, 1] == sp.Rational(1, 2)
    assert sp.simplify(one_posterior[0, 0] - fine_noise / (1 + 2 * fine_noise)) == 0

    # A latent Gaussian solve retains both eigenvalue and coupling errors.
    eigenvalue_covariance = sp.diag(sp.Rational(3, 2), sp.Rational(5, 3))
    coupling_covariance = sp.diag(
        sp.Rational(2, 5), sp.Rational(1, 5), sp.Rational(2, 5)
    )
    full = coupling_covariance + loading * eigenvalue_covariance * loading.T
    exact_mean, exact_covariance = condition(full, observation, noise, residual)
    measured_loading = observation * loading
    effective_noise = observation * coupling_covariance * observation.T + noise
    local_gain = coupling_covariance * observation.T * effective_noise.inv()
    latent_covariance = (
        eigenvalue_covariance.inv()
        + measured_loading.T * effective_noise.inv() * measured_loading
    ).inv()
    latent_mean = (
        latent_covariance * measured_loading.T * effective_noise.inv() * residual
    )
    remaining_loading = loading - local_gain * measured_loading
    factored_mean = local_gain * residual + remaining_loading * latent_mean
    factored_covariance = (
        coupling_covariance
        - local_gain * observation * coupling_covariance
        + remaining_loading * latent_covariance * remaining_loading.T
    )
    assert factored_mean == exact_mean
    assert factored_covariance == exact_covariance
    assert exact_covariance == exact_covariance.T
    assert all(exact_covariance[:n, :n].det() > 0 for n in range(1, 4))

    # The evidence can use the small latent precision without subtracting
    # nearly equal quadratic forms in the observed covariance's inverse.
    design = sp.Matrix([[1, 2], [3, -1], [2, 1]]) / 7
    observed = sp.Matrix([1, 4, -1])
    latent_precision = sp.eye(2) + design.T * design
    observed_covariance = sp.eye(3) + design * design.T
    evidence_mean = latent_precision.inv() * design.T * observed
    evidence_residual = observed - design * evidence_mean
    assert latent_precision.det() == observed_covariance.det()
    assert (evidence_residual.T * evidence_residual + evidence_mean.T * evidence_mean)[
        0
    ] == (observed.T * observed_covariance.inv() * observed)[0]

    # Opposite diagonal residuals lie outside the eigenvalue-error span.
    # Independent marginals nevertheless prefer zero coupling variance.
    absolute, coupling = sp.symbols("absolute coupling", positive=True)
    r = sp.Matrix([1, 4, -1])
    c = absolute * covariance + sp.diag(coupling, coupling / 2, coupling)
    marginal_nll = sum((sp.log(c[j, j]) + r[j] ** 2 / c[j, j]) / 2 for j in range(3))
    at_boundary = {absolute: 12, coupling: 0}
    assert sp.diff(marginal_nll, absolute).subs(at_boundary) == 0
    assert sp.diff(marginal_nll, coupling).subs(at_boundary) == sp.Rational(5, 72)
    stencil = sp.Symbol("stencil", positive=True)
    noisy = c + sp.diag(stencil, stencil / 2, stencil)
    joint_nll = (sp.log(noisy.det()) + (r.T * noisy.inv() * r)[0]) / 2
    joint_slope = sp.diff(joint_nll, coupling).subs(at_boundary)
    assert sp.limit(joint_slope, stencil, 0, dir="+") == -sp.oo
    zero_noise_joint = joint_nll.subs(stencil, 0)
    joint_optimum = {absolute: 14, coupling: 2}
    assert sp.diff(zero_noise_joint, absolute).subs(joint_optimum) == 0
    assert sp.diff(zero_noise_joint, coupling).subs(joint_optimum) == 0
    fitted_covariance = c.subs(joint_optimum)
    eigenbasis_entries = sp.Matrix(
        [
            [sp.Rational(1, 2), 1, sp.Rational(1, 2)],
            [sp.Rational(1, 2), 0, -sp.Rational(1, 2)],
            [sp.Rational(1, 2), -1, sp.Rational(1, 2)],
        ]
    )
    transformed_residual = eigenbasis_entries * r
    # Each independent entry variance equals its observed squared residual,
    # the global optimum of the three scalar Gaussian variance likelihoods.
    assert eigenbasis_entries * fitted_covariance * eigenbasis_entries.T == sp.diag(
        *[v**2 for v in transformed_residual]
    )
    # Isotropic column noise contributes the same diagonal/half-off-diagonal
    # pattern as coupling error. For noise below 2 the optimum subtracts
    # exactly that noise variance from the coupling component.
    noisy_optimum = {absolute: 14, coupling: 2 - stencil}
    assert sp.simplify(sp.diff(joint_nll, absolute).subs(noisy_optimum)) == 0
    assert sp.simplify(sp.diff(joint_nll, coupling).subs(noisy_optimum)) == 0
    assert sp.simplify(noisy.subs(noisy_optimum) - fitted_covariance) == sp.zeros(3)

    # Changing curvature units scales absolute, coupling and stencil
    # variances by s^2; relative variance is dimensionless. The objective
    # changes only by the constant 3 log(s), so its fitted model is invariant.
    unit_scale = sp.Symbol("unit_scale", positive=True)
    scaled_covariance = unit_scale**2 * noisy
    scaled_residual = unit_scale * r
    assert sp.simplify(scaled_covariance.det() - unit_scale**6 * noisy.det()) == 0
    assert (
        sp.simplify(
            (scaled_residual.T * scaled_covariance.inv() * scaled_residual)[0]
            - (r.T * noisy.inv() * r)[0]
        )
        == 0
    )
    noise_covariance = sp.diag(stencil, stencil / 2, stencil)
    scaled_noise = unit_scale**2 * noise_covariance
    assert (
        sp.simplify(
            scaled_covariance.det() / scaled_noise.det()
            - noisy.det() / noise_covariance.det()
        )
        == 0
    )

    # The joint likelihood's quadratic form is the residual at the latent
    # conditional mean plus its prior norm, avoiding subtractive cancellation.
    z_cov = (
        eigenvalue_covariance.inv()
        + measured_loading.T * effective_noise.inv() * measured_loading
    ).inv()
    z = z_cov * measured_loading.T * effective_noise.inv() * residual
    innovation = residual - measured_loading * z
    stable_quadratic = (innovation.T * effective_noise.inv() * innovation)[0] + (
        z.T * eigenvalue_covariance.inv() * z
    )[0]
    measured_covariance = observation * full * observation.T + noise
    assert (
        sp.simplify(
            stable_quadratic - (residual.T * measured_covariance.inv() * residual)[0]
        )
        == 0
    )
    latent_precision = z_cov.inv()
    assert (
        sp.simplify(
            measured_covariance.det()
            - effective_noise.det()
            * eigenvalue_covariance.det()
            * latent_precision.det()
        )
        == 0
    )
    # With coupling fixed, QR of the whitened loading isolates the part
    # of the observations that depends on eigenvalue-error variances.
    q = sp.Matrix([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    assert q.T * q == sp.eye(3)
    triangular = sp.Matrix([[2, 1], [0, 3]])
    loading_span = q[:, :2] * triangular
    va, vr = sp.symbols("va vr", nonnegative=True)
    latent = sp.diag(va + vr, va + 4 * vr)
    whitened_covariance = sp.eye(3) + loading_span * latent * loading_span.T
    reduced_covariance = sp.eye(2) + triangular * latent * triangular.T
    y = sp.Matrix([1, -3, 2])
    rotated = q.T * y
    assert sp.simplify(whitened_covariance.det() - reduced_covariance.det()) == 0
    assert (
        sp.simplify(
            (y.T * whitened_covariance.inv() * y)[0]
            - (rotated[:2, :].T * reduced_covariance.inv() * rotated[:2, :])[0]
            - rotated[2] ** 2
        )
        == 0
    )
    print("Correlated conditioning and reduced joint evidence verified exactly.")
    print(
        "Unmeasured E_11: exact mean 5/6 and variance 1/12; independent-entry mean 0 and variance 1/2."
    )
    print("Latent conditioning agrees exactly with the full Gaussian posterior.")
    print("Joint likelihood rejects zero coupling for a noncommuting measured Hessian.")
    print("Residual-form likelihood quadratic and latent determinant verified exactly.")
    print("Joint variance fitting is invariant under a change of curvature units.")


if __name__ == "__main__":
    main()
