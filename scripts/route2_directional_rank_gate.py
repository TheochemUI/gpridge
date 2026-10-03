# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Route 2 viability gate: is the d016 per-config force information directionally
low-rank (k ~ 3-5) so the gradient-enhanced kernel dimension can shrink from
N_obs*(D_cart+1) to N_obs*(k+1)?

Padidar et al. (NeurIPS 2021, arXiv:2107.04061) induce k << D directional
derivatives per config; viable iff the D Cartesian force components per config
live in ~k directions. For an inverse-distance-descriptor + SE kernel the
per-config force block is J_i^T (dK/dq), so the directional rank of the force
information is bounded by the numerical rank of the descriptor Jacobian J_i
(d_feat x D_cart). This script replicates the EXACT C++ descriptor Jacobian
(gpr/auxiliary/InverseDistanceDescriptor.cpp computeWithJacobian) on the real
d016 geometry and measures:

  1. SVD spectrum of J_i (the per-config directional structure).
  2. Force-prediction / kernel-force-block reconstruction error vs k for the
     analytic gradient-enhanced SE kernel built from these descriptors.

VIABLE iff k ~ 3-5 gives small reconstruction error; DEAD if it needs k ~ D_cart
(=42 -> after rigid-body removal, ~36).
"""

import numpy as np

np.set_printoptions(precision=4, suppress=False, linewidth=120)


def parse_con(path):
    """Parse the d016 .con: returns positions (N_atoms x 3), all atoms moving."""
    with open(path) as fh:
        lines = fh.readlines()
    # Layout (eOn .con): header lines, component count, per-component counts,
    # masses, then per-component "Element" + "Coordinates ..." + rows.
    n_components = int(lines[6].split()[0])
    counts = [int(c) for c in lines[7].split()[:n_components]]
    pos = []
    li = 9  # first "Element" line for component 1
    for c in range(n_components):
        li += 1  # skip element symbol line
        li += 1  # skip "Coordinates of Component k"
        for _ in range(counts[c]):
            parts = lines[li].split()
            pos.append([float(parts[0]), float(parts[1]), float(parts[2])])
            li += 1
    return np.asarray(pos, dtype=float)


def descriptor_with_jacobian(x):
    """Replicate InverseDistanceDescriptor::computeWithJacobian (no frozen).

    x: (N_mov, 3).  Returns phi (d_feat,), J (d_feat, 3*N_mov).
    Moving-moving pairs (j, i) with j < i, phi = 1/r,
    d(1/r)/dx_j = -(x_j - x_i)/r^3, d(1/r)/dx_i = +(x_j - x_i)/r^3.
    """
    N = x.shape[0]
    d_feat = N * (N - 1) // 2
    D = 3 * N
    phi = np.zeros(d_feat)
    J = np.zeros((d_feat, D))
    f = 0
    for j in range(N - 1):
        for i in range(j + 1, N):
            delta = x[j] - x[i]
            r = np.linalg.norm(delta)
            inv_r = 1.0 / r
            inv_r3 = inv_r**3
            phi[f] = inv_r
            g = delta * inv_r3  # = -d(1/r)/dx_j
            J[f, 3 * j : 3 * j + 3] = -g
            J[f, 3 * i : 3 * i + 3] = g
            f += 1
    return phi, J


def numerical_rank(s, rtol=1e-10):
    return int((s > rtol * s[0]).sum()) if s.size else 0


def main():
    con = (
        __import__("os").environ.get("GPR_OPTIM_ROOT", ".")
        + "/bench_data/petmad/d016_pos.con"
    )
    x0 = parse_con(con)
    N = x0.shape[0]
    D = 3 * N
    d_feat = N * (N - 1) // 2
    print(f"d016: N_atoms={N}  D_cart={D}  d_feat={d_feat}")
    print(f"rigid-body subspace dim = 6 (3 trans + 3 rot) -> internal DOF = {D - 6}")

    # ----- Check 1: directional rank of the per-config Jacobian -----------
    # Sample configs along a representative dimer-like manifold: the saddle
    # geometry x0 plus the search direction, and a few random internal
    # perturbations to mimic the late-phase training set (N_obs ~ 20 configs).
    rng = np.random.default_rng(0)
    direction_path = (
        __import__("os").environ.get("GPR_OPTIM_ROOT", ".")
        + "/bench_data/petmad/d016_direction.dat"
    )
    try:
        dirv = np.loadtxt(direction_path).reshape(-1)
        if dirv.size != D:
            dirv = None
    except Exception:
        dirv = None

    configs = [x0]
    if dirv is not None:
        for a in (0.05, 0.1, -0.05, 0.2):
            configs.append(x0 + a * dirv.reshape(N, 3))
    for _ in range(16):
        configs.append(x0 + 0.05 * rng.standard_normal((N, 3)))

    print("\n=== Check 1: SVD spectrum of per-config descriptor Jacobian J_i ===")
    print("(directional rank of the 42 Cartesian force components per config)")
    ranks = []
    spectra = []
    for ci, xc in enumerate(configs[:6]):
        _, J = descriptor_with_jacobian(xc)
        s = np.linalg.svd(J, compute_uv=False)
        rk = numerical_rank(s, rtol=1e-10)
        ranks.append(rk)
        spectra.append(s)
        if ci < 3:
            # energy captured by top-k singular directions (Frobenius)
            cum = np.cumsum(s**2) / np.sum(s**2)
            kshow = [2, 3, 5, 8, 16, min(36, len(s))]
            frac = {k: f"{cum[k - 1]:.4f}" for k in kshow if k <= len(s)}
            print(
                f"  config {ci}: rank(J)={rk}/{D}  "
                f"s[0]={s[0]:.3e} s[-1]={s[-1]:.3e}  "
                f"cum-energy by k {frac}"
            )
    print(
        f"  rank(J_i) over {len(ranks)} configs: "
        f"min={min(ranks)} max={max(ranks)} (expect ~{D - 6})"
    )

    # How many directions to reach 99% / 99.9% of force-direction energy:
    s = spectra[0]
    cum = np.cumsum(s**2) / np.sum(s**2)
    k99 = int(np.searchsorted(cum, 0.99) + 1)
    k999 = int(np.searchsorted(cum, 0.999) + 1)
    print(f"  config 0: k for 99% force-direction energy = {k99}, 99.9% = {k999}")

    # ----- Check 2: gradient-enhanced kernel force-block reconstruction ---
    # Build the analytic gradient-enhanced SE kernel on the descriptor space
    # for these configs, then ask: if we keep only k inducing directional
    # derivatives per config (project force rows onto the top-k right-singular
    # vectors of J_i), how well is the full force block / a force prediction
    # reconstructed?  k in {2,3,5,8,16,42}.
    print("\n=== Check 2: force-block reconstruction vs k inducing directions ===")
    # Standardize descriptors as the C++ does (mean-shift + per-feature std).
    Phi = []
    Js = []
    for xc in configs:
        phi, J = descriptor_with_jacobian(xc)
        Phi.append(phi)
        Js.append(J)
    Phi = np.array(Phi)
    mean = Phi.mean(axis=0)
    std = Phi.std(axis=0)
    std[std < 1e-12] = 1.0
    eps2 = 1.0  # unit shape after standardization (matches HS-SVD path)

    Qs = (Phi - mean) / std
    Jstd = [J / std[:, None] for J in Js]  # chain rule dq~/dx

    def se(qi, qj):
        d = qi - qj
        return np.exp(-eps2 * (d @ d))

    # Full Cartesian force row for config i wrt config j energy:
    #   dK_ij/dx_i = -2 eps2 (q_i - q_j) -> in descriptor space, times J_i^T.
    # We compare the exact force-force block diagonal entry's reconstruction.
    def force_block(i, j, Vk_i=None, Vk_j=None):
        qi, qj = Qs[i], Qs[j]
        k = se(qi, qj)
        dq = qi - qj
        # d/dq_i = -2 eps2 dq * k ; d2/dq_i dq_j = (2 eps2 I - 4 eps2^2 dq dq^T) k
        H_qq = (2 * eps2 * np.eye(len(qi)) - 4 * eps2 * eps2 * np.outer(dq, dq)) * k
        Ji, Jj = Jstd[i], Jstd[j]
        if Vk_i is not None:
            Ji = Vk_i @ (Vk_i.T @ Ji.T)  # project Cartesian onto top-k dirs
            Ji = Ji.T
        if Vk_j is not None:
            Jj = Vk_j @ (Vk_j.T @ Jj.T)
            Jj = Jj.T
        return Ji.T @ H_qq @ Jj  # (D x D) Cartesian force-force block

    # Exact diagonal force-force block for config 0 vs config 1.
    exact = force_block(0, 1)
    for k in (2, 3, 5, 8, 16, 36, 42):
        if k > D:
            continue
        # top-k right-singular vectors of J_0 and J_1 (Cartesian directions).
        _, _, Vt0 = np.linalg.svd(Jstd[0], full_matrices=False)
        _, _, Vt1 = np.linalg.svd(Jstd[1], full_matrices=False)
        V0 = Vt0[:k].T  # (D x k)
        V1 = Vt1[:k].T
        approx = force_block(0, 1, V0, V1)
        rel = np.linalg.norm(approx - exact) / np.linalg.norm(exact)
        print(f"  k={k:2d}: force-block rel reconstruction error = {rel:.3e}")

    print("\nVIABLE iff k~3-5 already gives small (<1e-3) error.")
    print("DEAD if error stays large until k ~ 36 (internal DOF) / 42.")


if __name__ == "__main__":
    main()
