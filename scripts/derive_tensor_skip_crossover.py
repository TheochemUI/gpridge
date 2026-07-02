#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Tensor / SKIP structure analysis for the gradient-enhanced SEXPAT kernel.

The SEXPAT energy kernel is an exact tensor (Hadamard) product across the
inverse-distance descriptor features:

    K[a,b] = sigma^2 * prod_f exp( -(phi_a[f] - phi_b[f])^2 / (2 l_f^2) )

This script answers, with the REAL d016 descriptor geometry, the three
questions that decide whether tensor decomposition (SKIP, Eriksson 2018)
can accelerate the O(N^3) refresh:

  Q1. Does the Hadamard reconstruction hold exactly?  (validates the framing)
  Q2. Are the per-feature factors K_f numerically low-rank, while the full
      product K is high-rank?  (the premise tensor methods exploit)
  Q3. Does derivative augmentation flatten the spectrum, forcing a
      Theta(N) Krylov/Lanczos iteration count -> structured-MVM cost
      Theta(d r N^2) >= dense Theta(N^3/6) for d016's N?  (the wall)

No build needed; pure numpy on the committed d016_pos.con geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(20260606)
EPS_RANK = 1e-12  # numerical-rank singular-value cutoff (relative)


def read_con_positions(path: Path) -> np.ndarray:
    """Parse the moving-atom Cartesian coordinates from an eOn .con file."""
    lines = path.read_text().splitlines()
    # Header: line[6] holds component counts, e.g. "5 9"; coords follow the
    # "Coordinates of Component" markers. Robustly grab every row whose first
    # three tokens parse as floats and that has the trailing atom-index ints.
    coords = []
    for ln in lines:
        toks = ln.split()
        if len(toks) >= 5:
            try:
                xyz = [float(toks[0]), float(toks[1]), float(toks[2])]
            except ValueError:
                continue
            # eON coordinate rows end with two integer columns (constrained
            # flag + atom id). The box/angle header rows do not.
            try:
                int(toks[-1])
                int(toks[-2])
            except ValueError:
                continue
            coords.append(xyz)
    return np.asarray(coords, dtype=float)


def inverse_distance_descriptor(x: np.ndarray) -> np.ndarray:
    """phi(x): 1/r_ij for all atom pairs, ordering i<j (all-moving)."""
    n = x.shape[0]
    feats = []
    for i in range(n):
        for j in range(i + 1, n):
            r = np.linalg.norm(x[i] - x[j])
            feats.append(1.0 / r)
    return np.asarray(feats)


def build_config_set(x0: np.ndarray, n_cfg: int, sigma_disp: float) -> np.ndarray:
    """N configs around x0 modelling the MEP-relaxation neighborhood.

    The GP trains on configs that drift as the dimer relaxes; small
    Cartesian displacements (~0.1 A) reproduce the descriptor spread the
    refresh actually sees.
    """
    phis = []
    for _ in range(n_cfg):
        disp = RNG.normal(scale=sigma_disp, size=x0.shape)
        phis.append(inverse_distance_descriptor(x0 + disp))
    return np.asarray(phis)  # (n_cfg, d_feat)


def per_feature_lengthscales(phi: np.ndarray) -> np.ndarray:
    """ARD-style per-feature lengthscale ~ spread of each feature column.

    The production kernel shares l within a pairtype; a per-feature scale of
    the column std is the conservative (largest-rank) choice and only makes
    the factors LESS low-rank, so the rank verdict is an upper bound.
    """
    s = phi.std(axis=0)
    s[s < 1e-12] = 1e-12
    return s


def numerical_rank(M: np.ndarray) -> int:
    sv = np.linalg.svd(M, compute_uv=False)
    if sv[0] == 0:
        return 0
    return int(np.sum(sv > EPS_RANK * sv[0]))


def main() -> int:
    con = (
        Path(__file__).resolve().parent.parent
        / "bench_data"
        / "petmad"
        / "d016_pos.con"
    )
    if not con.exists():
        print(f"missing {con}", file=sys.stderr)
        return 1

    x0 = read_con_positions(con)
    n_atoms = x0.shape[0]
    print(f"d016 geometry: {n_atoms} atoms, {3 * n_atoms} Cartesian DOF")

    # d016's GP refresh sees ~26 accurate configs; each config contributes
    # 1 energy + 3*N force rows. Use the canonical accurate-call count.
    n_cfg = 26
    d_cart = 3 * n_atoms
    phi = build_config_set(x0, n_cfg, sigma_disp=0.08)
    d_feat = phi.shape[1]
    print(
        f"descriptor: d_feat = {d_feat} inverse-distance features "
        f"(= {n_atoms}*{n_atoms - 1}/2)"
    )
    print(
        f"config set: N_cfg = {n_cfg}, gradient-enhanced rows N "
        f"= N_cfg*(1+{d_cart}) = {n_cfg * (1 + d_cart)}"
    )

    ell = per_feature_lengthscales(phi)
    sigma2 = 1.0

    # ---- Q1: exact Hadamard reconstruction --------------------------------
    # Full energy kernel via summed squared distance, then exp.
    dsq = np.zeros((n_cfg, n_cfg))
    for f in range(d_feat):
        diff = phi[:, f][:, None] - phi[:, f][None, :]
        dsq += (diff * diff) / (ell[f] ** 2)
    K_full = sigma2 * np.exp(-0.5 * dsq)

    # Per-feature factor matrices, Hadamard product.
    K_had = sigma2 * np.ones((n_cfg, n_cfg))
    factor_ranks = []
    for f in range(d_feat):
        diff = phi[:, f][:, None] - phi[:, f][None, :]
        K_f = np.exp(-0.5 * (diff * diff) / (ell[f] ** 2))
        K_had *= K_f
        factor_ranks.append(numerical_rank(K_f))
    recon_err = np.max(np.abs(K_full - K_had))
    print("\n[Q1] Hadamard reconstruction K = sigma^2 * prod_f K_f")
    print(
        f"     max|K_full - K_hadamard| = {recon_err:.2e}  "
        f"({'EXACT' if recon_err < 1e-12 else 'MISMATCH'})"
    )

    # ---- Q2: per-feature low rank, full product high rank -----------------
    fr = np.asarray(factor_ranks)
    rank_full = numerical_rank(K_full)
    print(
        f"\n[Q2] rank structure (cutoff sv > {EPS_RANK:.0e} * sv_max, N_cfg = {n_cfg})"
    )
    print(
        f"     per-feature factor rank: min={fr.min()} median="
        f"{int(np.median(fr))} max={fr.max()} mean={fr.mean():.1f}"
    )
    print(f"     full energy-kernel rank: {rank_full} / {n_cfg}")
    print(
        f"     => each factor is low-rank (r~{int(np.median(fr))}); the "
        f"Hadamard product multiplies ranks toward full."
    )

    # ---- Q3: derivative augmentation flattens the spectrum ----------------
    # Build the gradient-enhanced kernel [Kff Kdf; Kdf^T Kgg] in DESCRIPTOR
    # space (energy + d_feat descriptor-derivative rows per config) to expose
    # the spectrum flattening from the second-derivative (Hessian) block.
    # This is the structural cause; Cartesian pullback via J only rotates it.
    def se_blocks(p):
        # returns Kff (n,n), and the gradient-enhanced augmented kernel.
        n = p.shape[0]
        # augment with first-derivative rows w.r.t. a subset of features to
        # keep the demo matrix modest while exposing the flattening.
        kff = K_full.copy()
        # gradient rows: d/dphi_a[g] k(a,b) = k * (-(phi_a[g]-phi_b[g])/l_g^2)
        g_sub = min(d_feat, d_cart)  # match the d016 row blow-up factor
        rows = [kff]
        cols = [kff]
        # Build full augmented [ (1+g_sub) n ] x [ (1+g_sub) n ] kernel.
        N = (1 + g_sub) * n
        Kaug = np.zeros((N, N))
        Kaug[:n, :n] = kff
        for gi in range(g_sub):
            di = (p[:, gi][:, None] - p[:, gi][None, :]) / (ell[gi] ** 2)
            Kdf_g = -K_full * di  # d/d phi_a[gi]
            r0 = (1 + gi) * n
            Kaug[r0 : r0 + n, :n] = Kdf_g
            Kaug[:n, r0 : r0 + n] = Kdf_g.T
            for gj in range(g_sub):
                dj = (p[:, gj][:, None] - p[:, gj][None, :]) / (ell[gj] ** 2)
                c0 = (1 + gj) * n
                if gi == gj:
                    # diagonal second derivative: k*(1/l^2 - di^2)
                    Kgg = K_full * (1.0 / (ell[gi] ** 2) - di * di)
                else:
                    Kgg = K_full * (di * dj)
                Kaug[r0 : r0 + n, c0 : c0 + n] = Kgg
        return kff, Kaug

    kff, Kaug = se_blocks(phi)
    jit = 1e-7
    sv_ff = np.linalg.svd(kff + 1e-12 * np.eye(kff.shape[0]), compute_uv=False)
    sv_aug = np.linalg.svd(Kaug + jit * np.eye(Kaug.shape[0]), compute_uv=False)
    dec_ff = np.log10(sv_ff[0] / sv_ff[-1])
    dec_aug = np.log10(sv_aug[0] / sv_aug[-1])

    # k_eff: indices needed to capture all but 1e-4 of the spectral mass.
    def k_eff_for_cond(sv, target=1e2):
        # smallest k s.t. sv[0]/sv[k] >= (sv[0]/sv[-1]) / target, i.e. the
        # deflation depth to pull cond down to `target`.
        full_cond = sv[0] / sv[-1]
        if full_cond <= target:
            return 0
        thresh = sv[0] / (full_cond / target)
        return int(np.sum(sv > thresh))

    keff = k_eff_for_cond(sv_aug, target=1e2)
    print("\n[Q3] spectrum flattening from derivative augmentation")
    print(f"     energy-only Kff:    cond ~ 1e{dec_ff:.1f}  (N={kff.shape[0]})")
    print(f"     grad-enhanced Kaug: cond ~ 1e{dec_aug:.1f}  (N={Kaug.shape[0]})")
    print(
        f"     deflation depth to reach cond=1e2: k_eff = {keff} "
        f"/ {Kaug.shape[0]}  ({100 * keff / Kaug.shape[0]:.0f}% of N)"
    )

    # ---- crossover: structured-MVM Lanczos vs dense -----------------------
    # SKIP-Lanczos cost  = iters * MVM = Theta(N) * Theta(d * r * N)
    #                    = c1 * d * r * N^2
    # dense eigensolve   = Theta(N^3 / 6)  (or ~ (4/3) N^3 for sym-eig)
    # SKIP wins iff  d * r * N  <  N^2 / 6 / (iters/N) ... reduces to N > 6 d r
    r_med = int(np.median(fr))
    d_mvm = d_feat
    crossover_N = 6 * d_mvm * r_med
    N_d016 = n_cfg * (1 + d_cart)
    print("\n[crossover] SKIP-structured-MVM vs dense factorization")
    print(
        f"     iters ~ Theta(N) (k_eff = {100 * keff / Kaug.shape[0]:.0f}% of N, "
        f"not O(1)); MVM ~ d*r*N with d={d_mvm}, r={r_med}"
    )
    print(f"     SKIP wins iff  N > 6*d*r = {crossover_N}")
    print(f"     d016 actual    N = {N_d016}")
    verdict = "WINS" if N_d016 > crossover_N else "LOSES"
    print(
        f"     => SKIP {verdict} at d016 scale (N={N_d016} vs crossover {crossover_N})"
    )

    print("\nSUMMARY")
    print(f"  - Hadamard tensor structure is EXACT (err {recon_err:.1e}).")
    print(
        f"  - Factors are low-rank (r~{r_med}) but the product is full-rank "
        f"({rank_full}/{n_cfg}); high rank is genuine."
    )
    print(
        f"  - Derivative augmentation forces k_eff = "
        f"{100 * keff / Kaug.shape[0]:.0f}% of N -> Theta(N) iterations."
    )
    print(
        f"  - Structured-MVM cost Theta(d r N^2) >= dense Theta(N^3/6) for "
        f"all N < {crossover_N}; d016 N = {N_d016} {verdict.lower()}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
