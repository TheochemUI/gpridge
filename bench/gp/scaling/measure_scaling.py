#!/usr/bin/env python3
"""Scaling of the Sexpat joint Gram past the 21-image, 44-cell memo.

Lengths are one per element pairtype: the standard deviation of that
pairtype's inverse distances on the reference path. A pairtype that does
not move is dropped. No fitted length and no hand-set cutoff.

The principled nugget is the one the solver folds into the diagonal,
eta = N / (1/sqrt(eps) - 1), with N the joint row count (Helpers.h,
computePrincipledNugget with the production arguments d=0 and
gradient_enhanced=false). Relative spectra of K and of K with that
diagonal scaling do not depend on the learned signal variance.

Trace rank is the smallest k whose eigenvalues sum to at least
(1 - 1e-8) of the trace, the tolerance DerivativeSKI and DSkipProduct
use. Relative ranks count eigenvalues above 1e-4 and 1e-8 of the
largest. Effective dimension is the PCA count that holds 99% of
feature variance, the memo's definition, plus the count above eps
times the leading singular value.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np

ROOT = Path("/agent/repos/gpridge")
STRUCT = ROOT / "paper/jcim/records/chemistry/structures"
MEMO_JSON = Path("/tmp/nufft_ranks.json")
CELLS = ROOT / "bench/determinism/cells.txt"

TRACE_TOL = 1e-8
REL_TOLS = (1e-2, 1e-4, 1e-8)
EPS = float(np.finfo(float).eps)
KAPPA_MAX = 1.0 / np.sqrt(EPS)
SOLVE_BUDGET = np.sqrt(EPS)  # principledKappaMaxDefault: half the digits
# Likelihood sigma2 and jitter in main_neb.cpp makeGpSetup. Both are
# absolute shifts on the un-normalized classic profile. They scale out
# of the principled matrix and are reported as sigma_abs / signal.
PROD_ABS = 1e-4 + 1e-4
SPECTRUM_MAX = 4096
CHOL_MAX = 8192
FLOP_MAX = 6.0e10
CC_BOND = 1.526
CH_BOND = 1.094
TET = float(np.arccos(-1.0 / 3.0))

REPS = (
    "01_hcn",
    "11_trans_butadiene",
    "17_claisen",
    "14_hydro",
    "16_oxirane",
    "11_grignard",
)
BANDS = (4, 8, 16, 21, 32, 48, 64, 96, 128)
TRAIN = (4, 8, 10, 16, 32, 64, 96, 128)


def eta_of(n_rows: int) -> float:
    if n_rows <= 0:
        return 0.0
    return n_rows / (KAPPA_MAX - 1.0)


def parse_con(path: Path):
    lines = path.read_text().splitlines()
    idx = None
    for i, line in enumerate(lines):
        token = line.strip()
        if i > 2 and token.isdigit() and int(token) < 500:
            nxt = lines[i + 1].split()
            if nxt and all(p.lstrip("-").replace(".", "", 1).isdigit() for p in nxt):
                idx = i
                break
    if idx is None:
        raise RuntimeError(f"no species count in {path}")
    counts = [int(float(x)) for x in lines[idx + 1].split()]
    atoms = []
    elements = []
    i = idx + 2
    current = None
    while i < len(lines):
        text = lines[i].strip()
        if text.startswith("Coordinates"):
            i += 1
            while i < len(lines):
                parts = lines[i].split()
                if len(parts) < 3:
                    break
                try:
                    xyz = [float(parts[0]), float(parts[1]), float(parts[2])]
                except ValueError:
                    break
                atoms.append(xyz)
                elements.append(current)
                i += 1
            continue
        if text and not text[0].isdigit() and "header" not in text.lower():
            current = text.split()[0]
        i += 1
    pos = np.asarray(atoms, dtype=float)
    if pos.shape[0] != sum(counts):
        raise RuntimeError(f"{path}: {pos.shape[0]} atoms, header {sum(counts)}")
    return pos, elements


def families():
    out = {}
    for line in CELLS.read_text().splitlines():
        line = line.strip()
        if not line or "/" not in line:
            continue
        family, name = line.split("/", 1)
        out[name] = family
    return out


def pair_list(n_atoms: int):
    return [(a, b) for a in range(n_atoms) for b in range(a + 1, n_atoms)]


def features_jac(pos: np.ndarray):
    n_atoms = pos.shape[0]
    pairs = pair_list(n_atoms)
    d = len(pairs)
    phi = np.zeros(d)
    jac = np.zeros((d, 3 * n_atoms))
    for f, (a, b) in enumerate(pairs):
        diff = pos[a] - pos[b]
        r2 = float(np.dot(diff, diff))
        r = np.sqrt(r2)
        phi[f] = 1.0 / r
        g = diff / (r2 * r)
        jac[f, 3 * a : 3 * a + 3] = g
        jac[f, 3 * b : 3 * b + 3] = -g
    return phi, jac


def path_images(reactant, saddle, product, n_images: int):
    """n_images nodes, saddle kept when it is supplied.

    n_images=21 reproduces the memo (endpoints, saddle, 18 interior).
    """
    if n_images < 2:
        raise ValueError(n_images)
    if saddle is None:
        weights = np.linspace(0.0, 1.0, n_images)
        return np.stack([(1.0 - t) * reactant + t * product for t in weights])
    left = (n_images - 1) // 2
    right = n_images - 1 - left
    images = []
    if left > 0:
        for t in np.linspace(0.0, 1.0, left, endpoint=False):
            images.append((1.0 - t) * reactant + t * saddle)
    images.append(saddle.copy())
    if right > 0:
        # right steps from just after the saddle through the product.
        for t in np.linspace(0.0, 1.0, right + 1)[1:]:
            images.append((1.0 - t) * saddle + t * product)
    stack = np.stack(images)
    if stack.shape[0] != n_images:
        raise RuntimeError(f"path built {stack.shape[0]} images, wanted {n_images}")
    return stack


def memo_path(reactant, saddle, product, interior=18):
    """The memo's path_images, used only to check n_images=21."""
    total = interior + 2
    if saddle is None:
        weights = np.linspace(0.0, 1.0, total)
        return np.stack([(1.0 - t) * reactant + t * product for t in weights])
    left = max(interior // 2, 1)
    right = interior - left
    a = np.linspace(0.0, 1.0, left + 1, endpoint=False)
    b = np.linspace(0.0, 1.0, right + 2)
    images = [((1.0 - t) * reactant + t * saddle) for t in a]
    images += [((1.0 - t) * saddle + t * product) for t in b]
    return np.stack(images)


def trace_rank(ev_asc: np.ndarray, tol: float = TRACE_TOL) -> int:
    ev = np.clip(ev_asc, 0.0, None)[::-1]
    total = float(ev.sum())
    if total <= 0.0:
        return 0
    acc = 0.0
    keep = 0
    for lam in ev:
        acc += float(lam)
        keep += 1
        if acc >= (1.0 - tol) * total:
            break
    return keep


def rel_count(ev_asc: np.ndarray, tol: float) -> int:
    ev = np.clip(ev_asc, 0.0, None)
    if ev.size == 0:
        return 0
    lam_max = float(ev[-1])
    if lam_max <= 0.0:
        return 0
    return int(np.count_nonzero(ev > tol * lam_max))


def participation(ev_asc: np.ndarray) -> float:
    ev = np.clip(ev_asc, 0.0, None)
    total = float(ev.sum())
    if total <= 0.0:
        return 0.0
    p = ev[ev > 0.0] / total
    return float(np.exp(-np.sum(p * np.log(p))))


def condition(ev_asc: np.ndarray) -> float:
    ev = np.clip(ev_asc, 0.0, None)
    if ev.size == 0 or ev[-1] <= 0.0:
        return float("inf")
    floor = max(float(ev[0]), 1e-300)
    return float(ev[-1] / floor)


def spec_dict(ev_asc: np.ndarray) -> dict:
    return {
        "trace_rank": trace_rank(ev_asc),
        "rel_1e-2": rel_count(ev_asc, 1e-2),
        "rel_1e-4": rel_count(ev_asc, 1e-4),
        "rel_1e-8": rel_count(ev_asc, 1e-8),
        "participation": participation(ev_asc),
        "condition": condition(ev_asc),
        "neg": int(np.count_nonzero(ev_asc < -1e-8 * max(float(ev_asc[-1]), 0.0)))
        if ev_asc.size
        else 0,
        "trace": float(np.clip(ev_asc, 0.0, None).sum()) if ev_asc.size else 0.0,
        "lam_max": float(ev_asc[-1]) if ev_asc.size else 0.0,
        "lam_min": float(ev_asc[0]) if ev_asc.size else 0.0,
        "n": int(ev_asc.size),
    }


def pairtypes_of(elements):
    pairs = pair_list(len(elements))
    return [tuple(sorted((elements[a], elements[b]))) for a, b in pairs]


def length_model(phi, elements):
    """inv_l2 and the active mask. Length = pairtype std on this sample."""
    types = pairtypes_of(elements)
    inv_l2 = np.zeros(phi.shape[1])
    active = np.zeros(phi.shape[1], dtype=bool)
    for pt in sorted(set(types)):
        cols = [i for i, name in enumerate(types) if name == pt]
        scale = float(phi[:, cols].std(ddof=0))
        if scale > 0.0:
            inv_l2[cols] = 1.0 / (scale * scale)
            active[cols] = True
    return inv_l2, active


def scalar_kernel(phi, inv_l2) -> np.ndarray:
    scaled = phi * np.sqrt(inv_l2)
    sq = np.sum(scaled * scaled, axis=1)
    q = sq[:, None] + sq[None, :] - 2.0 * scaled @ scaled.T
    np.maximum(q, 0.0, out=q)
    return np.exp(-0.5 * q)


def joint_gram(phi, jacs, inv_l2) -> np.ndarray:
    n, d = phi.shape
    c = jacs.shape[2]
    rows = n * (1 + c)
    gram = np.zeros((rows, rows))
    W = np.transpose(jacs * inv_l2[None, :, None], (0, 2, 1))
    local = np.einsum("ncd,nd->nc", W, phi)
    stride = 1 + c
    for i in range(n):
        delta = phi[i] - phi
        q = np.einsum("nd,d->n", delta * delta, inv_l2)
        kvec = np.exp(-0.5 * q)
        d1 = 2.0 * (local[i][:, None] - W[i] @ phi.T)
        d2 = -2.0 * np.einsum("ncd,nd->cn", W, delta)
        d12 = -2.0 * np.einsum("cd,ndb->ncb", W[i], jacs)
        ri = i * stride
        for j in range(i, n):
            kk = float(kvec[j])
            ef = kk * (-0.5) * d2[:, j]
            fe = kk * (-0.5) * d1[:, j]
            ff = kk * (-0.5 * d12[j] + 0.25 * np.outer(d1[:, j], d2[:, j]))
            rj = j * stride
            gram[ri, rj] = kk
            gram[ri, rj + 1 : rj + stride] = ef
            gram[ri + 1 : ri + stride, rj] = fe
            gram[ri + 1 : ri + stride, rj + 1 : rj + stride] = ff
            if i != j:
                gram[rj, ri] = kk
                gram[rj, ri + 1 : ri + stride] = fe
                gram[rj + 1 : rj + stride, ri] = ef
                gram[rj + 1 : rj + stride, ri + 1 : ri + stride] = ff.T
    return 0.5 * (gram + gram.T)


def principled(K: np.ndarray) -> np.ndarray:
    """Folded nugget, the matrix production Cholesky sees: K_ii *= (1+eta)."""
    M = np.array(K, copy=True, order="C")
    n = M.shape[0]
    eta = eta_of(n)
    diag = np.diag(M).copy()
    M.flat[:: n + 1] = diag * (1.0 + eta)
    return M


def jacobi_principled(K: np.ndarray) -> np.ndarray:
    """Unit-diagonal correlation plus eta I.

    This is the matrix whose 2-norm condition the principled nugget bounds.
    The production factor is the folded form; chol(D A D) = D chol(A) carries
    the bound across. A nonpositive diagonal is roundoff and is not inverted.
    """
    n = K.shape[0]
    diag = np.maximum(np.diag(K), 0.0)
    scale = np.sqrt(diag)
    inv = np.zeros(n)
    safe = scale > 0.0
    inv[safe] = 1.0 / scale[safe]
    Kt = inv[:, None] * K * inv[None, :]
    Kt.flat[:: n + 1] += eta_of(n)
    return 0.5 * (Kt + Kt.T)


def joint_affordable(n, c, d, rows) -> bool:
    if rows > SPECTRUM_MAX:
        return False
    return (n * n * c * c * max(d, 1)) <= FLOP_MAX


def feature_pca(phi):
    centered = phi - phi.mean(axis=0, keepdims=True)
    # Economy SVD. Features can outnumber points.
    sv = np.linalg.svd(centered, compute_uv=False)
    energy = sv ** 2
    total = float(energy.sum())
    if total <= 0.0 or sv.size == 0:
        return 0, 0
    frac = np.cumsum(energy) / total
    pca99 = int(np.searchsorted(frac, 0.99) + 1)
    pca_eps = int(np.count_nonzero(sv > EPS * sv[0])) if sv[0] > 0 else 0
    return pca99, pca_eps


def pack_phi(images, elements, inv_l2=None, active=None, with_jac=True):
    phis = []
    jacs = []
    for image in images:
        phi, jac = features_jac(image)
        phis.append(phi)
        if with_jac:
            jacs.append(jac)
    phi = np.stack(phis)
    if inv_l2 is None:
        inv_l2, active = length_model(phi, elements)
    phi_a = phi[:, active]
    inv_a = inv_l2[active]
    jac_a = None
    if with_jac:
        jac_a = np.stack(jacs)[:, active, :]
    return phi_a, jac_a, inv_a, active, inv_l2


def spectrum_row(phi, jacs, inv_l2, want_joint: bool):
    ev_s = np.linalg.eigvalsh(scalar_kernel(phi, inv_l2))
    scalar = spec_dict(ev_s)
    pca99, pca_eps = feature_pca(phi)
    joint = None
    reg = None
    rows = 0
    if phi.size:
        c = 0 if jacs is None else jacs.shape[2]
        rows = phi.shape[0] * (1 + c)
    if want_joint and jacs is not None:
        n, d = phi.shape
        c = jacs.shape[2]
        if joint_affordable(n, c, d, rows):
            t0 = time.perf_counter()
            gram = joint_gram(phi, jacs, inv_l2)
            built = time.perf_counter() - t0
            ev_j = np.linalg.eigvalsh(gram)
            joint = spec_dict(ev_j)
            joint["build_s"] = built
            ev_r = np.linalg.eigvalsh(jacobi_principled(gram))
            reg = spec_dict(ev_r)
            del gram
    return scalar, joint, reg, rows, pca99, pca_eps


def skip_ranks(phi, inv_l2, cuts):
    n, d = phi.shape
    running = np.ones((n, n))
    out = {}
    wanted = set(cuts)
    for f in range(d):
        col = phi[:, f]
        diff = col[:, None] - col[None, :]
        running *= np.exp(-0.5 * inv_l2[f] * diff * diff)
        if (f + 1) in wanted or f + 1 == d:
            ev = np.linalg.eigvalsh(0.5 * (running + running.T))
            out[f + 1] = trace_rank(ev)
    return out


def derivative_cut_ranks(phi, inv_l2, cuts):
    """TT-cut rank, same Gaussian-integral Gram as the memo."""
    n, d = phi.shape
    out = {}
    for k in cuts:
        if k > d or k < 1:
            continue
        s = n * (1 + k)
        if s > 1200:
            continue
        point = np.repeat(np.arange(n), 1 + k)
        mode = np.tile(np.arange(1 + k), n)
        logabs = np.zeros((s, s))
        sign = np.ones((s, s))
        alive = np.ones((s, s), dtype=bool)
        for f in range(k):
            a = phi[:, f]
            ai = a[point]
            delta = ai[None, :] - ai[:, None]
            log_i00 = -(delta * delta) * inv_l2[f] / 4.0
            mod = mode == (f + 1)
            row = mod[:, None]
            col = mod[None, :]
            both = row & col
            row_only = row & ~col
            col_only = ~row & col
            plain = ~row & ~col
            logabs[plain] += log_i00[plain]
            factor_hg = delta * (0.5 * inv_l2[f])
            factor_hh = 0.5 * inv_l2[f] - (delta * delta) * (0.25 * inv_l2[f] ** 2)
            for mask, factor in (
                (row_only, factor_hg),
                (col_only, -factor_hg),
                (both, factor_hh),
            ):
                vals = factor[mask]
                zero = vals == 0.0
                if np.any(zero):
                    killed = np.zeros_like(alive)
                    killed[mask] = zero
                    alive &= ~killed
                good = ~zero
                if np.any(good):
                    dest = np.zeros_like(logabs)
                    dest[mask] = np.where(good, np.log(np.abs(vals)), 0.0)
                    logabs += dest
                    sgn = np.ones_like(sign)
                    sgn[mask] = np.where(good, np.sign(vals), 1.0)
                    sign *= sgn
                logabs[mask] += log_i00[mask]
        logabs = np.where(alive, logabs, -np.inf)
        finite = np.isfinite(logabs)
        if not np.any(finite):
            out[k] = {"size": s, "trace_rank": 0, "rel_1e-4": 0, "rel_1e-8": 0}
            continue
        shift = np.max(logabs[finite])
        gram = np.zeros((s, s))
        gram[finite] = sign[finite] * np.exp(logabs[finite] - shift)
        gram = 0.5 * (gram + gram.T)
        ev = np.linalg.eigvalsh(gram)
        out[k] = {
            "size": s,
            "trace_rank": trace_rank(ev),
            "rel_1e-4": rel_count(ev, 1e-4),
            "rel_1e-8": rel_count(ev, 1e-8),
        }
    return out


def load_cell(name: str):
    cell = STRUCT / name
    reactant, elements = parse_con(cell / "reactant.con")
    product, elements_p = parse_con(cell / "product.con")
    if elements != elements_p:
        raise RuntimeError(f"{name}: element mismatch")
    saddle = None
    saddle_path = cell / "gpridge-saddle.con"
    if saddle_path.exists():
        saddle, elements_s = parse_con(saddle_path)
        if elements_s != elements:
            raise RuntimeError(f"{name}: saddle elements")
    return reactant, saddle, product, elements


def nerf(a, b, c, bond, angle, dihedral):
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    normal = np.cross(b - a, bc)
    nn = np.linalg.norm(normal)
    if nn < 1e-12:
        tmp = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        normal = np.cross(tmp, bc)
        normal /= np.linalg.norm(normal)
    else:
        normal /= nn
    nb = np.cross(bc, normal)
    return c + bond * (
        -np.cos(angle) * bc
        + np.sin(angle) * np.cos(dihedral) * nb
        + np.sin(angle) * np.sin(dihedral) * normal
    )


def alkane_carbons(n_carbon: int, dihedrals: np.ndarray) -> np.ndarray:
    """Staggered chain. dihedrals are the NeRF angles for bonds after C2.

    A NeRF angle of 0 is the trans backbone (measured dihedral pi).
    """
    if n_carbon < 2:
        raise ValueError(n_carbon)
    pos = np.zeros((n_carbon, 3))
    pos[1, 0] = CC_BOND
    if n_carbon == 2:
        return pos
    dummy = np.array([-CC_BOND, 0.0, 0.0])
    pos[2] = nerf(dummy, pos[0], pos[1], CC_BOND, TET, np.pi)
    for i in range(3, n_carbon):
        phi = float(dihedrals[i - 3])
        pos[i] = nerf(pos[i - 3], pos[i - 2], pos[i - 1], CC_BOND, TET, phi)
    return pos


def _align(src, dst):
    src = src / np.linalg.norm(src)
    dst = dst / np.linalg.norm(dst)
    v = np.cross(src, dst)
    c = float(np.dot(src, dst))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        axis = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - src * np.dot(axis, src)
        axis /= np.linalg.norm(axis)
        vx = np.array(
            [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0.0]]
        )
        return np.eye(3) + 2.0 * (vx @ vx)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / float(np.dot(v, v)))


_TET_VERTS = np.array(
    [[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float
)
_TET_VERTS /= np.linalg.norm(_TET_VERTS, axis=1, keepdims=True)


def alkane_geometry(n_carbon: int, dihedrals: np.ndarray):
    carbons = alkane_carbons(n_carbon, dihedrals)
    atoms = [carbons[i] for i in range(n_carbon)]
    elements = ["C"] * n_carbon
    # Terminal carbons: three hydrogens completing the tetrahedron.
    for end, nbr in ((0, 1), (n_carbon - 1, n_carbon - 2)):
        direction = carbons[nbr] - carbons[end]
        rot = _align(_TET_VERTS[0], direction)
        for v in _TET_VERTS[1:]:
            atoms.append(carbons[end] + CH_BOND * (rot @ v))
            elements.append("H")
    # Interior carbons: two hydrogens, tetrahedral to both C-C bonds.
    for i in range(1, n_carbon - 1):
        u = carbons[i - 1] - carbons[i]
        w = carbons[i + 1] - carbons[i]
        u = u / np.linalg.norm(u)
        w = w / np.linalg.norm(w)
        bis = u + w
        bis = bis / np.linalg.norm(bis)
        perp = np.cross(u, w)
        perp = perp / np.linalg.norm(perp)
        a = (-1.0 / 3.0) / float(np.dot(bis, u))
        b = float(np.sqrt(max(0.0, 1.0 - a * a)))
        for sign in (1.0, -1.0):
            h = a * bis + sign * b * perp
            atoms.append(carbons[i] + CH_BOND * h)
            elements.append("H")
    return np.stack(atoms), elements


def assert_alkane():
    pos, elements = alkane_geometry(4, np.zeros(1))
    assert elements.count("C") == 4 and elements.count("H") == 10
    # C-C distances and a tetrahedral angle.
    cc = []
    carbons = pos[:4]
    for i in range(3):
        cc.append(np.linalg.norm(carbons[i + 1] - carbons[i]))
    if max(abs(x - CC_BOND) for x in cc) > 1e-8:
        raise RuntimeError(f"C-C drifted {cc}")
    u = carbons[0] - carbons[1]
    w = carbons[2] - carbons[1]
    cosang = float(np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w)))
    if abs(cosang + 1.0 / 3.0) > 1e-8:
        raise RuntimeError(f"bond angle {cosang}")
    # Every hydrogen is CH_BOND from exactly one carbon and not inside 0.9 A.
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist, np.inf)
    if float(dist.min()) < 0.9:
        raise RuntimeError(f"alkane clash {dist.min()}")


def alkane_endpoints(n_carbon: int):
    n_dih = max(n_carbon - 3, 0)
    trans = np.zeros(n_dih)
    gauche = trans.copy()
    if n_dih:
        # Central torsion to gauche. NeRF 2pi/3 measures as a 60 degree dihedral.
        gauche[n_dih // 2] = 2.0 * np.pi / 3.0
    reactant, elements = alkane_geometry(n_carbon, trans)
    product, elements_p = alkane_geometry(n_carbon, gauche)
    if elements != elements_p:
        raise RuntimeError("alkane elements")
    return reactant, product, elements, trans, gauche


def alkane_path(n_carbon: int, n_images: int):
    reactant, product, elements, trans, gauche = alkane_endpoints(n_carbon)
    n_dih = trans.size
    images = []
    for t in np.linspace(0.0, 1.0, n_images):
        dih = (1.0 - t) * trans + t * gauche
        pos, _ = alkane_geometry(n_carbon, dih)
        images.append(pos)
    return np.stack(images), elements


def alkane_cloud(n_carbon: int, n_geom: int, seed: int):
    """Trans chain plus one- and two-gauche defects.

    A fully random torsion word folds a long chain into itself. The
    defect count is the conformational coordinate of an alkane, and the
    0.9 Angstrom rejection is a hard steric overlap, not a kernel cutoff.
    """
    rng = np.random.default_rng(seed)
    n_dih = max(n_carbon - 3, 0)
    images = []
    seen = set()
    elements = None
    guard = 0
    while len(images) < n_geom and guard < n_geom * 80:
        guard += 1
        dih = np.zeros(n_dih)
        if n_dih and guard > 1:
            kdef = 1 if n_dih < 4 else int(rng.integers(1, min(2, n_dih) + 1))
            sites = rng.choice(n_dih, size=kdef, replace=False)
            dih[sites] = rng.choice(
                [2.0 * np.pi / 3.0, -2.0 * np.pi / 3.0], size=kdef
            )
        key = tuple(np.round(dih, 6))
        if key in seen:
            continue
        seen.add(key)
        pos, elements = alkane_geometry(n_carbon, dih)
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        if float(dist.min()) < 0.9:
            continue
        images.append(pos)
    if not images:
        raise RuntimeError(f"C{n_carbon}: no clash-free conformer")
    return np.stack(images), elements


def displace_kernel_length(pos, jac, inv_l2, direction):
    """Cartesian step whose scaled feature change is `direction`.

    direction is a unit vector in the active feature space. A displacement
    of length 1 is the kernel's own e-folding, q = 1.
    """
    scale = np.sqrt(inv_l2)
    A = jac * scale[:, None]
    dx, *_ = np.linalg.lstsq(A, direction, rcond=None)
    return pos + dx.reshape((-1, 3))


def fps_indices(X: np.ndarray, m: int) -> np.ndarray:
    n = X.shape[0]
    m = min(m, n)
    chosen = [0]
    dist = np.full(n, np.inf)
    for _ in range(m - 1):
        diff = X - X[chosen[-1]]
        dist = np.minimum(dist, np.einsum("ij,ij->i", diff, diff))
        dist[chosen] = -1.0
        chosen.append(int(np.argmax(dist)))
    return np.asarray(chosen, dtype=int)


def hausdorff(A: np.ndarray, B: np.ndarray) -> float:
    diff = A[:, None, :] - B[None, :, :]
    dist = np.sqrt(np.maximum(np.einsum("ijk,ijk->ij", diff, diff), 0.0))
    return float(max(dist.min(axis=1).max(), dist.min(axis=0).max()))


def write_csv(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def flat_spec(prefix, spec):
    if spec is None:
        return {
            f"{prefix}_trace": "",
            f"{prefix}_1e-4": "",
            f"{prefix}_1e-8": "",
            f"{prefix}_cond": "",
            f"{prefix}_participation": "",
        }
    return {
        f"{prefix}_trace": spec["trace_rank"],
        f"{prefix}_1e-4": spec["rel_1e-4"],
        f"{prefix}_1e-8": spec["rel_1e-8"],
        f"{prefix}_cond": spec["condition"],
        f"{prefix}_participation": spec["participation"],
    }


def record_sample(rows, *, system, family, kind, n_atoms, n_geom, images, elements,
                  inv_l2, active, with_joint, extra=None):
    phi, jacs, inv_a, _, _ = pack_phi(
        images, elements, inv_l2=inv_l2, active=active, with_jac=with_joint
    )
    # Lengths were computed on the full feature axis; pack_phi slices them.
    scalar, joint, reg, rows_j, pca99, pca_eps = spectrum_row(
        phi, jacs, inv_a, with_joint
    )
    row = {
        "system": system,
        "family": family,
        "kind": kind,
        "n_atoms": n_atoms,
        "n_geom": n_geom,
        "active_features": int(phi.shape[1]),
        "pca99": pca99,
        "pca_eps": pca_eps,
        "joint_rows": n_geom * (1 + 3 * n_atoms),
        "joint_measured": int(joint is not None),
    }
    row.update(flat_spec("scalar", scalar))
    row.update(flat_spec("joint", joint))
    row.update(flat_spec("reg", reg))
    if extra:
        row.update(extra)
    rows.append(row)
    joint_txt = "" if joint is None else (
        f" joint {joint['trace_rank']}/{rows_j}"
        f" 1e-4={joint['rel_1e-4']} reg {reg['trace_rank']} κ={reg['condition']:.3g}"
    )
    print(
        f"  {system:22} {kind:10} n={n_geom:4d} Nat={n_atoms:4d} "
        f"D={phi.shape[1]:5d} pca99={pca99:2d} "
        f"scalar {scalar['trace_rank']:4d}/{n_geom}"
        f" 1e-4={scalar['rel_1e-4']:4d}{joint_txt}",
        flush=True,
    )
    return phi, inv_a, scalar, joint, reg


def reference_pack(images, elements):
    phi, jacs, inv_a, active, inv_full = pack_phi(images, elements, with_jac=False)
    return inv_full, active


def chol_append_time(M, k):
    n = M.shape[0] - k
    leading = np.array(M[:n, :n], order="C")
    t0 = time.perf_counter()
    L = np.linalg.cholesky(leading)
    build = time.perf_counter() - t0
    t1 = time.perf_counter()
    border = M[:n, n:]
    from scipy.linalg import solve_triangular

    X = solve_triangular(L, border, lower=True, check_finite=False)
    schur = M[n:, n:] - X.T @ X
    schur = 0.5 * (schur + schur.T)
    np.linalg.cholesky(schur)
    extend = time.perf_counter() - t1
    return build, extend


def pivoted_factor(A, stop_abs):
    """Greedy pivoted Cholesky. Stops when the largest pivot <= stop_abs."""
    n = A.shape[0]
    G = np.array(A, copy=True, order="C")
    L = np.zeros_like(G)
    order = np.arange(n)
    rank = 0
    for r in range(n):
        tail = np.diag(G)[r:]
        j = r + int(np.argmax(tail))
        if j != r:
            order[[r, j]] = order[[j, r]]
            G[[r, j], :] = G[[j, r], :]
            G[:, [r, j]] = G[:, [j, r]]
            L[[r, j], :r] = L[[j, r], :r]
        pivot = float(G[r, r])
        if not pivot > stop_abs:
            break
        L[r, r] = np.sqrt(pivot)
        if r + 1 < n:
            L[r + 1 :, r] = G[r + 1 :, r] / L[r, r]
            G[r + 1 :, r + 1 :] -= np.outer(L[r + 1 :, r], L[r + 1 :, r])
        rank = r + 1
    perm = np.argsort(order)
    # L is in pivoted order. Map back: A ≈ P L L^T P^T with P[:, order] = I.
    return L[:, :rank], order, rank


def jacobi_parts(K: np.ndarray):
    n = K.shape[0]
    diag = np.maximum(np.diag(K), 0.0)
    scale = np.sqrt(diag)
    inv = np.zeros(n)
    safe = scale > 0.0
    inv[safe] = 1.0 / scale[safe]
    Kt = inv[:, None] * K * inv[None, :]
    return 0.5 * (Kt + Kt.T), eta_of(n)


def lowrank_solve_error(ev_asc: np.ndarray, evec_asc: np.ndarray, eta: float,
                        rank: int, rng) -> float:
    """Woodbury error of keeping `rank` leading eigenpairs of the correlation.

    (K_r + eta I) is the principled system with the bare tail replaced by
    the nugget. The comparison is against (K + eta I).
    """
    order = np.argsort(ev_asc)[::-1]
    ev = np.clip(ev_asc[order], 0.0, None)
    evec = evec_asc[:, order]
    r = min(rank, ev.size)
    coeff = 1.0 / (ev + eta)
    coeff_r = coeff.copy()
    coeff_r[r:] = 1.0 / eta
    rels = []
    probes = [rng.normal(size=ev.size) for _ in range(3)]
    probes.append(evec[:, -1])
    for rhs in probes:
        proj = evec.T @ rhs
        exact = evec @ (coeff * proj)
        approx = evec @ (coeff_r * proj)
        denom = np.linalg.norm(exact)
        rels.append(
            0.0 if denom == 0.0 else float(np.linalg.norm(exact - approx) / denom)
        )
    return max(rels)


def solve_rel(A, B, rhs):
    x = np.linalg.solve(A, rhs)
    y = np.linalg.solve(B, rhs)
    denom = np.linalg.norm(x)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(x - y) / denom)


def run_rank1():
    src = Path(__file__).with_name("rank1_chol.c")
    binary = Path("/tmp/rank1_chol")
    import subprocess

    subprocess.check_call(
        ["gcc", "-O3", "-march=native", "-std=c11", "-o", str(binary), str(src), "-lm"]
    )
    text = subprocess.check_output([str(binary)], text=True)
    rows = []
    for line in text.splitlines()[1:]:
        n, fac, upd, ratio = line.split(",")
        rows.append(
            {
                "n": int(n),
                "unblocked_potrf_s": float(fac),
                "diag_refresh_s": float(upd),
                "refresh_over_potrf": float(ratio),
            }
        )
        print(
            f"  rank1 n={n} potrf={fac}s refresh={upd}s ratio={ratio}",
            flush=True,
        )
    return rows


def plot_all(out: Path, size_rows, band_rows, train_rows, cross_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(rows, kind, ykey):
        systems = []
        for row in rows:
            if row["kind"] == kind and row["system"] not in systems:
                systems.append(row["system"])
        return systems

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for system in series(band_rows, "band", "scalar_trace"):
        xs, ys, js = [], [], []
        for row in band_rows:
            if row["system"] != system or row["kind"] != "band":
                continue
            xs.append(row["n_geom"])
            ys.append(row["scalar_trace"] / row["n_geom"])
        ax.plot(xs, ys, marker="o", label=system)
    ax.axhline(1.0, color="0.5", lw=0.6)
    ax.set_xlabel("images on the reaction path")
    ax.set_ylabel("scalar trace rank / images")
    ax.set_title("Scalar kernel rank tracks the image count")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "scalar_rank_vs_band.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for system in series(band_rows, "band", "joint_trace"):
        xs, y4, y8 = [], [], []
        for row in band_rows:
            if row["system"] != system or row["kind"] != "band":
                continue
            if row["joint_1e-4"] == "" or not row["joint_rows"]:
                continue
            xs.append(row["joint_rows"])
            y4.append(row["joint_1e-4"] / row["joint_rows"])
            y8.append(row["joint_trace"] / row["joint_rows"])
        if xs:
            ax.plot(xs, y4, marker="o", label=f"{system} 1e-4")
            ax.plot(xs, y8, marker="x", ls="--", label=f"{system} trace")
    ax.set_xlabel("joint rows")
    ax.set_ylabel("joint rank / rows")
    ax.set_title("Joint Gram decay does not collapse as the band is refined")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "joint_rank_vs_band.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for kind, marker in (("path", "o"), ("fps", "s"), ("spread", "^"), ("torsion", "D")):
        xs, ys = [], []
        for row in train_rows:
            if row["kind"] != kind or row["scalar_trace"] == "":
                continue
            xs.append(row["n_geom"])
            ys.append(row["scalar_trace"] / row["n_geom"])
        if xs:
            ax.scatter(xs, ys, marker=marker, label=kind, alpha=0.8)
    ax.set_xlabel("training geometries")
    ax.set_ylabel("scalar trace rank / geometries")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Training-set rank stays proportional to the set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "scalar_rank_vs_train.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    atoms, pca, srel, jrel = [], [], [], []
    for row in size_rows:
        if row["kind"] != "size" or row["n_geom"] != 21:
            continue
        atoms.append(row["n_atoms"])
        pca.append(row["pca99"])
        srel.append(row["scalar_trace"] / row["n_geom"])
        if row["joint_1e-4"] != "" and row["joint_rows"]:
            jrel.append((row["n_atoms"], row["joint_1e-4"] / row["joint_rows"]))
    ax.scatter(atoms, pca, label="PCA 99% components", marker="o")
    ax.scatter(atoms, [21 * v for v in srel], label="scalar trace rank", marker="x")
    if jrel:
        ax.scatter(
            [a for a, _ in jrel],
            [v for _, v in jrel],
            label="joint 1e-4 fraction",
            marker="^",
        )
    ax.set_xlabel("atoms")
    ax.set_ylabel("count or fraction")
    ax.set_title("Feature PCA stays small; the kernel rank does not")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rank_vs_atoms.png", dpi=140)
    plt.close(fig)

    if cross_rows:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for method in ("dense", "append", "pivoted_full"):
            xs, ys = [], []
            for row in cross_rows:
                if row["method"] != method:
                    continue
                xs.append(row["n_rows"])
                ys.append(row["seconds"])
            if xs:
                order = np.argsort(xs)
                ax.plot(np.array(xs)[order], np.array(ys)[order], marker="o", label=method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("joint rows")
        ax.set_ylabel("seconds")
        ax.set_title("Factor time against a dense Cholesky")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "crossover_time.png", dpi=140)
        plt.close(fig)


def read_csv(path: Path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric = {
        "n_atoms", "n_geom", "active_features", "pca99", "pca_eps", "joint_rows",
        "joint_measured", "scalar_trace", "scalar_1e-4", "scalar_1e-8",
        "joint_trace", "joint_1e-4", "joint_1e-8", "reg_trace", "reg_1e-4",
        "reg_1e-8", "m", "pca_components",
    }
    for row in rows:
        for key, value in list(row.items()):
            if value == "" or value is None:
                continue
            if key in numeric or key.endswith("_trace") or key.endswith("_1e-4") or key.endswith("_1e-8"):
                try:
                    row[key] = int(value)
                except ValueError:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        pass
            elif key in {"scalar_cond", "joint_cond", "reg_cond", "jaccard", "hausdorff_scaled"}:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def main():
    assert_alkane()
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    fam = families()
    tail = "--tail" in sys.argv
    size_rows = []
    band_rows = []
    train_rows = []
    tt_rows = []
    fps_rows = []
    cross_rows = []
    solve_rows = []
    cached = {}

    if tail:
        size_rows = read_csv(out / "molecule_size.csv")
        band_rows = read_csv(out / "band_length.csv")
        train_rows = read_csv(out / "train_size.csv")
        tt_rows = read_csv(out / "tt_ranks.csv")
        fps_rows = read_csv(out / "fps_subset.csv")
        for name in ("01_hcn", "03_h2co", "16_oxirane", "11_grignard"):
            reactant, saddle, product, elements = load_cell(name)
            images = path_images(reactant, saddle, product, 21)
            inv_full, active = reference_pack(images, elements)
            cached[name] = {
                "reactant": reactant,
                "saddle": saddle,
                "product": product,
                "elements": elements,
                "inv_full": inv_full,
                "active": active,
                "n_atoms": reactant.shape[0],
            }
        print("tail: loaded checkpoint", flush=True)
    if not tail:
        cell_names = sorted(p.name for p in STRUCT.iterdir() if p.is_dir())
        cached = {}
        for name in cell_names:
            reactant, saddle, product, elements = load_cell(name)
            images = path_images(reactant, saddle, product, 21)
            memo = memo_path(reactant, saddle, product, 18)
            if images.shape != memo.shape or not np.allclose(images, memo):
                # The saddle-split construction must match the memo at 21.
                if saddle is not None:
                    raise RuntimeError(f"{name}: 21-image path drifted from the memo")
            inv_full, active = reference_pack(images, elements)
            phi, inv_a, scalar, joint, reg = record_sample(
                size_rows,
                system=name,
                family=fam.get(name, "published"),
                kind="size",
                n_atoms=reactant.shape[0],
                n_geom=21,
                images=images,
                elements=elements,
                inv_l2=inv_full,
                active=active,
                with_joint=True,
            )
            cached[name] = {
                "reactant": reactant,
                "saddle": saddle,
                "product": product,
                "elements": elements,
                "inv_full": inv_full,
                "active": active,
                "n_atoms": reactant.shape[0],
            }
            cuts = [k for k in (1, 2, 4, 8, 16) if k <= phi.shape[1]]
            deep = min(phi.shape[1], max(1, 800 // 21 - 1))
            if deep not in cuts:
                cuts.append(deep)
            deriv = derivative_cut_ranks(phi, inv_a, cuts)
            skips = skip_ranks(phi, inv_a, (1, 2, 4, 8, 16))
            for k, info in deriv.items():
                tt_rows.append(
                    {
                        "system": name,
                        "n_geom": 21,
                        "cut": k,
                        "size": info["size"],
                        "trace_rank": info["trace_rank"],
                        "rel_1e-4": info["rel_1e-4"],
                        "rel_1e-8": info["rel_1e-8"],
                        "skip_trace": skips.get(k, ""),
                    }
                )

        if MEMO_JSON.exists():
            memo = json.loads(MEMO_JSON.read_text())
            by = {row["system"]: row for row in size_rows}
            worst = 0
            for cell in memo["cells"]:
                got = by[cell["cell"]]
                worst = max(
                    worst,
                    abs(got["scalar_trace"] - cell["scalar_trace_rank"]),
                    abs(got["pca99"] - cell["pca99"]),
                )
                if got["joint_trace"] != "":
                    worst = max(worst, abs(got["joint_trace"] - cell["joint_trace_rank"]))
                    worst = max(
                        worst, abs(got["joint_1e-4"] - cell["joint_rel"]["1e-04"])
                    )
            print(f"memo agreement, max absolute rank difference {worst}", flush=True)
            (out / "memo_agreement.txt").write_text(f"max_abs_rank_diff {worst}\n")

        print("band length and training-set sweeps", flush=True)
        for name in REPS:
            data = cached[name]
            for n_geom in BANDS:
                images = path_images(
                    data["reactant"], data["saddle"], data["product"], n_geom
                )
                record_sample(
                    band_rows,
                    system=name,
                    family=fam.get(name, "published"),
                    kind="band",
                    n_atoms=data["n_atoms"],
                    n_geom=n_geom,
                    images=images,
                    elements=data["elements"],
                    inv_l2=data["inv_full"],
                    active=data["active"],
                    with_joint=True,
                )
            fine = path_images(data["reactant"], data["saddle"], data["product"], 128)
            phi_fine, _, inv_a, _, _ = pack_phi(
                fine, data["elements"], inv_l2=data["inv_full"], active=data["active"],
                with_jac=False,
            )
            scaled = phi_fine * np.sqrt(inv_a)
            centered = scaled - scaled.mean(axis=0, keepdims=True)
            # PCA basis of the fine path. 99% energy, memo definition.
            u, sv, vt = np.linalg.svd(centered, full_matrices=False)
            energy = sv ** 2
            frac = np.cumsum(energy) / float(energy.sum())
            k99 = int(np.searchsorted(frac, 0.99) + 1)
            pca_coords = centered @ vt[:k99].T
            for m in TRAIN:
                idx_full = fps_indices(scaled, m)
                idx_pca = fps_indices(pca_coords, m)
                selected_full = set(idx_full.tolist())
                selected_pca = set(idx_pca.tolist())
                union = len(selected_full | selected_pca)
                jaccard = len(selected_full & selected_pca) / union if union else 1.0
                haus = hausdorff(scaled[idx_full], scaled[idx_pca])
                fps_rows.append(
                    {
                        "system": name,
                        "m": m,
                        "pca_components": k99,
                        "jaccard": jaccard,
                        "hausdorff_scaled": haus,
                        "identical": int(jaccard == 1.0),
                    }
                )
                record_sample(
                    train_rows,
                    system=name,
                    family=fam.get(name, "published"),
                    kind="fps",
                    n_atoms=data["n_atoms"],
                    n_geom=m,
                    images=fine[idx_full],
                    elements=data["elements"],
                    inv_l2=data["inv_full"],
                    active=data["active"],
                    with_joint=True,
                    extra={"selector": "full_feature"},
                )
                # Spread: each of m/2 path images plus one kernel-length step
                # along the leading principal feature.
                base = max(m // 2, 1)
                base_idx = np.linspace(0, 127, base, dtype=int)
                direction = vt[0]
                spread = []
                for index in base_idx:
                    spread.append(fine[index])
                    phi_i, jac_i = features_jac(fine[index])
                    jac_a = jac_i[data["active"]]
                    inv_a_step = data["inv_full"][data["active"]]
                    moved = displace_kernel_length(
                        fine[index], jac_a, inv_a_step, direction
                    )
                    # A kernel-length feature step that collapses a bond is not
                    # a geometry the surrogate is asked to condition on.
                    if not np.isfinite(moved).all():
                        continue
                    sep = np.linalg.norm(moved[:, None, :] - moved[None, :, :], axis=2)
                    np.fill_diagonal(sep, np.inf)
                    if float(sep.min()) < 0.4:
                        continue
                    spread.append(moved)
                spread = np.stack(spread[:m])
                record_sample(
                    train_rows,
                    system=name,
                    family=fam.get(name, "published"),
                    kind="spread",
                    n_atoms=data["n_atoms"],
                    n_geom=spread.shape[0],
                    images=spread,
                    elements=data["elements"],
                    inv_l2=data["inv_full"],
                    active=data["active"],
                    with_joint=True,
                    extra={"selector": "kernel_length"},
                )

        print("alkane size extension", flush=True)
        for n_carbon in (8, 16, 32, 64, 86):
            n_atoms = n_carbon + (n_carbon * 2 + 2)  # C_n H_{2n+2}
            images, elements = alkane_path(n_carbon, 21)
            inv_full, active = reference_pack(images, elements)
            name = f"alkane_C{n_carbon}"
            record_sample(
                size_rows,
                system=name,
                family="alkane",
                kind="size",
                n_atoms=n_atoms,
                n_geom=21,
                images=images,
                elements=elements,
                inv_l2=inv_full,
                active=active,
                with_joint=True,
            )
            for n_geom in (21, 64, 128):
                if n_geom == 21:
                    cloud_images = images
                    kind = "path"
                else:
                    cloud_images, elements = alkane_path(n_carbon, n_geom)
                    kind = "path"
                record_sample(
                    train_rows,
                    system=name,
                    family="alkane",
                    kind=kind,
                    n_atoms=n_atoms,
                    n_geom=n_geom,
                    images=cloud_images,
                    elements=elements,
                    inv_l2=inv_full,
                    active=active,
                    with_joint=n_geom <= 21 or n_atoms <= 50,
                )
            cloud, elements = alkane_cloud(n_carbon, 64, seed=20261116)
            record_sample(
                train_rows,
                system=name,
                family="alkane",
                kind="torsion",
                n_atoms=n_atoms,
                n_geom=int(cloud.shape[0]),
                images=cloud,
                elements=elements,
                inv_l2=inv_full,
                active=active,
                with_joint=n_atoms <= 40 and cloud.shape[0] <= 32,
            )

        print("joint spectra past the default row cap", flush=True)
        global SPECTRUM_MAX, FLOP_MAX
        SPECTRUM_MAX = 8192
        FLOP_MAX = 5.0e10
        for name, n_geom in (("16_oxirane", 64), ("16_oxirane", 96), ("11_grignard", 48)):
            data = cached[name]
            images = path_images(data["reactant"], data["saddle"], data["product"], n_geom)
            phi, jacs, inv_a, _, _ = pack_phi(
                images, data["elements"], inv_l2=data["inv_full"],
                active=data["active"], with_jac=True,
            )
            print(f"  large joint {name} n={n_geom} D={phi.shape[1]}", flush=True)
            gram = joint_gram(phi, jacs, inv_a)
            bare_ev = np.linalg.eigvalsh(0.5 * (gram + gram.T))
            Kt, eta = jacobi_parts(gram)
            ev, evec = np.linalg.eigh(Kt)
            scalar_ev = np.linalg.eigvalsh(scalar_kernel(phi, inv_a))
            pca99, pca_eps = feature_pca(phi)
            joint = spec_dict(bare_ev)
            reg = spec_dict(ev)
            scalar = spec_dict(scalar_ev)
            row = {
                "system": name,
                "family": fam.get(name, "published"),
                "kind": "band",
                "n_atoms": data["n_atoms"],
                "n_geom": n_geom,
                "active_features": int(phi.shape[1]),
                "pca99": pca99,
                "pca_eps": pca_eps,
                "joint_rows": int(gram.shape[0]),
                "joint_measured": 1,
            }
            row.update(flat_spec("scalar", scalar))
            row.update(flat_spec("joint", joint))
            row.update(flat_spec("reg", reg))
            band_rows.append(row)
            r = trace_rank(ev)
            err = lowrank_solve_error(
                ev, evec, eta, r, np.random.default_rng(20261116)
            )
            solve_rows.append(
                {
                    "candidate": "woodbury_bare_trace",
                    "system": name,
                    "n_geom": n_geom,
                    "n_rows": int(gram.shape[0]),
                    "bare_trace_rank": r,
                    "joint_trace_rank": joint["trace_rank"],
                    "rank_fraction": r / gram.shape[0],
                    "eta": eta,
                    "solve_rel_max": err,
                    "solve_budget": SOLVE_BUDGET,
                    "within_budget": int(err <= SOLVE_BUDGET),
                    "jacobi_trace": trace_rank(ev),
                    "jacobi_condition": condition(ev),
                }
            )
            print(
                f"  woodbury {name} n={n_geom} bare_rank={r}/{gram.shape[0]} "
                f"rel={err:.3e} budget={SOLVE_BUDGET:.3e}",
                flush=True,
            )
            del gram, Kt

        write_csv(out / "molecule_size.csv", size_rows)
        write_csv(out / "band_length.csv", band_rows)
        write_csv(out / "train_size.csv", train_rows)
        write_csv(out / "tt_ranks.csv", tt_rows)
        write_csv(out / "fps_subset.csv", fps_rows)
        print("checkpoint written", flush=True)

    print("factor crossover on real joint Grams", flush=True)
    from scipy.linalg.lapack import dpstrf

    for name in ("03_h2co", "16_oxirane", "11_grignard"):
        data = cached[name]
        c = 3 * data["n_atoms"]
        for n_geom in (4, 8, 12, 16, 24, 32, 48, 64):
            rows_j = n_geom * (1 + c)
            if rows_j > CHOL_MAX:
                continue
            if n_geom * n_geom * c * c * (data["n_atoms"] * (data["n_atoms"] - 1) // 2) > FLOP_MAX * 4:
                continue
            images = path_images(
                data["reactant"], data["saddle"], data["product"], n_geom
            )
            phi, jacs, inv_a, _, _ = pack_phi(
                images, data["elements"], inv_l2=data["inv_full"],
                active=data["active"], with_jac=True,
            )
            if phi.shape[0] * phi.shape[0] * jacs.shape[2] ** 2 * max(phi.shape[1], 1) > FLOP_MAX * 4:
                print(f"  skip chol {name} n={n_geom} flop budget", flush=True)
                continue
            gram = principled(joint_gram(phi, jacs, inv_a))
            # LAPACK's own pivot threshold, n * eps * max diagonal. Roundoff
            # makes the folded Gram indefinite by about this much; every
            # method below factors this same shifted matrix.
            shift = gram.shape[0] * EPS * float(np.max(np.diag(gram)))
            gram.flat[:: gram.shape[0] + 1] += shift
            nbytes = int(gram.nbytes)
            t0 = time.perf_counter()
            np.linalg.cholesky(gram)
            dense_s = time.perf_counter() - t0
            cross_rows.append(
                {
                    "system": name,
                    "n_geom": n_geom,
                    "n_rows": rows_j,
                    "method": "dense",
                    "seconds": dense_s,
                    "bytes": nbytes,
                    "rank": rows_j,
                }
            )
            k = 1 + c
            if n_geom >= 2 and rows_j - k >= 1:
                _, extend = chol_append_time(gram, k)
                cross_rows.append(
                    {
                        "system": name,
                        "n_geom": n_geom,
                        "n_rows": rows_j,
                        "method": "append",
                        "seconds": extend,
                        "bytes": nbytes,
                        "rank": rows_j,
                        "added_rows": k,
                    }
                )
            if rows_j <= 4000:
                a = np.asfortranarray(gram)
                t1 = time.perf_counter()
                _lu, _piv, rank, info = dpstrf(a, tol=-1.0, lower=1)
                piv_s = time.perf_counter() - t1
                cross_rows.append(
                    {
                        "system": name,
                        "n_geom": n_geom,
                        "n_rows": rows_j,
                        "method": "pivoted_full",
                        "seconds": piv_s,
                        "bytes": nbytes,
                        "rank": int(rank),
                        "info": int(info),
                    }
                )
            print(
                f"  chol {name} rows={rows_j} dense={dense_s:.3f}s",
                flush=True,
            )
            del gram

    print("nugget-refresh solve error and pivoted truncation", flush=True)
    rng = np.random.default_rng(20261116)
    for name in ("01_hcn", "16_oxirane", "11_grignard"):
        data = cached[name]
        c = 3 * data["n_atoms"]
        # One added geometry on top of a 16-image band, the outer-step growth.
        base_n = 16
        images = path_images(
            data["reactant"], data["saddle"], data["product"], base_n + 1
        )
        phi, jacs, inv_a, _, _ = pack_phi(
            images, data["elements"], inv_l2=data["inv_full"],
            active=data["active"], with_jac=True,
        )
        rows_j = phi.shape[0] * (1 + c)
        if not joint_affordable(phi.shape[0], c, phi.shape[1], rows_j):
            print(f"  skip solve {name}", flush=True)
            continue
        K = joint_gram(phi, jacs, inv_a)
        n_new = K.shape[0]
        k = 1 + c
        n_old = n_new - k
        eta_new = eta_of(n_new)
        eta_old = eta_of(n_old)
        diag = np.diag(K).copy()
        full = K.copy()
        full.flat[:: n_new + 1] = diag * (1.0 + eta_new)
        stale = K.copy()
        stale_diag = diag * (1.0 + eta_new)
        stale_diag[:n_old] = diag[:n_old] * (1.0 + eta_old)
        stale.flat[:: n_new + 1] = stale_diag
        rhs = rng.normal(size=(n_new, 3))
        rels = [solve_rel(full, stale, rhs[:, i]) for i in range(3)]
        ev, evec = np.linalg.eigh(full)
        rels.append(solve_rel(full, stale, evec[:, 0]))
        solve_rows.append(
            {
                "candidate": "incremental",
                "system": name,
                "n_rows": n_new,
                "added_rows": k,
                "eta_old": eta_old,
                "eta_new": eta_new,
                "delta_eta": eta_new - eta_old,
                "solve_rel_max": max(rels),
                "solve_budget": SOLVE_BUDGET,
                "within_budget": int(max(rels) <= SOLVE_BUDGET),
                "reg_condition": condition(ev),
            }
        )
        # Pivoted truncation on the Jacobi-scaled matrix, which is the
        # well-scaled system the nugget actually bounds. The stop is
        # LowRankCholesky's: the largest residual pivot <= TRACE_TOL * trace.
        # A second stop at eta itself drops the nugget floor.
        scaled = jacobi_principled(K)
        ev_s, evec_s = np.linalg.eigh(scaled)
        solve_rows[-1]["jacobi_condition"] = condition(ev_s)
        solve_rows[-1]["jacobi_1e-4"] = rel_count(ev_s, 1e-4)
        solve_rows[-1]["jacobi_1e-8"] = rel_count(ev_s, 1e-8)
        solve_rows[-1]["jacobi_trace"] = trace_rank(ev_s)
        t_dense = time.perf_counter()
        np.linalg.cholesky(scaled + np.eye(n_new) * (n_new * EPS))
        dense_s = time.perf_counter() - t_dense
        rhs_s = rng.normal(size=(n_new, 3))
        for label, stop in (
            ("pivoted_trace", TRACE_TOL * float(np.trace(scaled))),
            ("pivoted_eta", eta_new),
        ):
            t0 = time.perf_counter()
            L, order, rank = pivoted_factor(scaled, stop)
            piv_s = time.perf_counter() - t0
            recon = L @ L.T
            approx = np.zeros_like(scaled)
            approx[np.ix_(order[:rank], order[:rank])] = recon
            floor = max(stop, n_new * EPS)
            approx.flat[:: n_new + 1] = np.maximum(np.diag(approx), floor)
            rel_trunc = max(
                solve_rel(scaled, approx, rhs_s[:, i]) for i in range(rhs_s.shape[1])
            )
            rel_trunc = max(rel_trunc, solve_rel(scaled, approx, evec_s[:, 0]))
            solve_rows.append(
                {
                    "candidate": label,
                    "system": name,
                    "n_rows": n_new,
                    "rank": rank,
                    "rank_fraction": rank / n_new,
                    "stop": stop,
                    "pivoted_s": piv_s,
                    "dense_s": dense_s,
                    "solve_rel_max": rel_trunc,
                    "solve_budget": SOLVE_BUDGET,
                    "within_budget": int(rel_trunc <= SOLVE_BUDGET),
                    "faster": int(piv_s < dense_s),
                    "jacobi_condition": condition(ev_s),
                }
            )
            print(
                f"  {label} {name} rank={rank}/{n_new} "
                f"rel={rel_trunc:.3e} piv={piv_s:.3f}s dense={dense_s:.3f}s",
                flush=True,
            )
        print(
            f"  solve {name} rows={n_new} append_rel={max(rels):.3e} "
            f"jacobi_κ={condition(ev_s):.3g} "
            f"jacobi_1e-4={rel_count(ev_s, 1e-4)}/{n_new}",
            flush=True,
        )

    print("unblocked diagonal refresh", flush=True)
    rank1_rows = run_rank1()

    write_csv(out / "molecule_size.csv", size_rows)
    write_csv(out / "band_length.csv", band_rows)
    write_csv(out / "train_size.csv", train_rows)
    write_csv(out / "tt_ranks.csv", tt_rows)
    write_csv(out / "fps_subset.csv", fps_rows)
    write_csv(out / "crossover.csv", cross_rows)
    write_csv(out / "candidates.csv", solve_rows)
    write_csv(out / "rank1_refresh.csv", rank1_rows)
    plot_all(out, size_rows, band_rows, train_rows, cross_rows)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
