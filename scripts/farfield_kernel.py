# /// script
# requires-python = ">=3.10"
# dependencies = ["ase", "minimage>=0.3.0", "numpy"]
# ///
"""Far-field inverse-distance kernel: fixed hop, bounds, cost, gradients.

The hopping atom moves by the minimum-image vector from its site to the
vacancy. A Cartesian product minus reactant on a supercell is a
translation by almost the box length, and the dipole is then applied to
that long step while the exact sum still uses the minimum image.

The gradient error is defined only where the weighted pair distances
have a unique minimum image.
"""

import time

import numpy as np
from ase.build import bulk
from minimage import Cell

A = 5.431


def mic(d, box):
    return box.wrap_many(np.atleast_2d(d)).reshape(d.shape)


def supercell(n):
    atoms = bulk("Si", "diamond", a=A, cubic=True).repeat((n, n, n))
    return atoms.get_positions(), atoms.cell


def tensor_from_vectors(r):
    d2 = np.einsum("fa,fa->f", r, r)
    d6 = d2**3
    return np.einsum("fa,fb->ab", r, r / d6[:, None])


def tensor_mic(c, points, box):
    return tensor_from_vectors(mic(c - points, box))


def images_about(centre, points, box):
    return centre - mic(centre - points, box)


def dipole_relative_bound(delta_norm, radius):
    """|t/d - 1| <= 1/(1-alpha^2)^2 - 1 for every far source.

    t = (1/|r+u| - 1/|r-u|)^2 and d = (delta . r / r^3)^2, with
    u = delta/2 and alpha = |u| / |r|. The identity
    |1/ra - 1/rb| = 2 |r . delta| / ((ra+rb) ra rb) is largest when u
    is parallel to r, where ra = r(1+alpha) and rb = r(1-alpha), so
    t/d = 1/(1-alpha^2)^2. Every other angle is smaller.
    """
    alpha = delta_norm / (2.0 * radius)
    if alpha >= 1.0:
        return np.inf
    ratio = 1.0 / (1.0 - alpha * alpha) ** 2
    return ratio - 1.0


def mean_value_M_bound(delta_norm, shift, radius):
    """|delta^T (M(c) - M(c0)) delta| per source, before the 1/s^5 sum.

    |d/dc_k (r_i r_j / r^6)| <= 8 / s^5. Summing the three components
    and |e^T A e| <= 3 |e|^2 max |A_ij| produces 24 sqrt(3) |delta|^2
    |c-c0| / s^5. Sources stay at least radius - |c-c0| from c.
    """
    gap = radius - shift
    if gap <= 0.0:
        return np.inf
    return 24.0 * np.sqrt(3.0) * delta_norm**2 * shift / gap**5


def pair_terms(a, b, frozen, box):
    da = mic(a - frozen, box)
    db = mic(b - frozen, box)
    ra = np.linalg.norm(da, axis=1)
    rb = np.linalg.norm(db, axis=1)
    return (1.0 / ra - 1.0 / rb) ** 2


def main():
    sizes = [3, 4, 6, 8, 11]
    print("hop_fix nn_distance", 0.25 * np.sqrt(3.0) * A)
    for n in sizes:
        pos, cell = supercell(n)
        box = Cell.from_ase(cell.array)
        side_length = cell.lengths()[0]
        vacancy = 0
        dist = np.linalg.norm(mic(pos - pos[vacancy], box), axis=1)
        shell = np.argsort(dist)[1:5]
        hopper = int(shell[0])
        keep = np.delete(np.arange(len(pos)), vacancy)
        lattice = pos[keep]
        index = {int(old): new for new, old in enumerate(keep)}
        moving = np.array([index[int(s)] for s in shell])
        frozen_index = np.setdiff1d(np.arange(len(lattice)), moving)
        reactant = lattice.copy()
        hop = mic(pos[vacancy] - pos[hopper], box)
        product = lattice.copy()
        product[index[hopper]] = pos[hopper] + hop
        images = [reactant + t * (product - reactant) for t in np.linspace(0.0, 1.0, 7)]
        delta_ends = np.linalg.norm(hop)
        print(
            f"\nN={len(lattice)} box={side_length:.3f} hop={delta_ends:.6f} "
            f"moving={len(moving)} frozen={len(frozen_index)}"
        )
        # Largest step on the path sets the dipole bound.
        radius = 6.0
        while (
            dipole_relative_bound(delta_ends, radius) > 1.0e-2
            and radius < side_length / 2
        ):
            radius += 1.0
        print(
            f"R={radius:.1f} dipole_bound={dipole_relative_bound(delta_ends, radius):.3e}"
        )
        for label, left, right in (("2-3", 2, 3), ("0-6", 0, 6)):
            x, y = images[left], images[right]
            exact = 0.0
            split = 0.0
            far_exact = 0.0
            far_dipole = 0.0
            grad_exact = np.zeros(3)
            grad_far = np.zeros(3)
            gradient_defined = True
            t0 = time.perf_counter()
            for i in moving:
                terms = pair_terms(x[i], y[i], x[frozen_index], box)
                exact += terms.sum()
                delta = x[i] - y[i]
                if np.linalg.norm(delta) == 0.0:
                    continue
                c = 0.5 * (x[i] + y[i])
                rc = mic(c - x[frozen_index], box)
                dist_c = np.linalg.norm(rc, axis=1)
                near = dist_c < radius
                split += terms[near].sum()
                far_exact += terms[~near].sum()
                r_far = rc[~near]
                M = tensor_from_vectors(r_far)
                dipole = float(delta @ M @ delta)
                split += dipole
                far_dipole += dipole
                # Gradient of S = sum (u-u')^2 for this moving atom.
                rx = mic(x[i] - x[frozen_index], box)
                rx_norm = np.linalg.norm(rx, axis=1)
                du = 1.0 / rx_norm
                dv = 1.0 / np.linalg.norm(mic(y[i] - y[frozen_index], box), axis=1)
                diff = du - dv
                image_ties = np.isclose(
                    np.abs(rx),
                    side_length / 2,
                    rtol=0,
                    atol=4 * np.spacing(side_length),
                ).any(axis=1)
                if np.any(image_ties & (diff != 0)):
                    gradient_defined = False
                    continue
                J = -rx / rx_norm[:, None] ** 3
                grad_exact += 2.0 * diff @ J
                # Far rows: Delta u ~ -delta . r / r^3, J ~ (f - x) / r^3.
                delta_u = -(r_far @ delta) / np.linalg.norm(r_far, axis=1) ** 3
                grad_far += 2.0 * delta_u @ J[~near]
                grad_exact_near = 2.0 * diff[near] @ J[near]
                grad_far += grad_exact_near
            t1 = time.perf_counter()
            # Fast path: near sum plus M expanded at the reactant site.
            t2 = time.perf_counter()
            fast = 0.0
            moment = 0.0
            for i in moving:
                delta = x[i] - y[i]
                if np.linalg.norm(delta) == 0.0:
                    continue
                c0 = reactant[i]
                c = 0.5 * (x[i] + y[i])
                r0 = mic(c0 - x[frozen_index], box)
                d0 = np.linalg.norm(r0, axis=1)
                near = d0 < radius
                terms = pair_terms(x[i], y[i], x[frozen_index][near], box)
                fast += terms.sum()
                sources = images_about(c0, x[frozen_index][~near], box)
                M0 = tensor_from_vectors(c0 - sources)
                fast += float(delta @ M0 @ delta)
                s = np.linalg.norm(c0 - sources, axis=1)
                moment += np.sum(s**-5)
            t3 = time.perf_counter()
            shift = 0.5 * delta_ends if label == "0-6" else delta_ends / 6.0
            m_bound = mean_value_M_bound(
                delta_ends if label == "0-6" else delta_ends / 6.0, shift, radius
            )
            m_bound *= moment
            step = float(np.max(np.linalg.norm(x[moving] - y[moving], axis=1)))
            rel = abs(split - exact) / exact
            rel_far = abs(far_dipole - far_exact) / max(far_exact, 1e-300)
            rel_fast = abs(fast - exact) / exact
            grel = "undefined at image tie"
            if gradient_defined:
                gradient_error = np.linalg.norm(grad_far - grad_exact)
                grel = f"{gradient_error / np.linalg.norm(grad_exact):.3e}"
            print(
                f"  {label} S={exact:.6e} micM_rel={rel:.3e} "
                f"far_rel={rel_far:.3e} bound={dipole_relative_bound(step, radius):.3e} "
                f"fixedM_rel={rel_fast:.3e} grad_rel={grel} "
                f"M0_bound={m_bound:.3e} exact_s={t1 - t0:.3e} fast_s={t3 - t2:.3e}"
            )


if __name__ == "__main__":
    main()
