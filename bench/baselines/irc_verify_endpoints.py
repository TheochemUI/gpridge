#!/usr/bin/env python3
"""Verify a relaxed endpoint against the reaction the saddle actually connects.

Relaxing a pinned endpoint can land in a different minimum, and an RMSD
threshold cannot say whether that matters: 0.3 A is a number someone
picked. The reaction itself can say. Displacing off the reference saddle
along its imaginary mode and relaxing each way gives the two minima that
saddle connects, on this potential. If a relaxed endpoint matches one of
them it is in the right basin whatever its RMSD to the pinned geometry;
if it matches neither, that cell is no longer the Baker reaction.

The verdict is per endpoint and is reported, not applied: replacing a
geometry in a benchmark is a decision for a person.

Usage::

  python irc_verify_endpoints.py \\
      --saddle-dir bench_data/baker/reference_saddles \\
      --relaxed-dir bench_data/baker/endpoints-uma \\
      --out irc_verdicts.json --labels 15_hocl 10_tetrazine 16_h2po4_anion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relax_baker_endpoints_uma import (  # noqa: E402
    BAKER_CHARGE_SPIN,
    DEFAULT_CHARGE_SPIN,
    counting_calculator,
    kabsch_rmsd,
    uma_calculator,
)


def finite_difference_hessian(atoms, delta: float = 0.01) -> np.ndarray:
    """Central-difference Cartesian Hessian, symmetrised.

    Small molecules only; the cost is 6N gradient calls. The symmetry
    average is not cosmetic, an unsymmetric numerical Hessian gives
    complex pairs and there is then no single imaginary mode to follow.
    """
    n = len(atoms) * 3
    pos0 = atoms.get_positions().copy()
    h = np.zeros((n, n))
    for i in range(n):
        a, c = divmod(i, 3)
        for sign in (1, -1):
            pos = pos0.copy()
            pos[a, c] += sign * delta
            atoms.set_positions(pos)
            g = -atoms.get_forces().reshape(-1)
            h[i] += sign * g / (2.0 * delta)
    atoms.set_positions(pos0)
    return 0.5 * (h + h.T)


def imaginary_mode(atoms, delta: float) -> tuple[np.ndarray, float]:
    """Lowest-eigenvalue Cartesian mode and its eigenvalue."""
    h = finite_difference_hessian(atoms, delta)
    vals, vecs = np.linalg.eigh(h)
    return vecs[:, 0].reshape(-1, 3), float(vals[0])


def mass_weighted_mode(atoms, delta: float) -> tuple[np.ndarray, float]:
    """Imaginary mode of the mass-weighted Hessian, in Cartesian units.

    The reaction coordinate is defined in mass-weighted coordinates, so
    the direction to leave the saddle along is the eigenvector of
    H_ij / sqrt(m_i m_j), not of H itself. On a molecule with both heavy
    and light atoms the two point in different directions.
    """
    h = finite_difference_hessian(atoms, delta)
    m = np.repeat(atoms.get_masses(), 3)
    inv = 1.0 / np.sqrt(m)
    h_mw = h * np.outer(inv, inv)
    vals, vecs = np.linalg.eigh(0.5 * (h_mw + h_mw.T))
    # Back to Cartesian displacement: x = M^{-1/2} x_mw.
    mode = vecs[:, 0] * inv
    n = np.linalg.norm(mode)
    return (mode / n).reshape(-1, 3), float(vals[0])


def irc_descend(
    atoms,
    calc,
    fmax: float,
    steps: int,
    dt: float,
    damping: float,
    max_step: float,
    handoff: float,
):
    """Damped-velocity steepest descent in mass-weighted coordinates.

    An unconstrained minimiser started next to a saddle can cross a ridge
    and settle in a minimum the saddle does not connect to. Descending
    with a capped step and velocity that is discarded whenever it stops
    agreeing with the force keeps the walker on the downhill path
    instead, which is what makes the endpoint it reaches meaningful.
    """
    from ase.optimize import LBFGS

    atoms.calc = calc
    m = atoms.get_masses()
    inv_sqrt_m = (1.0 / np.sqrt(m))[:, None]
    v = np.zeros_like(atoms.get_positions())
    travelled = 0.0
    used = 0
    for _ in range(steps):
        f = atoms.get_forces()
        if float(abs(f).max()) <= fmax:
            break
        used += 1
        # Mass-weighted acceleration, so heavy atoms are not dragged by
        # the same displacement as light ones.
        a = f * (inv_sqrt_m**2)
        v = (v + a * dt) * damping
        # Velocity that no longer points downhill is inertia carrying the
        # walker off the path; drop it rather than steer with it.
        if float((v * f).sum()) < 0.0:
            v = np.zeros_like(v)
        step = v * dt
        norm = float(np.linalg.norm(step))
        if norm > max_step:
            step *= max_step / norm
            norm = max_step
        atoms.set_positions(atoms.get_positions() + step)
        travelled += norm
        # The capped step exists to get off the ridge, not to reach the
        # minimum: descending the whole basin at this step size exhausts
        # any sane budget without converging. Once the walker has moved
        # far enough to be committed to one side, an ordinary minimiser
        # finishes the job in the basin the path selected.
        if travelled >= handoff:
            break
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    used += int(opt.get_number_of_steps())
    return atoms, float(abs(atoms.get_forces()).max()), used, travelled


def relax_from(atoms, calc, fmax: float, steps: int):
    from ase.optimize import LBFGS

    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms, float(abs(atoms.get_forces()).max()), int(opt.get_number_of_steps())


def _con_io():
    import importlib

    here = Path(__file__).resolve()
    for parent in here.parents:
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = str(nested.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            break
    else:
        raise ImportError("scripts/con_io.py was not found")
    return importlib.import_module("con_io")


def verify_one(
    label: str,
    saddle: Path,
    relaxed_dir: Path,
    model: str,
    task: str,
    fmax: float,
    steps: int,
    push: float,
    delta: float,
    method: str,
    dt: float,
    damping: float,
    max_step: float,
    handoff: float,
    write_dir: Path | None,
) -> dict:
    io = _con_io()
    charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
    ts = io.read_structure(saddle)
    ts.info.update({"charge": charge, "spin": spin})
    base = uma_calculator(model, task)
    calc = counting_calculator(base)
    ts.calc = calc

    if method == "dvv":
        mode, eig = mass_weighted_mode(ts, delta)
    else:
        mode, eig = imaginary_mode(ts, delta)
    # A saddle has one negative eigenvalue. Without it there is no
    # reaction coordinate to follow and the cell cannot be verified this
    # way, which is a result rather than an error.
    if eig >= 0.0:
        return {
            "label": label,
            "charge": charge,
            "spin": spin,
            "lowest_eigenvalue": eig,
            "verdict": "reference geometry is not a saddle on this potential",
            "calls": int(calc.n_calls),
        }

    pos0 = ts.get_positions().copy()
    ends = {}
    for name, sign in (("forward", 1.0), ("reverse", -1.0)):
        walker = ts.copy()
        walker.info.update({"charge": charge, "spin": spin})
        walker.set_positions(pos0 + sign * push * mode)
        if method == "dvv":
            walker, got_fmax, iters, travelled = irc_descend(
                walker, calc, fmax, steps, dt, damping, max_step, handoff
            )
        else:
            walker, got_fmax, iters = relax_from(walker, calc, fmax, steps)
            travelled = float("nan")
        if write_dir is not None:
            d = write_dir / label
            d.mkdir(parents=True, exist_ok=True)
            io.write_atoms(d / f"irc_{name}.con", walker)
        ends[name] = {
            "positions": walker.get_positions(),
            "fmax": got_fmax,
            "iterations": iters,
            "travelled": travelled,
            "energy_eV": float(walker.get_potential_energy()),
        }

    out = {
        "label": label,
        "charge": charge,
        "spin": spin,
        "lowest_eigenvalue": eig,
        "push_A": push,
        "method": method,
        "calls": int(calc.n_calls),
        "endpoints": {},
    }
    for which in ("reactant", "product"):
        rel = relaxed_dir / label / f"{which}.con"
        if not rel.is_file():
            out["endpoints"][which] = {"error": "relaxed geometry missing"}
            continue
        stored = {
            path.name: frame
            for path, frame in io.select_endpoint_frames(relaxed_dir / label)
        }
        if f"{which}.con" not in stored:
            out["endpoints"][which] = {"error": "relaxed geometry missing"}
            continue
        got = np.asarray(stored[f"{which}.con"].xyz)
        d = {k: kabsch_rmsd(ends[k]["positions"], got) for k in ends}
        nearest = min(d, key=d.get)
        out["endpoints"][which] = {
            "rmsd_to_forward_A": d["forward"],
            "rmsd_to_reverse_A": d["reverse"],
            "nearest_irc_end": nearest,
            "rmsd_A": d[nearest],
        }
    for k, v in ends.items():
        out.setdefault("irc_ends", {})[k] = {
            "fmax": v["fmax"],
            "iterations": v["iterations"],
            "path_travelled_A": v["travelled"],
            "converged": bool(v["fmax"] <= fmax),
            "energy_eV": v["energy_eV"],
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saddle-dir", type=Path, required=True)
    ap.add_argument("--relaxed-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    ap.add_argument("--fmax", type=float, default=0.0514221)
    ap.add_argument("--steps", type=int, default=2000)
    # Far enough off the ridge to commit to one side, short enough not to
    # skip past the adjacent minimum.
    ap.add_argument("--push", type=float, default=0.15)
    ap.add_argument("--fd-delta", type=float, default=0.01)
    # "kick" is a displacement plus an unconstrained minimisation, which
    # can cross a ridge into a minimum the saddle does not connect to.
    # "dvv" descends in mass-weighted coordinates with a capped step and
    # is the one whose endpoint means what it says.
    ap.add_argument("--method", choices=("dvv", "kick"), default="dvv")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--max-step", type=float, default=0.05)
    # Path length to follow before handing over. Long enough to be
    # committed to one side of the ridge, short enough that the descent
    # does not have to reach the minimum on capped steps.
    ap.add_argument("--handoff", type=float, default=0.6)
    ap.add_argument(
        "--write-geoms",
        type=Path,
        default=None,
        help="Directory to write irc_{forward,reverse}.con into.",
    )
    args = ap.parse_args(argv)

    results = []
    for label in args.labels:
        saddle = None
        for ext in (".xyz", ".con"):
            cand = args.saddle_dir / f"{label}{ext}"
            if cand.is_file():
                saddle = cand
                break
        if saddle is None:
            results.append({"label": label, "error": "no reference saddle"})
            continue
        print(f"=== {label} from {saddle.name}", flush=True)
        try:
            rec = verify_one(
                label,
                saddle,
                args.relaxed_dir,
                args.model,
                args.task,
                args.fmax,
                args.steps,
                args.push,
                args.fd_delta,
                args.method,
                args.dt,
                args.damping,
                args.max_step,
                args.handoff,
                args.write_geoms,
            )
        except Exception as exc:
            results.append({"label": label, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {label}: {exc}", file=sys.stderr, flush=True)
            continue
        results.append(rec)
        for which, e in rec.get("endpoints", {}).items():
            if "rmsd_A" in e:
                print(
                    f"    {which:9s} nearest={e['nearest_irc_end']:8s} "
                    f"rmsd={e['rmsd_A']:.3f} A "
                    f"(fwd {e['rmsd_to_forward_A']:.3f} / "
                    f"rev {e['rmsd_to_reverse_A']:.3f})",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
