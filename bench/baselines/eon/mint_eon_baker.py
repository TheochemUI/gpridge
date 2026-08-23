"""Materialize eOn UMA baseline run directories for the Baker cells.

Two arms per label, both driven by the same AOTI .pt2 packages and
sidecars as the gprn campaign arms (eOn backend = rgpot/uma via
libuma_engine.so):

  eon_ocineb -- nudged_elastic_band with climbing_image_method, endpoints
                from the campaign endpoint set.
  eon_idimer -- saddle_search with the improved dimer (dimer_improved is
                eOn's default), started from the IDPP midpoint image with
                the central-difference IDPP tangent as mode.dat. The
                initialization spends zero oracle calls, mirroring the
                information the NEB arms get for free from --idpp.

Run (inside an env with ase):
  python mint_eon_baker.py --endpoints-dir bench_data/baker/endpoints-irc \
      --out-root results_eon_uma --model-template \
      '/abs/bench_data/uma/uma-s-1p1-omol-<label>.elja.pt2' \
      --engine-path /abs/build-uma-tip/subprojects/rgpot/CppCore/rgpot/UmaPot/libuma_engine.so
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relax_baker_endpoints_uma import BAKER_CHARGE_SPIN, DEFAULT_CHARGE_SPIN

BAKER_LABELS = [
    "01_hcn", "02_hcch", "03_h2co", "04_ch3o", "05_cyclopropyl",
    "06_bicyclobutane", "08_formyloxyethyl", "09_parentdielsalder",
    "10_tetrazine", "11_trans_butadiene", "12_ethane_h2_abstraction",
    "13_hf_abstraction", "14_vinyl_alcohol", "15_hocl", "16_h2po4_anion",
    "17_claisen", "18_silylene_insertion", "19_hnccs", "20_hconh3_cation",
    "21_acrolein_rot", "22_hconhoh", "23_hcn_h2", "24_h2cnh", "25_hcnh2",
]

# Only HCN keeps its historical package name (see materialize_systems.py).
PACKAGE_LABEL = {"01_hcn": "hcn"}


def config_ini(job: str, charge: int, spin: int, model_path: str,
               engine_path: str, images: int, fmax: float,
               max_iterations: int) -> str:
    common = f"""[Main]
job = {job}
[Potential]
potential = rgpot
[RgpotPot]
backend = uma
model_path = {model_path}
task_name = omol
charge = {charge}
multiplicity = {spin}
engine_path = {engine_path}
[Optimizer]
opt_method = lbfgs
max_iterations = {max_iterations}
converged_force = {fmax}
"""
    if job == "nudged_elastic_band":
        return common + f"""[Nudged Elastic Band]
images = {images}
climbing_image_method = true
converged_force = {fmax}
"""
    return common + f"""[Saddle Search]
min_mode_method = dimer
client_displace_type = load
converged_force = {fmax}
"""


BOX_A = 25.0  # gprn's cell-less .con fallback; both drivers share it.


def with_box(atoms):
    """Copy with the 25 A diagonal cell: the endpoint cons omit the
    cell, and eOn's minimum-image interpolation divides by it."""
    out = atoms.copy()
    out.set_cell([BOX_A, BOX_A, BOX_A])
    out.set_pbc(True)
    return out


def idpp_midpoint_and_tangent(reactant, product, nimages: int):
    from ase.mep import idpp_interpolate
    from ase.mep.neb import NEB

    images = [reactant.copy() for _ in range(nimages + 1)] + [product.copy()]
    neb = NEB(images)
    neb.interpolate()
    idpp_interpolate(images, traj=None, log=None, steps=200)
    mid = len(images) // 2
    tangent = images[mid + 1].positions - images[mid - 1].positions
    norm = np.linalg.norm(tangent)
    if norm > 0:
        tangent = tangent / norm
    return images[mid], tangent


def mint(args: argparse.Namespace) -> None:
    from ase.io import read, write

    endpoints = Path(args.endpoints_dir)
    out_root = Path(args.out_root)
    labels = args.labels or BAKER_LABELS
    for label in labels:
        charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
        package = PACKAGE_LABEL.get(label, label)
        model = args.model_template.replace("<label>", package)
        reactant_con = endpoints / label / "reactant.con"
        product_con = endpoints / label / "product.con"
        if not reactant_con.exists() or not product_con.exists():
            raise SystemExit(f"{label}: endpoint con files missing under "
                             f"{endpoints / label}")

        reactant = with_box(read(reactant_con, format="eon"))
        product = with_box(read(product_con, format="eon"))

        ocineb = out_root / label / "eon_ocineb"
        ocineb.mkdir(parents=True, exist_ok=True)
        write(ocineb / "reactant.con", reactant, format="eon")
        write(ocineb / "product.con", product, format="eon")
        (ocineb / "config.ini").write_text(
            config_ini("nudged_elastic_band", charge, spin, model,
                       args.engine_path, args.images, args.converged_force,
                       args.max_iterations))

        idimer = out_root / label / "eon_idimer"
        idimer.mkdir(parents=True, exist_ok=True)
        midpoint, tangent = idpp_midpoint_and_tangent(
            reactant, product, args.images)
        write(idimer / "pos.con", reactant, format="eon")
        write(idimer / "displacement.con", with_box(midpoint), format="eon")
        np.savetxt(idimer / "mode.dat", tangent)
        (idimer / "config.ini").write_text(
            config_ini("saddle_search", charge, spin, model,
                       args.engine_path, args.images, args.converged_force,
                       args.max_iterations))
        print(f"minted {label}: ocineb + idimer (charge={charge} spin={spin})",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoints-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--model-template", required=True,
                    help="AOTI .pt2 path with <label> placeholder")
    ap.add_argument("--engine-path", required=True,
                    help="absolute path to libuma_engine.so")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--images", type=int, default=18)
    ap.add_argument("--converged-force", type=float, default=0.0514221)
    ap.add_argument("--max-iterations", type=int, default=1000)
    mint(ap.parse_args())


if __name__ == "__main__":
    main()
