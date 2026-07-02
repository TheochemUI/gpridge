# SPDX-License-Identifier: MIT
"""FireWorks Firetasks for Baker GP-OCI-OIE-NEB (RunGuide production flags).

https://materialsproject.github.io/fireworks/
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from fireworks import FiretaskBase, FWAction, explicit_serialize


BAKER_LABELS = [
    "01_hcn",
    "02_hcch",
    "03_h2co",
    "04_ch3o",
    "05_cyclopropyl",
    "06_bicyclobutane",
    "08_formyloxyethyl",
    "09_parentdielsalder",
    "10_tetrazine",
    "11_trans_butadiene",
    "12_ethane_h2_abstraction",
    "13_hf_abstraction",
    "14_vinyl_alcohol",
    "15_hocl",
    "16_h2po4_anion",
    "17_claisen",
    "18_silylene_insertion",
    "19_hnccs",
    "20_hconh3_cation",
    "21_acrolein_rot",
    "22_hconhoh",
    "23_hcn_h2",
    "24_h2cnh",
    "25_hcnh2",
]


def _env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if not val:
        raise RuntimeError(f"missing required env {name}")
    return val


def run_guide_argv(
    *,
    gprn: Path,
    reactant: Path,
    product: Path,
    model: Path,
    device: str = "cuda",
    nimages: int = 18,
    np: int = 1,
) -> list[str]:
    """Canonical RunGuide production argv (nimages=18, GPU metatomic)."""
    cmd = [
        str(gprn),
        "--reactant",
        str(reactant),
        "--product",
        str(product),
        "--nimages",
        str(nimages),
        "--converged-force",
        "0.0514221",
        "--max-iterations",
        "1000",
        "--climbing-image",
        "true",
        "--idpp",
        "true",
        "--sidpp",
        "true",
        "--sidpp-geodesic",
        "true",
        "--geometric-spring",
        "false",
        "--use-mmf",
        "true",
        "--potential",
        "metatomic",
        "--model",
        str(model),
        "--device",
        device,
        "--spring-constant",
        "9.72",
        "--spring-constant-min",
        "0.972",
        "--uncertainty-mode",
        "map",
        "--hyperparameter-mode",
        "scg",
        "--hyperparameter-objective",
        "loo",
        "--gp-hssvd",
        "true",
        "--gp-no-output-norm",
        "true",
        # RunGuide production table uses 0.5. Terra without this flag (CLI
        # default 0.0) correlated with 01_hcn multi-minute exit=drift thrash
        # (bar~9–21 eV). Prefer RunGuide; 15/19 may still fail force cert.
        "--inner-unc-relative",
        "0.5",
        "--endpoint-assign",
        "false",
        "--ls-prior",
        "true",
        # Priority-cascade acquisition (Terra Baker 17/09 class OK). Explicit
        # Optuna TPE on the same universal argv correlated with wrong high
        # ridges on 17 (~2.7–3.0 vs PET-MAD 1.30) despite TPE being the CLI
        # default in main_neb — keep FW on the cascade that matches the
        # classical-ridge 24-cell reference trajectory.
        "--acquisition",
        "priorityCascade",
    ]
    if np > 1:
        # Prefer 1×N ScaLAPACK grid so band reductions match np=1 panel order.
        cmd = ["mpirun", "-np", str(np), *cmd, "--scalapack-nprow", "1"]
    return cmd


def parse_gprn_log(text: str) -> dict[str, Any]:
    conv_m = re.findall(r"Converged:\s*(yes|no)", text)
    bar_m = re.findall(r"Barrier energy \(eV\):\s*([-\d.eE+]+)", text)
    orc_m = re.findall(r"Oracle calls \(to convergence\):\s*(\d+)", text)
    return {
        "conv": conv_m[-1] if conv_m else "TO",
        "bar": float(bar_m[-1]) if bar_m else None,
        "oracle": int(orc_m[-1]) if orc_m else None,
    }


@explicit_serialize
class GprnBakerNebTask(FiretaskBase):
    """Run one Baker cell with gprn under RunGuide flags; write summary JSON."""

    _fw_name = "GprnBakerNebTask"
    required_params = ["label", "pass_id"]
    optional_params = ["device", "nimages", "np", "wall_seconds"]

    def run_task(self, fw_spec: dict) -> FWAction:
        label: str = self["label"]
        pass_id: str = self["pass_id"]
        device = self.get("device", "cuda")
        nimages = int(self.get("nimages", 18))
        np_ranks = int(self.get("np", 1))
        wall = int(self.get("wall_seconds", 3600))

        fw_env = dict(fw_spec.get("_fw_env") or {})
        # Fallbacks when FWorker.env was not injected (manual rlaunch tests).
        home = Path.home()
        root = Path(
            fw_env.get("GPR_OPTIM_ROOT")
            or os.environ.get("GPR_OPTIM_ROOT")
            or (home / "Git/Github/TheochemUI/gpr_optim")
        )
        fixtures = Path(
            fw_env.get("BAKER_FIXTURES")
            or os.environ.get("BAKER_FIXTURES")
            or (home / "Git/Github/TheochemUI/baker_neb_fixtures")
        )
        model = Path(
            fw_env.get("PETMAD_MODEL")
            or os.environ.get("PETMAD_MODEL")
            or (root / "bench_data/petmad/pet-mad-s-v1.5.0.pt")
        )
        gprn = Path(
            fw_env.get("GPRN_BIN")
            or os.environ.get("GPRN_BIN")
            or (root / "build-terra-gpu/gprn")
        )

        launch_root = Path(
            os.environ.get("FW_LAUNCH_DIR", str(Path.home() / "fw_data" / "launches"))
        )
        work = launch_root / f"{pass_id}_{label}"
        work.mkdir(parents=True, exist_ok=True)
        log_path = work / "run.log"
        summary_path = work / "summary.json"

        reactant = fixtures / label / "reactant.con"
        product = fixtures / label / "product.con"
        for p in (gprn, reactant, product, model):
            if not p.exists():
                raise FileNotFoundError(p)

        argv = run_guide_argv(
            gprn=gprn,
            reactant=reactant,
            product=product,
            model=model,
            device=device,
            nimages=nimages,
            np=np_ranks,
        )
        env = os.environ.copy()
        for k, v in fw_env.items():
            env[str(k)] = str(v)
        # Runtime for Terra-native gprn + metatomic torch (CUDA when present).
        pixi_lib = root / ".pixi/envs/scalapack/lib"
        gpu_lib = root / ".pixi/envs/gpu-scalapack/lib"
        ld_parts = [
            str(gprn.parent),
            str(gprn.parent / "subprojects/rgpot/CppCore/rgpot/MetatomicPot"),
            str(gprn.parent / "subprojects/rgpot/CppCore/rgpot/CuH2"),
            str(gprn.parent / "subprojects/rgpot/CppCore/rgpot/LennardJones"),
            str(root / "subprojects/ira/lib"),
            str(pixi_lib),
            str(gpu_lib),
        ]
        for sp in sorted((root / ".pixi/envs").glob("*/lib/python3.*/site-packages")):
            for sub in ("torch/lib", "metatensor/lib", "vesin/lib"):
                ld_parts.append(str(sp / sub))
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts + ([prev_ld] if prev_ld else []))
        env.setdefault("CUDA_VISIBLE_DEVICES", fw_env.get("CUDA_VISIBLE_DEVICES", "0"))
        # Single-thread host BLAS/OMP for trajectory determinism (torch already
        # prefers 1 in production narrative); multi-thread OMP correlated with
        # intermittent Baker 01 drift thrash on Terra GPU.
        env["OMP_NUM_THREADS"] = fw_env.get("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("MKL_DYNAMIC", "FALSE")
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        env.setdefault("NVIDIA_TF32_OVERRIDE", "0")
        env.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
        # Avoid OpenMPI smcuda shared-memory bus errors on single-rank gprn.
        env.setdefault("OMPI_MCA_btl", "tcp,self")
        env.setdefault("OMPI_MCA_pml", "ob1")
        timeout_bin = "/usr/bin/timeout"
        if not Path(timeout_bin).is_file():
            timeout_bin = "timeout"
        t0 = time.time()
        with log_path.open("w", encoding="utf-8", errors="replace") as logf:
            logf.write("CMD: " + " ".join(argv) + "\n")
            logf.write("LD_LIBRARY_PATH=" + env["LD_LIBRARY_PATH"][:500] + "\n")
            logf.flush()
            proc = subprocess.run(
                [timeout_bin, str(wall), *argv],
                cwd=work,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                check=False,
            )
        wall_s = int(time.time() - t0)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_gprn_log(text)
        if proc.returncode == 124 and parsed["conv"] == "TO":
            parsed["conv"] = "TO"
        summary = {
            "label": label,
            "pass_id": pass_id,
            "conv": parsed["conv"],
            "bar": parsed["bar"],
            "oracle": parsed["oracle"],
            "wall": wall_s,
            "np": np_ranks,
            "device": device,
            "nimages": nimages,
            "returncode": proc.returncode,
            "work": str(work),
            "argv": argv,
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        line = (
            f"{label:28s} conv={summary['conv']:4s} "
            f"bar={summary['bar'] if summary['bar'] is not None else '?':12} "
            f"oracle={summary['oracle'] if summary['oracle'] is not None else '?':4} "
            f"wall={wall_s}s np={np_ranks} device={device}\n"
        )
        (work / "summary.txt").write_text(line, encoding="utf-8")
        return FWAction(stored_data=summary)


def build_baker_firework(label: str, pass_id: str, **kwargs: Any):
    from fireworks import Firework

    return Firework(
        GprnBakerNebTask(label=label, pass_id=pass_id, **kwargs),
        name=f"baker_{pass_id}_{label}",
        spec={"_category": "baker_gpu"},
    )


def build_baker24_workflow(pass_id: str = "pass1", **kwargs: Any):
    from fireworks import Workflow

    fws = [build_baker_firework(lab, pass_id, **kwargs) for lab in BAKER_LABELS]
    return Workflow(fws, name=f"baker24_gpocione_{pass_id}")
