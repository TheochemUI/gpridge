# SPDX-License-Identifier: MIT
"""FireWorks Firetasks for Baker GP-OCI-OIE-NEB (RunGuide production flags).

https://materialsproject.github.io/fireworks/
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fireworks import FiretaskBase, FWAction, explicit_serialize


def _iostream_float():
    path = Path(__file__).resolve().parents[3] / "tools" / "iostream_float.py"
    spec = importlib.util.spec_from_file_location("iostream_float", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FLOAT = _iostream_float()
IOSTREAM_FLOAT = _FLOAT.IOSTREAM_FLOAT
finite_or_missing = _FLOAT.finite_or_missing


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

METATOMIC_SO3_POLICIES = ("raw", "adaptive", "always")
BAKER_ACQUISITIONS = (
    "priorityCascade",
    "tpe",
    "psbax",
    "ucb",
    "imspe",
    "ei",
    "max_variance",
    "thompson",
)

BAKER_INPUT_CONTRACT = Path("bench_data/baker/manifest.json")

ALGORITHM_PATHS = (
    "backend",
    "gpr",
    "main_neb.cpp",
    "managers",
    "meson.build",
    "schema",
    "subprojects/rgpot.wrap",
)


def validate_run_id(value: str) -> str:
    """Return a filesystem-safe campaign identifier."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is None:
        raise ValueError(
            "run ID must start with an ASCII letter or digit and contain only "
            "letters, digits, '.', '_', or '-'"
        )
    return value


def parse_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"expected a boolean value, got {value!r}")


def select_baker_labels(labels: list[str] | None) -> list[str]:
    if labels is None:
        return list(BAKER_LABELS)
    unknown = [label for label in labels if label not in BAKER_LABELS]
    if unknown:
        raise ValueError(f"unknown Baker labels: {', '.join(unknown)}")
    if len(set(labels)) != len(labels):
        raise ValueError("Baker labels must be unique within a campaign")
    return list(labels)


def _git_revision(repo: Path, paths: tuple[str, ...] = ()) -> str | None:
    command = ["git", "-C", str(repo)]
    if paths:
        command.extend(["rev-list", "-1", "HEAD", "--", *paths])
    else:
        command.extend(["rev-parse", "HEAD"])
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and revision else None


def _tracked_tree_clean(repo: Path) -> bool | None:
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "status",
                "--porcelain=v1",
                "--untracked-files=no",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return not result.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_baker_fixtures(root: Path, fw_env: dict[str, Any]) -> Path:
    """Resolve the endpoint set, preferring an explicit campaign override."""
    return Path(
        fw_env.get("BAKER_FIXTURES")
        or os.environ.get("BAKER_FIXTURES")
        or (root / "bench_data/baker/endpoints")
    )


def resolve_petmad_model(root: Path, fw_env: dict[str, Any]) -> Path:
    """Resolve the PET-MAD model associated with the Baker barrier table."""
    return Path(
        fw_env.get("PETMAD_MODEL")
        or os.environ.get("PETMAD_MODEL")
        or (root / "bench_data/petmad/pet-mad-v1.1.0.pt")
    )


def collect_input_provenance(
    reactant: Path, product: Path, model: Path
) -> dict[str, dict[str, int | str]]:
    """Hash the coordinates and PES model that define a campaign cell."""
    artifacts: dict[str, dict[str, int | str]] = {}
    for name, path in (
        ("reactant", reactant),
        ("product", product),
        ("model", model),
    ):
        resolved = path.resolve()
        artifacts[name] = {
            "path": str(resolved),
            "sha256": _sha256(resolved),
            "size": resolved.stat().st_size,
        }
    return artifacts


def load_baker_input_contract(root: Path) -> dict[str, Any]:
    """Load and structurally validate the Baker archive input manifest."""
    manifest_path = root / BAKER_INPUT_CONTRACT
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2:
        raise ValueError(f"unsupported Baker input contract schema in {manifest_path}")
    if manifest.get("labels") != BAKER_LABELS:
        raise ValueError("Baker input contract labels do not match the campaign")
    systems = manifest.get("systems")
    if not isinstance(systems, dict) or list(systems) != BAKER_LABELS:
        raise ValueError("Baker input contract systems do not match the campaign")
    source = manifest.get("source")
    if not isinstance(source, dict) or source.get("authority") != (
        "materials_cloud_archive"
    ):
        raise ValueError("Baker input contract has no archive authority")
    return manifest


def validate_baker_input_contract(
    root: Path,
    label: str,
    reactant: Path,
    product: Path,
    model: Path,
) -> dict[str, Any]:
    """Validate one campaign cell against the archived Baker inputs."""
    manifest_path = root / BAKER_INPUT_CONTRACT
    manifest = load_baker_input_contract(root)
    if label not in manifest["systems"]:
        raise ValueError(f"unknown Baker label in input contract: {label}")

    artifacts = collect_input_provenance(reactant, product, model)
    expected = {
        "reactant": manifest["systems"][label]["reactant"],
        "product": manifest["systems"][label]["product"],
        "model": manifest["model"],
    }
    for name, actual in artifacts.items():
        record = expected[name]
        if actual["sha256"] != record["sha256"] or actual["size"] != record["size"]:
            raise ValueError(
                f"{name} does not match the Baker input contract for {label}: "
                f"expected SHA-256 {record['sha256']} and size "
                f"{record['size']}, got SHA-256 {actual['sha256']} and size "
                f"{actual['size']}"
            )

    source = manifest["source"]
    archive = source["archive"]
    manifest_stat = manifest_path.stat()
    return {
        "manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": _sha256(manifest_path),
            "size": manifest_stat.st_size,
        },
        "archive": {
            "record_id": source["record_id"],
            "archive_id": source["archive_id"],
            "doi": source["doi"],
            "filename": archive["filename"],
            "md5": archive["md5"],
            "size": archive["size"],
        },
        "members": {
            name: record["archive_member"] for name, record in expected.items()
        },
        "artifacts": artifacts,
    }


def _runtime_artifacts(root: Path, gprn: Path) -> dict[str, dict[str, int | str]]:
    build = gprn.parent
    candidates = {
        gprn.name: gprn,
        "libgpr_optim.so": build / "libgpr_optim.so",
        "libcapnp_fileloader.so": build / "libcapnp_fileloader.so",
        "schema/libparam_capnp.so": build / "schema/libparam_capnp.so",
        "rgpot/MetatomicPot/libmetatomicpot.so": build
        / "subprojects/rgpot/CppCore/rgpot/MetatomicPot/libmetatomicpot.so",
        "rgpot/CuH2/libcuh2.so": build
        / "subprojects/rgpot/CppCore/rgpot/CuH2/libcuh2.so",
        "rgpot/LennardJones/liblennard_jones.so": build
        / "subprojects/rgpot/CppCore/rgpot/LennardJones/liblennard_jones.so",
        "subprojects/ira/lib/libira.so": root / "subprojects/ira/lib/libira.so",
        "subprojects/ira_stripped/libira.so": build
        / "subprojects/ira_stripped/libira.so",
    }
    artifacts: dict[str, dict[str, int | str]] = {}
    for name, path in candidates.items():
        if not path.is_file():
            continue
        stat = path.stat()
        artifacts[name] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return artifacts


def collect_run_provenance(root: Path, gprn: Path) -> dict[str, Any]:
    """Identify the source tree, algorithm revision, and executable artifact."""
    root = root.resolve()
    gprn = gprn.resolve()
    rgpot = root / "subprojects/rgpot"
    stat = gprn.stat()
    runtime_artifacts = _runtime_artifacts(root, gprn)
    runtime_manifest = json.dumps(
        runtime_artifacts, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "source_root": str(root),
        "source_sha": _git_revision(root),
        "algorithm_sha": _git_revision(root, ALGORITHM_PATHS),
        "source_tracked_clean": _tracked_tree_clean(root),
        "rgpot_sha": _git_revision(rgpot) if rgpot.is_dir() else None,
        "rgpot_tracked_clean": (_tracked_tree_clean(rgpot) if rgpot.is_dir() else None),
        "gprn_path": str(gprn),
        "gprn_sha256": _sha256(gprn),
        "gprn_size": stat.st_size,
        "gprn_mtime_ns": stat.st_mtime_ns,
        "runtime_artifacts": runtime_artifacts,
        "runtime_manifest_sha256": hashlib.sha256(runtime_manifest).hexdigest(),
    }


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
    nimages: int = 8,
    np: int = 1,
    metatomic_rotations: int = 1,
    metatomic_so3_policy: str = "raw",
    metatomic_uncertainty: float = 1.0,
    metatomic_deterministic: bool = True,
    acquisition: str = "max_variance",
    gp_model_profile: str = "gprd_zbl",
    use_mmf: bool = False,
    zbl_prior_mean: bool = True,
    learn_noise: bool = True,
    seed_full_chain: bool = True,
    rho_trust: bool = True,
    fixed_point_measured_step: bool = True,
    fixed_point_reparam: bool = False,
    hook_reparam: bool = False,
    mmf_perturb: float = 0.05,
    max_wall_seconds: int | float = 0,
) -> list[str]:
    """Canonical PET-MAD v1.1.0 Baker benchmark argv.

    Defaults follow the production classic GP-OIE stack: the gprd_zbl
    joint [E, F] profile with the switched ZBL residual prior mean,
    max-variance acquisition, and no MMF handoff.
    """
    cmd = [
        str(gprn),
        "--reactant",
        str(reactant),
        "--product",
        str(product),
        "--nimages",
        str(nimages),
        "--converged-force",
        "0.05",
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
        "true" if use_mmf else "false",
        "--mmf-perturb",
        str(mmf_perturb),
        "--potential",
        "metatomic",
        "--model",
        str(model),
        "--device",
        device,
        "--metatomic-rotations",
        str(metatomic_rotations),
        "--metatomic-so3-policy",
        metatomic_so3_policy,
        "--metatomic-uncertainty",
        str(metatomic_uncertainty),
        "--metatomic-deterministic",
        "true" if metatomic_deterministic else "false",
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
        "--rho-trust",
        "true" if rho_trust else "false",
        # The Baker campaign pins the acquisition and model profile instead
        # of relying on the driver defaults so FireWorks records carry the
        # selected policy.
        "--acquisition",
        acquisition,
        "--gp-model-profile",
        gp_model_profile,
        "--gp-zbl-prior-mean",
        "true" if zbl_prior_mean else "false",
        "--gp-learn-noise",
        "true" if learn_noise else "false",
        "--seed-full-chain",
        "true" if seed_full_chain else "false",
        "--oie-fixed-point-measured-step",
        "true" if fixed_point_measured_step else "false",
        "--oie-fixed-point-reparam",
        "true" if fixed_point_reparam else "false",
        "--oie-hook-reparam",
        "true" if hook_reparam else "false",
        "--trace-band-history",
        "true",
        "--trace-con",
        "band_trace.con",
        "--write-con",
        "final_band.con",
        "--output",
        "band_trace.h5",
    ]
    if max_wall_seconds > 0:
        cmd.extend(["--max-wall-seconds", str(max_wall_seconds)])
    if np > 1:
        # Prefer 1×N ScaLAPACK grid so band reductions match np=1 panel order.
        cmd = ["mpirun", "-np", str(np), *cmd, "--scalapack-nprow", "1"]
    return cmd


def parse_gprn_log(text: str) -> dict[str, Any]:
    conv_m = re.findall(r"Converged:\s*(yes|no)", text)
    bar_m = re.findall(
        rf"Barrier energy \(eV\):\s*({IOSTREAM_FLOAT})",
        text,
    )
    orc_m = re.findall(r"Oracle calls \(to convergence\):\s*(\d+)", text)
    outer_bar_m = re.findall(
        rf"^\[gp_oie\] outer=\d+ inner=.*?\bbar=({IOSTREAM_FLOAT})",
        text,
        re.MULTILINE,
    )
    outer_orc_m = re.findall(
        r"^\[gp_oie\] outer=\d+ inner=.*?\boracle_calls=(\d+)",
        text,
        re.MULTILINE,
    )
    # A summary line wins, including a nan summary. That nan is missing
    # and must not be replaced by an earlier finite [gp_oie] bar=.
    if bar_m:
        bar = finite_or_missing(bar_m[-1])
    elif outer_bar_m:
        bar = finite_or_missing(outer_bar_m[-1])
    else:
        bar = None
    return {
        "conv": conv_m[-1] if conv_m else "TO",
        "bar": bar,
        "oracle": int(orc_m[-1] if orc_m else outer_orc_m[-1])
        if orc_m or outer_orc_m
        else None,
    }


@explicit_serialize
class GprnBakerNebTask(FiretaskBase):
    """Run one Baker cell with gprn under RunGuide flags; write summary JSON."""

    _fw_name = "GprnBakerNebTask"
    required_params = ["label", "pass_id"]
    optional_params = [
        "device",
        "nimages",
        "np",
        "wall_seconds",
        "metatomic_rotations",
        "metatomic_so3_policy",
        "metatomic_uncertainty",
        "metatomic_deterministic",
        "acquisition",
        "gp_model_profile",
        "use_mmf",
        "zbl_prior_mean",
        "learn_noise",
        "seed_full_chain",
        "rho_trust",
        "fixed_point_measured_step",
        "fixed_point_reparam",
        "hook_reparam",
        "mmf_perturb",
    ]

    def run_task(self, fw_spec: dict) -> FWAction:
        label: str = self["label"]
        pass_id = validate_run_id(str(self["pass_id"]))
        device = self.get("device", "cuda")
        nimages = int(self.get("nimages", 8))
        np_ranks = int(self.get("np", 1))
        wall = int(self.get("wall_seconds", 3600))
        metatomic_rotations = int(self.get("metatomic_rotations", 1))
        metatomic_so3_policy = str(self.get("metatomic_so3_policy", "raw"))
        metatomic_uncertainty = float(self.get("metatomic_uncertainty", 1.0))
        metatomic_deterministic = parse_bool(self.get("metatomic_deterministic", True))
        acquisition = str(self.get("acquisition", "max_variance"))
        gp_model_profile = str(self.get("gp_model_profile", "gprd_zbl"))
        use_mmf = parse_bool(self.get("use_mmf", False))
        zbl_prior_mean = parse_bool(self.get("zbl_prior_mean", True))
        learn_noise = parse_bool(self.get("learn_noise", True))
        seed_full_chain = parse_bool(self.get("seed_full_chain", True))
        rho_trust = parse_bool(self.get("rho_trust", True))
        fixed_point_measured_step = parse_bool(
            self.get("fixed_point_measured_step", True)
        )
        fixed_point_reparam = parse_bool(self.get("fixed_point_reparam", False))
        hook_reparam = parse_bool(self.get("hook_reparam", False))
        mmf_perturb = float(self.get("mmf_perturb", 0.05))

        fw_env = dict(fw_spec.get("_fw_env") or {})
        # Fallbacks when FWorker.env was not injected (manual rlaunch tests).
        home = Path.home()
        root = Path(
            fw_env.get("GPR_OPTIM_ROOT")
            or os.environ.get("GPR_OPTIM_ROOT")
            or (home / "Git/Github/TheochemUI/gpr_optim")
        )
        fixtures = resolve_baker_fixtures(root, fw_env)
        model = resolve_petmad_model(root, fw_env)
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

        validated_input = validate_baker_input_contract(
            root, label, reactant, product, model
        )
        provenance = collect_run_provenance(root, gprn)
        provenance["input_artifacts"] = validated_input["artifacts"]
        provenance["input_contract"] = {
            key: value for key, value in validated_input.items() if key != "artifacts"
        }

        argv = run_guide_argv(
            gprn=gprn,
            reactant=reactant,
            product=product,
            model=model,
            device=device,
            nimages=nimages,
            np=np_ranks,
            metatomic_rotations=metatomic_rotations,
            metatomic_so3_policy=metatomic_so3_policy,
            metatomic_uncertainty=metatomic_uncertainty,
            metatomic_deterministic=metatomic_deterministic,
            acquisition=acquisition,
            gp_model_profile=gp_model_profile,
            use_mmf=use_mmf,
            zbl_prior_mean=zbl_prior_mean,
            learn_noise=learn_noise,
            seed_full_chain=seed_full_chain,
            rho_trust=rho_trust,
            fixed_point_measured_step=fixed_point_measured_step,
            fixed_point_reparam=fixed_point_reparam,
            hook_reparam=hook_reparam,
            mmf_perturb=mmf_perturb,
            max_wall_seconds=wall,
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
            str(
                gprn.parent / "subprojects/ira_stripped"
                if (gprn.parent / "subprojects/ira_stripped/libira.so").is_file()
                else root / "subprojects/ira/lib"
            ),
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
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()
        with log_path.open("w", encoding="utf-8", errors="replace") as logf:
            logf.write("PROVENANCE: " + json.dumps(provenance, sort_keys=True) + "\n")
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
        wall_s = int(time.monotonic() - t0)
        finished_at = datetime.now(timezone.utc).isoformat()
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
            "metatomic_rotations": metatomic_rotations,
            "metatomic_so3_policy": metatomic_so3_policy,
            "metatomic_uncertainty": metatomic_uncertainty,
            "metatomic_deterministic": metatomic_deterministic,
            "acquisition": acquisition,
            "rho_trust": rho_trust,
            "fixed_point_measured_step": fixed_point_measured_step,
            "fixed_point_reparam": fixed_point_reparam,
            "hook_reparam": hook_reparam,
            "mmf_perturb": mmf_perturb,
            "returncode": proc.returncode,
            "work": str(work),
            "argv": argv,
            "started_at": started_at,
            "finished_at": finished_at,
            **provenance,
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

    pass_id = validate_run_id(pass_id)
    return Firework(
        GprnBakerNebTask(label=label, pass_id=pass_id, **kwargs),
        name=f"baker_{pass_id}_{label}",
        spec={"_category": "baker_gpu"},
    )


def build_baker24_workflow(
    pass_id: str = "pass1",
    labels: list[str] | None = None,
    **kwargs: Any,
):
    from fireworks import Workflow

    pass_id = validate_run_id(pass_id)
    selected = select_baker_labels(labels)
    fws = [build_baker_firework(lab, pass_id, **kwargs) for lab in selected]
    return Workflow(fws, name=f"baker{len(selected)}_gpocione_{pass_id}")
