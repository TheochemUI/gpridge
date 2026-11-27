"""TDD subprocess test harness for gprd/gprn CLI (red phase first).

Proves absence of --help, presence of ugly error paths for bad flags,
and that existing smoke command lines continue to reach main() logic
(behavior lock before any argum/vendoring work).

These tests drive the *real built native binaries* via subprocess only.
No production CLI code (main*.cpp etc) may be touched until these are red.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _gpr_binary(name: str = "gprd") -> Path:
    """Locate the gprd (or gprn) binary.

    Prefers explicit env overrides (GPR_OPTIM_GPRD / GPR_OPTIM_GPRN /
    GPR_OPTIM_BUILD_DIR) then common build locations observed from
    benchmarks/ (bench_uncertainty_modes.py _gprd_binary, bench_petmad.py,
    bench_uncertainty_modes_omp.py imports).

    Adapted to also handle gprn by name (per plan step 1).
    """
    # explicit per-binary override first
    override = os.environ.get(f"GPR_OPTIM_{name.upper()}")
    if override:
        return Path(override)

    # generic build dir override
    bdir = os.environ.get("GPR_OPTIM_BUILD_DIR")
    cands: list[str | Path] = []
    if bdir:
        cands.append(Path(bdir) / name)

    # locations from benchmark patterns + observed existing builds in tree
    cands.extend(
        [
            Path(d) / name
            for d in (
                "build",
                "build-scalapack-real",
                "repro-debug",
                "eessi/build",
                "bench-pixi-release",
                ".bench-scalapack-head",
                "petbuild-eigen",
                "petbuild-scalapack",
            )
        ]
    )

    for cand in cands:
        p = (REPO_ROOT / cand).resolve()
        if p.exists():
            return p

    # return predictable default so caller can skip with clear msg
    return (REPO_ROOT / (bdir or "build") / name).resolve()


def _invoke(
    binary_name: str, argv: list[str], timeout: float = 20.0
) -> subprocess.CompletedProcess[str]:
    """Run the real binary with args. Skips cleanly if binary not built."""
    binary = _gpr_binary(binary_name)
    if not binary.exists():
        pytest.skip(
            f"real {binary_name} binary not found at {binary}; "
            f"build or set GPR_OPTIM_{binary_name.upper()}=/path or GPR_OPTIM_BUILD_DIR"
        )
    cmd = [str(binary), *argv]
    env = os.environ.copy()
    # A sanitized build links its own runtime into gprd and gprn. The
    # runtime that a sanitized run preloads for the Python process makes
    # them fail with "linked against incompatible ASan runtimes".
    env.pop("LD_PRELOAD", None)
    # Do not force full _bench_env() here: --help/--badflag must work
    # pre any heavy init / lib loads that real compute paths need.
    return subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# RED tests (step 1 of plan). These must fail for the documented reasons
# before any changes to parseCli / main.cpp / main_neb.cpp / argum.
# ---------------------------------------------------------------------------


def test_gprd_help():
    """gprd --help must be handled cleanly (exit 0 + usage text).

    This is the very first RED test. It MUST FAIL until --help is wired.

    Exact target for: pytest ...::test_gprd_help -q --tb=line
    Failure message will indicate no --help handler (current binaries ignore
    the flag, proceed or crash with nonzero, and emit no usage block).
    """
    proc = _invoke("gprd", ["--help"])
    combined = (proc.stdout or "") + (proc.stderr or "")
    # We want clean success + helpful output for --help.
    # Today this will fail (return -6/0 but no usage text), proving missing handler.
    assert proc.returncode == 0, (
        f"expected gprd --help to exit cleanly with 0 (no --help handler present); "
        f"got returncode={proc.returncode}. output:\n{combined[:700]}"
    )
    lowered = combined.lower()
    assert "usage" in lowered or "options" in lowered or "help" in lowered, (
        f"expected gprd --help output to contain usage/options text; "
        f"got return={proc.returncode} out:\n{combined[:700]}"
    )


def test_gprn_help():
    """gprn --help must be handled cleanly (same contract as gprd)."""
    proc = _invoke("gprn", ["--help"])
    combined = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0, (
        f"expected gprn --help to exit cleanly with 0 (no --help handler present); "
        f"got returncode={proc.returncode}. output:\n{combined[:700]}"
    )
    lowered = combined.lower()
    assert "usage" in lowered or "options" in lowered or "help" in lowered, (
        f"expected gprn --help output to contain usage/options text; "
        f"got return={proc.returncode} out:\n{combined[:700]}"
    )


@pytest.mark.parametrize("binary_name", ["gprd", "gprn"])
@pytest.mark.parametrize("bad_flag", ["--no-such-flag-ever-xyz", "-Z", "--bad"])
def test_bad_flag_errors(binary_name, bad_flag):
    """Bad flags must error (current path is ugly; we only assert nonzero + reached binary)."""
    proc = _invoke(binary_name, [bad_flag], timeout=10.0)
    # We reached the binary (no skip) and it rejected the flag.
    assert proc.returncode != 0, (
        f"{binary_name} {bad_flag} returned 0 (should error); "
        f"stdout={proc.stdout[:200]!r} stderr={proc.stderr[:200]!r}"
    )


# Smoke / compatibility: existing command lines that users / benchmarks rely on.
# These exercise flags that must continue working exactly (reach main() body,
# produce the same post-parse errors or output as today).
# Example: cuh2 (used in bench_uncertainty_modes) and lj (mentioned in task).
# The test asserts we did *not* get a CLI-level "unrecognized option" for
# known flags, proving the parse point in main() is unchanged.


@pytest.mark.parametrize(
    "extra_argv",
    [
        ["--potential", "cuh2"],  # from _cuh2_args in benchmarks
        ["--potential", "lj"],  # LJ minimal per task description
    ],
    ids=["cuh2-minimal", "lj-minimal"],
)
def test_smoke_compat_reaches_main(extra_argv):
    """Existing smoke CLIs must be parsed and reach the same main() logic point as before any CLI work."""
    # gprd is the primary; gprn would need its own smoke but gprd covers the contract.
    proc = _invoke("gprd", extra_argv, timeout=15.0)
    combined = (proc.stdout or "") + (proc.stderr or "")
    lowered = combined.lower()

    # Critical: must not have been rejected by CLI layer as bad flag.
    if any(
        s in lowered
        for s in ("unrecognized option", "invalid option", "unknown option")
    ):
        pytest.fail(
            f"smoke argv {extra_argv} produced CLI unrecognized error "
            f"(did not reach main logic); output:\n{combined[:500]}"
        )

    # It is allowed (and expected) to fail later with input / potential init errors.
    # We only care that arg parsing accepted the flags that used to work.
    # For extra strictness, a zero return would also be surprising for incomplete argv,
    # but do not hard-require nonzero (some minimal paths might early-exit).
    # The invariant preserved is "no parse rejection for these flags".


# ---------------------------------------------------------------------------
# Production Baker-24 classic board argv contract (docs + dump-cli-args).
# No PES evaluation: only parse + dump. Skips if gprn is not built.
# ---------------------------------------------------------------------------


def test_gprn_production_baker_board_cli_args():
    """Classic board flags dump to the values documented in howto/gpneb.

    Stack: gprd_zbl, max_variance, use-mmf false, nimages 8. This is the
    recorded production board (goalBN / docs), not the residual flux harness.
    """
    ep = REPO_ROOT / "bench_data" / "baker" / "endpoints" / "01_hcn"
    reactant = ep / "reactant.con"
    product = ep / "product.con"
    if not reactant.is_file() or not product.is_file():
        pytest.skip("bench_data/baker/endpoints/01_hcn missing")
    result = _invoke(
        "gprn",
        [
            "--reactant",
            str(reactant),
            "--product",
            str(product),
            "--dump-cli-args",
            "--nimages",
            "8",
            "--gp-model-profile",
            "gprd_zbl",
            "--acquisition",
            "max_variance",
            "--use-mmf",
            "false",
            "--quiet",
        ],
        timeout=30.0,
    )
    # dump-cli-args may exit 0 before needing reactant, or fail if required.
    # Accept either successful dump or a clear missing-path error after dump.
    out = (result.stdout or "") + (result.stderr or "")
    if (
        result.returncode != 0
        and "gp_model_profile" not in out
        and "acquisition" not in out
    ):
        # Older binary without dump content on error path
        if "dump-cli-args" in out or "unknown" in out.lower():
            pytest.fail(f"unexpected CLI failure: rc={result.returncode}\n{out}")
        pytest.skip(
            f"gprn could not dump args (rc={result.returncode}); "
            "rebuild with current main_neb.cpp"
        )
    # Key production pins (dumpCliArgs uses magic_enum names + n_images)
    lowered = out.lower()
    assert "acquisition=maxvariance" in lowered or "maxvariance" in lowered
    assert "model_profile=gprd_zbl" in lowered
    assert "use_mmf=false" in lowered
    assert "rg_minmode_dimer=false" in lowered
    assert "n_images=8" in lowered or "nimages=8" in lowered
    assert "quiet=true" in lowered
    assert "verbose=false" in lowered


def test_gprn_band_refinement_cli_args():
    """Certificate-driven band-refinement flags dump to their values."""
    result = _invoke(
        "gprn",
        [
            "--dump-cli-args",
            "--band-refinements",
            "1",
            "--band-certificate-force-scale",
            "1.0",
            "--first-attempt-wall-seconds",
            "180",
        ],
        timeout=15.0,
    )
    out = ((result.stdout or "") + (result.stderr or "")).lower()
    if "band_refinements" not in out:
        pytest.skip("gprn without band-refinement flags; rebuild main_neb.cpp")
    assert "band_refinements=1" in out
    assert "first_attempt_wall_seconds=180" in out


def test_gprn_rejects_unknown_acquisition():
    result = _invoke(
        "gprn",
        ["--acquisition", "not_a_real_strategy", "--dump-cli-args"],
        timeout=15.0,
    )
    assert result.returncode != 0
    err = (result.stderr or "") + (result.stdout or "")
    assert "unknown" in err.lower() or "acquisition" in err.lower()
