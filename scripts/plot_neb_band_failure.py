#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["click>=8.1", "numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Render GP-NEB band-failure diagnostics from gprn run logs.

Parses the per-outer =[oie-pick]= and =[gp_oie]= trace lines that gprn emits and
draws four diagnostics that make a pure GP-OIE divergence legible at a glance:

  (a) climbing-image marker / candidate / worst index vs outer iteration
      (shows marker flipping; shaded once the climbing image is active)
  (b) mixed band and measured NEB forces vs outer (log y; marks drift exits)
  (c) posterior max variance vs uncertainty tolerance vs outer (the extrapolation)
  (d) GP barrier estimate vs outer

This complements =inspect_neb_band.py= (geometry from HDF5) by reading the control
trace directly; it adds no convergence threshold. When =chemparseplot= is importable
its theme is used for styling, otherwise a neutral matplotlib default is applied.

Example:
  uv run --script scripts/plot_neb_band_failure.py \
      /tmp/run/baker_gp_oie_05_cyclopropyl_np6_local.log \
      --out /tmp/baker05_failure.png
"""

from __future__ import annotations

import re
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_KV = re.compile(r"(\w+)=(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_EXIT = re.compile(r"exit=(\w+)")


def _kv(line: str) -> dict[str, float]:
    return {k: float(v) for k, v in _KV.findall(line)}


def parse_log(path: Path) -> dict[str, np.ndarray]:
    """Merge =[oie-pick]= and =[gp_oie]= lines into per-outer arrays."""
    pick: dict[int, dict[str, float]] = {}
    step: dict[int, dict[str, float]] = {}
    exits: dict[int, str] = {}
    for raw in path.read_text(errors="replace").splitlines():
        if raw.startswith("[oie-pick]"):
            d = _kv(raw)
            if "outer" in d:
                pick[int(d["outer"])] = d
        elif raw.startswith("[gp_oie]"):
            d = _kv(raw)
            if "outer" in d:
                step[int(d["outer"])] = d
                m = _EXIT.search(raw)
                if m:
                    exits[int(d["outer"])] = m.group(1)
    outers = sorted(set(pick) | set(step))
    if not outers:
        raise click.ClickException(f"no [oie-pick]/[gp_oie] trace lines in {path}")

    def col(src: dict[int, dict[str, float]], key: str) -> np.ndarray:
        return np.array([src.get(o, {}).get(key, np.nan) for o in outers], float)

    return {
        "outer": np.array(outers, float),
        "ci_marker": col(pick, "ci_marker"),
        "ci_cand": col(pick, "ci_cand"),
        "worst_pick": col(pick, "worst"),
        "ci_active": col(pick, "ci_active"),
        "uncTol": col(pick, "uncTol"),
        "max_band_F": np.where(
            np.isnan(col(step, "max_band_F")),
            col(step, "max_oracle_F"),
            col(step, "max_band_F"),
        ),
        "max_measured_neb_F": col(step, "max_measured_neb_F"),
        "ci_gp_F": col(step, "ci_gp_F"),
        "max_var": np.where(
            np.isnan(col(step, "max_var")), col(pick, "maxVar"), col(step, "max_var")
        ),
        "bar": col(step, "bar"),
        "ntrain": col(step, "ntrain"),
        "ci_step": col(step, "ci"),
        "exits": np.array([exits.get(o, "") for o in outers], dtype=object),
    }


def _shade_active(ax, t: dict[str, np.ndarray]) -> None:
    active = np.where(np.nan_to_num(t["ci_active"]) > 0)[0]
    if active.size:
        ax.axvspan(
            t["outer"][active[0]],
            t["outer"][-1],
            color="0.85",
            zorder=0,
            label="CI active",
        )


def plot(t: dict[str, np.ndarray], title: str, out: Path) -> None:
    try:
        from chemparseplot.plot.theme import get_theme, setup_global_theme

        setup_global_theme(get_theme("ruhi", cmap_profile="cmc.batlow"))
    except Exception:
        pass

    fig, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    o = t["outer"]

    ax = axes[0]
    _shade_active(ax, t)
    ax.plot(o, t["ci_marker"], "o-", label="ci_marker")
    ax.plot(o, t["ci_cand"], "s--", alpha=0.6, label="ci_cand")
    ax.plot(o, t["worst_pick"], "x:", alpha=0.6, label="worst")
    ax.set_ylabel("image index")
    ax.set_title(f"{title}\n(a) climbing-image marker (flips => stale L-BFGS risk)")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    _shade_active(ax, t)
    ax.semilogy(o, np.abs(t["max_band_F"]), "o-", label="band (oracle and GP)")
    ax.semilogy(
        o, np.abs(t["max_measured_neb_F"]), ".-", label="measured images only"
    )
    ax.semilogy(o, np.abs(t["ci_gp_F"]), "s--", alpha=0.7, label="ci_gp_F")
    for i, ex in enumerate(t["exits"]):
        if ex in ("drift", "itercap"):
            ax.annotate(
                ex,
                (o[i], np.abs(t["max_band_F"][i])),
                fontsize=6,
                color="#FF655D",
                rotation=45,
            )
    ax.set_ylabel("force (eV/A)")
    ax.set_title("(b) band NEB force and measured subset (drift/itercap marked)")
    ax.legend(loc="best", fontsize=8)

    ax = axes[2]
    _shade_active(ax, t)
    ax.semilogy(o, np.abs(t["max_var"]), "o-", label="max_var")
    ax.semilogy(o, np.abs(t["uncTol"]), "--", alpha=0.7, label="uncTol")
    ax.set_ylabel("posterior variance")
    ax.set_title("(c) posterior variance vs tolerance (extrapolation spikes)")
    ax.legend(loc="best", fontsize=8)

    ax = axes[3]
    _shade_active(ax, t)
    ax.plot(o, t["bar"], "o-", label="barrier")
    ax.set_ylabel("barrier (eV)")
    ax.set_xlabel("outer iteration")
    ax.set_title("(d) GP barrier estimate")
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


@click.command()
@click.argument(
    "logs",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output PNG (default: <log>.failure.png per log).",
)
def main(logs: tuple[Path, ...], out: Path | None) -> None:
    """Plot band-failure diagnostics for each gprn LOG."""
    for log in logs:
        t = parse_log(log)
        dest = out if (out and len(logs) == 1) else log.with_suffix(".failure.png")
        plot(t, log.stem, dest)
        flips = int(
            np.count_nonzero(np.diff(t["ci_marker"][~np.isnan(t["ci_marker"])]))
        )
        click.echo(
            f"{log.name}: {len(t['outer'])} outers, marker changes={flips}, "
            f"max|F|={np.nanmax(np.abs(t['max_band_F'])):.3g}, "
            f"max_var peak={np.nanmax(np.abs(t['max_var'])):.3g} -> {dest}"
        )


if __name__ == "__main__":
    main()
