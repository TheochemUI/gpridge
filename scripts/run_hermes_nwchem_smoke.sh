#!/usr/bin/env bash
# Hermes NWChem dimer smoke: 5 singlets (RHF) + 5 doublets (B3LYP, mult=2).
# Usage: BUILD_DIR=... FIXTURE_ROOT=... NWCHEMC_LIBRARY=... \
#          scripts/run_hermes_nwchem_smoke.sh <out_dir>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?usage: $0 <out_dir>}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-nwchem-cli-test}"
FIXTURE_ROOT="${FIXTURE_ROOT:-$ROOT/../hermes_dimer_fixtures}"
if [[ ! -d "$FIXTURE_ROOT" ]]; then
  FIXTURE_ROOT="${HERMES_FIXTURE_ROOT:-$HOME/Git/Github/TheochemUI/hermes_dimer_fixtures}"
fi
PIXI_ENV="${PIXI_ENV:-scalapack}"
ENV_DIR="${ENV_DIR:-$ROOT/.pixi/envs/$PIXI_ENV}"
RANKS="${RANKS:-1}"
WALL_S="${WALL_S:-3600}"
JOBS="${JOBS:-1}"
NWCHEMC_LIBRARY="${NWCHEMC_LIBRARY:-${RGPOT_NWCHEMC_ENGINE:-}}"

if [[ -z "${NWCHEMC_LIBRARY}" ]]; then
  for cand in \
    "$HOME/Git/Github/OmniPotentRPC/nwchemc/build-nwchem-system/libnwchemc.so" \
    "$HOME/Git/Github/OmniPotentRPC/nwchemc/build-nwchem-pic/libnwchemc.so"; do
    if [[ -f "$cand" ]]; then NWCHEMC_LIBRARY="$cand"; break; fi
  done
fi
if [[ -z "${NWCHEMC_LIBRARY}" || ! -f "$NWCHEMC_LIBRARY" ]]; then
  echo "error: set NWCHEMC_LIBRARY to libnwchemc.so" >&2
  exit 2
fi

BIN="$BUILD_DIR/gprd"
if [[ ! -x "$BIN" ]]; then
  echo "error: missing gprd at $BIN (BUILD_DIR=$BUILD_DIR)" >&2
  exit 2
fi
if [[ ! -d "$FIXTURE_ROOT/singlet/000" ]]; then
  echo "error: fixtures not found under $FIXTURE_ROOT" >&2
  exit 2
fi

MPI_RUN=()
if [[ "$RANKS" -gt 1 ]]; then
  if [[ -x "$ENV_DIR/bin/mpirun" ]]; then
    MPI_RUN=("$ENV_DIR/bin/mpirun" -np "$RANKS")
  else
    MPI_RUN=(mpirun -np "$RANKS")
  fi
fi

export NWCHEMC_LIBRARY RGPOT_NWCHEMC_ENGINE="$NWCHEMC_LIBRARY"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export OMPI_MCA_btl="${OMPI_MCA_btl:-^smcuda}"
export OMPI_MCA_pml="${OMPI_MCA_pml:-ob1}"
if [[ -d "$ENV_DIR/lib" ]]; then
  export LD_LIBRARY_PATH="$ENV_DIR/lib:$(dirname "$NWCHEMC_LIBRARY"):${LD_LIBRARY_PATH:-}"
  export PATH="$ENV_DIR/bin:$PATH"
else
  export LD_LIBRARY_PATH="$(dirname "$NWCHEMC_LIBRARY"):${LD_LIBRARY_PATH:-}"
fi

mkdir -p "$OUT"
{
  echo "host=$(hostname) date=$(date -Iseconds)"
  echo "commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "bin=$BIN ranks=$RANKS wall_s=$WALL_S"
  echo "NWCHEMC_LIBRARY=$NWCHEMC_LIBRARY"
  echo "FIXTURE_ROOT=$FIXTURE_ROOT"
} | tee "$OUT/meta.txt"

run_cell() {
  local sysname=$1 spin=$2 idx=$3 mult=$4 theory=$5
  shift 5
  local cell="$OUT/$sysname"
  mkdir -p "$cell/work"
  local log="$cell/run.log"
  local pos="$FIXTURE_ROOT/$spin/$idx/pos.con"
  local orient="$FIXTURE_ROOT/$spin/$idx/direction.dat"
  local config="$FIXTURE_ROOT/$spin/$idx/params.bin"
  local extra=("$@")
  {
    echo "=== $sysname theory=$theory mult=$mult ==="
    echo "start=$(date -Iseconds)"
    echo "CMD: ${MPI_RUN[*]} $BIN --pos $pos --orient $orient --config $config --potential nwchem --nwchem-basis sto-3g --nwchem-theory $theory --nwchem-charge 0 --nwchem-multiplicity $mult ${extra[*]} --uncertainty-mode map --hyperparameter-mode scg"
  } | tee "$log"
  local rc=0 t0 t1 wall
  t0=$(date +%s)
  set +e
  (
    cd "$cell/work"
    # shellcheck disable=SC2086
    timeout --signal=TERM --kill-after=60s "${WALL_S}" \
      "${MPI_RUN[@]}" "$BIN" \
        --pos "$pos" --orient "$orient" --config "$config" \
        --potential nwchem \
        --nwchem-basis sto-3g \
        --nwchem-theory "$theory" \
        --nwchem-charge 0 \
        --nwchem-multiplicity "$mult" \
        "${extra[@]}" \
        --uncertainty-mode map \
        --hyperparameter-mode scg
  ) >>"$log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s); wall=$((t1 - t0))
  echo "end=$(date -Iseconds) rc=$rc wall_s=$wall" | tee -a "$log"
  python3 - "$sysname" "$rc" "$wall" "$log" "$cell/status.json" "$mult" "$theory" <<'PY'
import json, re, sys
sysname, rc, wall, logp, outp, mult, theory = sys.argv[1:8]
log = open(logp, "rb").read().decode("utf-8", "replace")
def gre(pat, default=""):
    m = re.search(pat, log, re.I | re.M)
    return m.group(1) if m else default
ms = re.findall(r"Current Max is\s+([0-9.eE+-]+)", log)
outers = len(re.findall(r"Outer relaxation iteration:", log))
row = {
    "system": sysname,
    "potential": "nwchem",
    "nwchem_theory": theory,
    "nwchem_multiplicity": int(mult),
    "ranks": int(__import__("os").environ.get("RANKS", "1")),
    "rc": int(rc),
    "wall_s": int(wall),
    "log": logp,
    "converged": gre(r"Converged:\s*(yes|no)"),
    "elapsed_internal": gre(r"Elapsed time:\s*([0-9.]+)"),
    "evals": gre(r"total number of image evaluations:\s*([0-9]+)"),
    "max_force_last": ms[-1] if ms else "",
    "outers": outers,
    "b3lyp": "B3LYP Method XC Potential" in log or "b3lyp" in theory.lower(),
    "scf_fail": "Calculation failed to converge" in log,
    "task_grad_fail": "task_gradient failed" in log,
    "mpi_after_finalize": "MPI_Comm_size() function was called after MPI_FINALIZE" in log
        or "MPI was already finalized" in log,
}
if "Final convergence obtained" in log:
    row["converged"] = "yes"
if int(rc) == 124 and row["converged"] != "yes":
    row["converged"] = "timeout"
if int(rc) in (134, 139) and row["converged"] != "yes":
    row["converged"] = "abort"
open(outp, "w").write(json.dumps(row, indent=2) + "\n")
print(json.dumps(row, sort_keys=True))
PY
}

# Cells write only into their own directory, so JOBS>1 runs them concurrently.
spawn_cell() {
  if [[ "$JOBS" -le 1 ]]; then
    run_cell "$@"
    return
  fi
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
  run_cell "$@" &
}

# Closed-shell HF
for i in 000 001 002 003 004; do
  spawn_cell "hermes_singlet_${i}" singlet "$i" 1 scf --nwchem-scf-type rhf
done
# Open-shell DFT B3LYP (scf-type left for recipe promotion via --nwchem-dft-xc)
for i in 000 001 002 003 004; do
  spawn_cell "hermes_doublet_${i}" doublet "$i" 2 dft --nwchem-dft-xc b3lyp
done
wait

python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for p in sorted(out.glob("hermes_*/status.json")):
    rows.append(json.loads(p.read_text()))
tsv = out / "summary.tsv"
cols = ["system","converged","rc","wall_s","outers","evals","max_force_last",
        "nwchem_theory","nwchem_multiplicity","scf_fail","task_grad_fail",
        "mpi_after_finalize","elapsed_internal"]
with tsv.open("w") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
n = len(rows)
n_ok = sum(1 for r in rows if r.get("converged") == "yes" and int(r.get("rc", 1)) == 0)
n_conv = sum(1 for r in rows if r.get("converged") == "yes")
print(f"wrote {tsv} cells={n} converged={n_conv} clean_exit0={n_ok}")
for r in rows:
    print(f"  {r['system']}: conv={r.get('converged')} rc={r.get('rc')} wall={r.get('wall_s')}s F={r.get('max_force_last')}")
PY
echo "ALL_CELLS_DONE $(date -Iseconds)" | tee -a "$OUT/meta.txt"
