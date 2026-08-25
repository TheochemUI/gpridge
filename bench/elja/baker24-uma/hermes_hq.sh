#!/usr/bin/env bash
# Hermes campaign on HyperQueue.
#
# The xargs farm holds a fixed number of workers and starts a new cell
# only as one finishes, so once the fast cells are done the effective
# parallelism collapses to the number of unfinished cells and the rest
# of the manifest waits. HQ keeps a task queue against the whole
# allocation instead, so a tail of slow cells does not strand the
# remainder.
set -euo pipefail
H=/users/home/rog32/var/scratch/2026-08/hermes-uma
ENVFILE=${ENVFILE:-$H/env_lsprior.sh}
MANIFEST=${MANIFEST:-$H/manifest/cells.tsv}
ARM=${ARM:-gp_dimer_lsprior}
TIMEOUT=${H_TIMEOUT:-13800}
source "$ENVFILE"
export H_ROOT H_DRIVER H_RUNNER H_PYTHON H_LIBS H_CENSUS

export PATH="$HOME/.local/bin:$PATH"
hq server start --journal "$H/hq-journal" >/dev/null 2>&1 &
sleep 3

# One HQ task per cell. Each asks for a single core; HQ packs them into
# whatever workers the allocation provides and backfills as they finish.
mkdir -p "$H/cells/$ARM" "$H/hq-logs"
while IFS=$'\t' read -r label package cellin spin charge; do
  out="$H/cells/$ARM/$label/result.json"
  [[ -f "$out" ]] && continue
  hq submit --name "$label" --cpus 1 --stdout "$H/hq-logs/$label.out" \
     --stderr "$H/hq-logs/$label.err" -- \
     "$H_PYTHON" "$H_RUNNER" --cell "$H/cells/$ARM/$label" --arm gp_dimer --kind gp \
     --driver "$H_DRIVER" --pos "$cellin/pos.con" --direction "$cellin/direction.dat" \
     --params "$cellin/params.bin" --model "$package" --task "${H_TASK:-omol}" \
     --charge "$charge" --spin "$spin" --fmax "${H_FMAX:-0.01}" \
     --timeout "$TIMEOUT" --out "$out"
done < "$MANIFEST"

hq job list
echo "submitted; add workers with: hq alloc add slurm --time-limit 12h -- --partition any_cpu --cpus-per-task 32"
