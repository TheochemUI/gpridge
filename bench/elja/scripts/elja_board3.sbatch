#!/usr/bin/env bash
# Submit the canonical Cartesian Baker/Birkholz campaign.
set -euo pipefail
repro=${GPR_REPRO_ROOT:?Set GPR_REPRO_ROOT to gpr_optim_repro}
exec sbatch "$@" "$repro/scripts/native_campaign.sbatch"
