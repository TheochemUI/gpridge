#!/usr/bin/env bash
# FireWorks GPU worker on the workstation — pulls category baker_gpu rockets.
set -euo pipefail
# GPRIDGE_ROOT defaults to the repository containing this script.
REPO="${GPRIDGE_ROOT:-${GPR_OPTIM_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}}"
export PATH="${HOME}/.pixi/bin:${PATH}"
export FW_CONFIG_FILE="$REPO/bench/fireworks/config/FW_config.yaml"
export FW_LAUNCH_DIR="${FW_LAUNCH_DIR:-$HOME/fw_data/launches}"
# So LaunchPad can deserialize GprnBakerNebTask from stored fireworks.
export PYTHONPATH="$REPO/bench/fireworks/scripts${PYTHONPATH:+:$PYTHONPATH}"
# Runtime libs for copied gprn (build-terra-gpu + pixi + CUDA torch).
export LD_LIBRARY_PATH="$REPO/build-terra-gpu:$REPO/build-terra-gpu/subprojects/rgpot/CppCore/rgpot/MetatomicPot:$REPO/build-terra-gpu/subprojects/rgpot/CppCore/rgpot/CuH2:$REPO/build-terra-gpu/subprojects/rgpot/CppCore/rgpot/LennardJones:$REPO/.pixi/envs/scalapack/lib:${LD_LIBRARY_PATH:-}"
SP=$(ls -d "$REPO"/.pixi/envs/scalapack/lib/python3.*/site-packages 2>/dev/null | head -1)
if [[ -n "$SP" ]]; then
  export LD_LIBRARY_PATH="$SP/torch/lib:$SP/metatensor/lib:$SP/vesin/lib:$LD_LIBRARY_PATH"
fi
mkdir -p "$FW_LAUNCH_DIR"
cd "$REPO"
# Prefer gpu-scalapack so metatomic uses CUDA on the Terra GPU.
ENV=gpu-scalapack
[[ -d .pixi/envs/gpu-scalapack ]] || ENV=scalapack
cd "$REPO"
# FireWorks 2.x: paths come from FW_CONFIG_FILE (LAUNCHPAD_LOC / FWORKER_LOC).
export FW_CONFIG_FILE="$REPO/bench/fireworks/config/FW_config.yaml"
# Ensure GPU torch is first on LD_LIBRARY_PATH for PET-MAD.
if [[ -d .pixi/envs/gpu-scalapack ]]; then
  SPG=$(ls -d "$REPO"/.pixi/envs/gpu-scalapack/lib/python3.*/site-packages 2>/dev/null | head -1)
  export LD_LIBRARY_PATH="$REPO/.pixi/envs/gpu-scalapack/lib:${SPG:+$SPG/torch/lib:}$LD_LIBRARY_PATH"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
exec pixi run --manifest-path "$REPO/pixi.toml" -e "$ENV" \
  rlaunch rapidfire --nlaunches infinite
