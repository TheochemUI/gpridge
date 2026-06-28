#!/usr/bin/env bash
# FireWorks GPU worker on rg.terra — pulls category baker_gpu rockets.
set -euo pipefail
REPO="${GPR_OPTIM_ROOT:-$HOME/Git/Github/TheochemUI/gpr_optim}"
export PATH="${HOME}/.pixi/bin:${PATH}"
export FW_CONFIG_FILE="$REPO/bench/fireworks/config/FW_config.yaml"
export FW_LAUNCH_DIR="${FW_LAUNCH_DIR:-$HOME/fw_data/launches}"
mkdir -p "$FW_LAUNCH_DIR"
cd "$REPO"
# Activate scalapack/gpu env for fireworks + CUDA torch when present
ENV=scalapack
[[ -d .pixi/envs/gpu-scalapack ]] && ENV=gpu-scalapack
exec pixi run -e "$ENV" rlaunch rapidfire --nlaunches infinite
