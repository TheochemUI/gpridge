#!/usr/bin/env bash
# FireWorks GPU worker on rg.terra — pulls category baker_gpu rockets.
set -euo pipefail
REPO="${GPR_OPTIM_ROOT:-$HOME/Git/Github/TheochemUI/gpr_optim}"
export PATH="${HOME}/.pixi/bin:${PATH}"
export FW_CONFIG_FILE="$REPO/bench/fireworks/config/FW_config.yaml"
export FW_LAUNCH_DIR="${FW_LAUNCH_DIR:-$HOME/fw_data/launches}"
# So LaunchPad can deserialize GprnBakerNebTask from stored fireworks.
export PYTHONPATH="$REPO/bench/fireworks/scripts${PYTHONPATH:+:$PYTHONPATH}"
# Runtime libs for copied gprn (build-terra-gpu + pixi + CUDA torch).
export LD_LIBRARY_PATH="$REPO/build-terra-gpu:$REPO/build-terra-gpu/subprojects/rgpot/CppCore/rgpot/MetatomicPot:$REPO/build-terra-gpu/subprojects/rgpot/CppCore/rgpot/CuH2:$REPO/build-terra-gpu/subprojects/rgpot/CppCore/rgpot/LennardJones:${HOME}/.pixi/envs/scalapack/lib:${LD_LIBRARY_PATH:-}"
SP=$(ls -d "$REPO"/.pixi/envs/scalapack/lib/python3.*/site-packages 2>/dev/null | head -1)
if [[ -n "$SP" ]]; then
  export LD_LIBRARY_PATH="$SP/torch/lib:$SP/metatensor/lib:$SP/vesin/lib:$LD_LIBRARY_PATH"
fi
mkdir -p "$FW_LAUNCH_DIR"
cd "$REPO"
ENV=scalapack
[[ -d .pixi/envs/gpu-scalapack ]] && ENV=gpu-scalapack
cd "$REPO"
# FireWorks 2.x: paths come from FW_CONFIG_FILE (LAUNCHPAD_LOC / FWORKER_LOC), not -l/-w.
export FW_CONFIG_FILE="$REPO/bench/fireworks/config/FW_config.yaml"
exec pixi run --manifest-path "$REPO/pixi.toml" -e "$ENV" \
  rlaunch rapidfire --nlaunches infinite
