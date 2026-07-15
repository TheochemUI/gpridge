# FireWorks driver for Baker GP-OCI-OIE-NEB on rg.terra (GPU)

Uses [FireWorks](https://materialsproject.github.io/fireworks/) instead of ad-hoc SSH loops.

The benchmark identity and pass criteria are defined in
[`bench/BAKER24_CONTRACT.org`](../BAKER24_CONTRACT.org).

## Layout

| file | role |
|------|------|
| `config/my_launchpad.yaml` | MongoDB LaunchPad (Terra localhost:27017) |
| `config/my_fworker.yaml` | GPU worker (`rgam5terra-gpu`, category `baker_gpu`) |
| `config/FW_config.yaml` | Default paths for `lpad` / `rlaunch` |
| `scripts/baker_firetasks.py` | `GprnBakerNebTask` Firetask |
| `scripts/add_baker24_workflow.py` | Add 24-cell workflow (pass1/pass2) |
| `scripts/terra_setup.sh` | Mongo + pixi + reset LaunchPad on Terra |
| `scripts/terra_worker.sh` | `rlaunch rapidfire` on Terra GPU |

## Baker reference controls (per cell)

`--nimages 8`, `--converged-force 0.05`, `--device cuda`, raw PET-MAD
v1.1.0 forces, S-IDPP, and the energy-weighted spring bounds from the
versioned Baker baseline. GP-OIE uses MAP+SCG+LOO, HS-SVD, TPE acquisition,
and deterministic provider execution. Fixed-point and hook reparameterization
default off because they are not part of the reference OCINEB calculation.

## Operator flow (on rg.terra)

```bash
# once
bash bench/fireworks/scripts/terra_setup.sh

# submit workflows (laptop or terra, with FW_CONFIG_FILE set)
export FW_CONFIG_FILE=$PWD/bench/fireworks/config/FW_config.yaml
pixi run -e scalapack python bench/fireworks/scripts/add_baker24_workflow.py --pass pass1
pixi run -e scalapack python bench/fireworks/scripts/add_baker24_workflow.py --pass pass2

# worker on terra (GPU)
bash bench/fireworks/scripts/terra_worker.sh
```

Summaries land under `fw_data/launches/<fw_id>/` and are aggregated with
`scripts/summarize_launches.py` into `TERRA_BAKER24*.txt` for the goal scratch.
