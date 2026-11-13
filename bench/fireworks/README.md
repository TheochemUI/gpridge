# FireWorks driver for Baker GP-OCI-OIE-NEB on a GPU workstation

Uses [FireWorks](https://materialsproject.github.io/fireworks/) instead of ad-hoc SSH loops.

The benchmark identity and pass criteria are defined in
[`bench/BAKER24_CONTRACT.org`](../BAKER24_CONTRACT.org).

## Layout

| file | role |
|------|------|
| `config/my_launchpad.yaml` | MongoDB LaunchPad (Terra localhost:27017) |
| `config/my_fworker.yaml` | GPU worker (`baker-gpu-worker`, category `baker_gpu`) |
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

## Operator flow (on the workstation)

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

Each cell writes `run.log`, `summary.txt`, and `summary.json` under
`$FW_LAUNCH_DIR/<pass_id>_<label>/`. The JSON record contains the exact argv,
source and algorithm revisions, runtime-library hashes, rgpot revision, input
hashes, timestamps, and result metrics.

Aggregate a pass into both the human scoreboard and the machine-readable
campaign manifest:

```bash
pixi run -e python python bench/fireworks/scripts/summarize_launches.py \
  --launches "$FW_LAUNCH_DIR" \
  --pass pass1 \
  --output bench/fireworks/results/pass1.score.txt \
  --json-output bench/fireworks/results/pass1.manifest.json
```

Manifest generation rejects mixed normalized argv, source/runtime provenance,
or input contracts. The normalized argv retains every algorithm option while
replacing only the executable, endpoint, and model paths. Versioned campaign
records and their interpretation live in [`results/`](results/README.md).

Index the complete Baker launch history, including directories where execution
ended before `summary.json` was written:

```bash
pixi run -e python python bench/fireworks/scripts/index_campaign_runs.py \
  --launches "$FW_LAUNCH_DIR" \
  --output bench/fireworks/results/baker_campaign_runs.json
```

The ledger selects attempts using the canonical labels in
`bench_data/baker/manifest.json`, independent of campaign naming. It embeds
every available summary verbatim and records SHA-256 hashes and sizes for
`summary.json`, `summary.txt`, and `run.log`. Use homogeneous per-pass manifests
for acceptance scoring and the ledger for diagnostic-run provenance.
