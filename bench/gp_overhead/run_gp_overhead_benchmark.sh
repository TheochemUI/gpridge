#!/usr/bin/env bash
set -euo pipefail

base_sha="d715acb8d1e7de67db27cb1cce37649810400d1c"
if [ "$(git rev-parse HEAD)" != "$base_sha" ]; then
  echo "expected HEAD $base_sha" >&2
  exit 2
fi

repo_root="$(pwd)"
runs_dir="${5:-runs}"
zenodo="${1:?usage: run_gp_overhead_benchmark.sh <zenodo-root> [prefix] [core] [perf-bin] [runs-dir] [build-dir]}"
prefix="${2:-$repo_root/.pixi/envs/scalapack}"
core="${3:-0}"
perf_bin="${4:-perf}"
build_dir="${6:-build-d715acb8d}"

mkdir -p "$runs_dir"

if [ ! -x "$build_dir/gprn" ]; then
  echo "missing executable: $build_dir/gprn" >&2
  exit 2
fi

cat > "$runs_dir/gprn-evidence-false" <<EOF
#!/bin/sh
exec "\$(dirname "\$0")/../$build_dir/gprn" \\
  --gp-evidence-refit-trigger false "\$@"
EOF
cat > "$runs_dir/gprn-evidence-true" <<EOF
#!/bin/sh
exec "\$(dirname "\$0")/../$build_dir/gprn" \\
  --gp-evidence-refit-trigger true "\$@"
EOF
chmod +x "$runs_dir/gprn-evidence-false" "$runs_dir/gprn-evidence-true"

python3 bench/determinism/run_uma_cells.py \
  --gprn "$runs_dir/gprn-evidence-false" \
  --out "$runs_dir/profile-default" --csv "$runs_dir/profile-default.csv" \
  --label profile-default --core "$core" --max-wall-seconds 600 \
  --zenodo "$zenodo" --prefix "$prefix" \
  --only baker/01_hcn birkholz/16_oxirane birkholz/11_grignard

python3 bench/determinism/run_uma_cells.py \
  --gprn "$runs_dir/gprn-evidence-true" \
  --out "$runs_dir/profile-optin" --csv "$runs_dir/profile-optin.csv" \
  --label profile-optin --core "$core" --max-wall-seconds 600 \
  --zenodo "$zenodo" --prefix "$prefix" \
  --only baker/01_hcn birkholz/16_oxirane birkholz/11_grignard

cat > "$runs_dir/gprn-perf-default" <<EOF
#!/bin/sh
exec "$perf_bin" record --call-graph dwarf -o perf.data -- \\
  "\$(dirname "\$0")/../$build_dir/gprn" \\
  --gp-evidence-refit-trigger false "\$@"
EOF
cat > "$runs_dir/gprn-perf-optin" <<EOF
#!/bin/sh
exec "$perf_bin" record --call-graph dwarf -o perf.data -- \\
  "\$(dirname "\$0")/../$build_dir/gprn" \\
  --gp-evidence-refit-trigger true "\$@"
EOF
chmod +x "$runs_dir/gprn-perf-default" "$runs_dir/gprn-perf-optin"

for arm in default optin; do
  python3 bench/determinism/run_uma_cells.py \
    --gprn "$runs_dir/gprn-perf-$arm" \
    --out "$runs_dir/perf-$arm" --csv "$runs_dir/perf-$arm.csv" \
    --label "perf-$arm" --core "$core" --max-wall-seconds 600 \
    --zenodo "$zenodo" --prefix "$prefix" \
    --only baker/01_hcn birkholz/16_oxirane birkholz/11_grignard
done

for arm in default optin; do
  for cell in baker/01_hcn birkholz/16_oxirane birkholz/11_grignard; do
    "$perf_bin" report --stdio -i "$runs_dir/perf-$arm/$cell/perf.data" \
      > "$runs_dir/perf-$arm/$cell/perf-report.txt"
  done
done

for rep in 1 2; do
  python3 bench/determinism/run_uma_cells.py \
    --gprn "$runs_dir/gprn-evidence-false" \
    --out "$runs_dir/control-r$rep" --csv "$runs_dir/control-r$rep.csv" \
    --label "control-r$rep" --core "$core" --max-wall-seconds 600 \
    --zenodo "$zenodo" --prefix "$prefix"
done
python3 bench/determinism/compare.py \
  "$runs_dir/control-r1.csv" "$runs_dir/control-r2.csv" \
  | tee "$runs_dir/control-compare.txt"

for seed in 0 1 2 3 4 5; do
  if [ $((seed % 2)) -eq 0 ]; then
    arms="default optin"
  else
    arms="optin default"
  fi
  for arm in $arms; do
    if [ "$arm" = default ]; then
      gprn="$runs_dir/gprn-evidence-false"
    else
      gprn="$runs_dir/gprn-evidence-true"
    fi
    python3 bench/determinism/perturb_uma_cells.py \
      --gprn "$gprn" --scales bench/determinism/scales.json --seed "$seed" \
      --out "$runs_dir/$arm-s$seed" --csv "$runs_dir/$arm-s$seed.csv" \
      --label "$arm-s$seed" --core "$core" \
      --zenodo "$zenodo" --prefix "$prefix"
  done
done

python3 bench/determinism/compare_perturbed.py \
  --base "$runs_dir"/default-s?.csv --candidate "$runs_dir"/optin-s?.csv \
  --json "$runs_dir/compare_perturbed.json" \
  | tee "$runs_dir/compare_perturbed.txt"
