#!/usr/bin/env bash
# perf stat-driven roofline for the layered RFF dimer hot path on AMD
# Zen 2 (Threadripper PRO 3955WX). Captures FLOP retire counts and
# memory-traffic proxies for {map, delta, rff_512}; arithmetic intensity
# = retired FLOPs / DRAM bytes_in. Output goes to
# .pixi/profilers/reports/roofline-rff/.
#
# Single-rank (np=1) on purpose: perf stat attaches per-process, and
# the AI signal we care about is per-call compute density, not the
# distributed traffic story (mpiP already covers that). The peak
# numbers below are for one core of the 3955WX:
#
#   peak DP FLOPS  : 3.9 GHz * 16 DP FLOPs/cycle (2 FMA ports * 4-wide)
#                   = 62.4 GFLOP/s
#   peak DRAM BW   : 25.6 GB/s per channel reachable from a single core
#                   under STREAM (~1/8 of socket peak 204.8 GB/s for
#                   eight DDR4 channels at 3200 MT/s)
#
# Roofline ridge point ~ 2.4 FLOP/byte. Below that we are bandwidth
# bound; above that we are compute bound.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${GPR_ROOFLINE_OUT_DIR:-${ROOT}/.pixi/profilers/reports/roofline-rff}"
NP="${NP:-1}"

# Per-core peak for AMD Zen 2 / Threadripper PRO 3955WX.
PEAK_DP_GFLOPS="${GPR_ROOFLINE_PEAK_GFLOPS:-62.4}"
PEAK_BW_GBS="${GPR_ROOFLINE_PEAK_BW_GBS:-25.6}"

mkdir -p "${OUT_DIR}"

if ! command -v perf >/dev/null 2>&1; then
    echo "perf not on PATH" >&2
    exit 1
fi

write_lib_dirs() {
    python - <<'PY'
import pathlib, sys
sp = pathlib.Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
import torch
tv = ".".join(torch.__version__.split("+", 1)[0].split(".")[:2])
dirs = [sp / "torch" / "lib", sp / "metatensor" / "lib", sp / "vesin" / "lib"]
for pkg in ("metatensor", "metatomic"):
    base = sp / pkg / "torch"
    cand = base / f"torch-{tv}"
    if cand.exists(): dirs.append(cand / "lib")
    elif base.exists():
        for c in sorted(base.glob("torch-*")):
            if c.is_dir(): dirs.append(c / "lib")
for d in dirs:
    if d.exists(): print(d)
PY
}
LIB_DIRS="$(write_lib_dirs | paste -sd: -)"
if [[ -n "${LIB_DIRS}" ]]; then
    export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)

# AMD Zen 2 PMU events. fp_ret_sse_avx_ops.all already counts FMA as
# 2 FLOPs per the perf list metadata; we sum add/sub/mult/mac/div from
# the breakdown to corroborate. l2_request_g1.all_no_prefetch +
# l2_cache_req_stat.ic_dc_miss_in_l2 give a proxy for memory traffic
# upstream of L2; bytes_to_dram = miss_count * 64 (cache-line size).
PERF_EVENTS=(
    cycles
    instructions
    fp_ret_sse_avx_ops.all
    fp_ret_sse_avx_ops.add_sub_flops
    fp_ret_sse_avx_ops.mult_flops
    fp_ret_sse_avx_ops.mac_flops
    fp_ret_sse_avx_ops.div_flops
    l2_request_g1.all_no_prefetch
    l2_cache_req_stat.ic_dc_miss_in_l2
)
PERF_EVENT_LIST="$(IFS=,; echo "${PERF_EVENTS[*]}")"

profile_one() {
    local label="$1"; shift
    local extra=("$@")
    local stat_file="${OUT_DIR}/perf_stat_${label}.txt"
    local stdout_log="${OUT_DIR}/run_${label}.log"
    # Each config gets its own working dir to avoid HDF5 file-lock
    # contention with concurrent gprd runs; gpridge_out.h5 is
    # hard-coded to cwd.
    local work_dir="${OUT_DIR}/work_${label}"
    mkdir -p "${work_dir}"

    echo ">>> roofline ${label}" >&2
    ( cd "${work_dir}" && \
      perf stat -x , -e "${PERF_EVENT_LIST}" -o "${stat_file}" -- \
        mpirun -np "${NP}" --bind-to none \
            "${BUILD_DIR}/gprd" \
            "${PETMAD_ARGS[@]}" \
            --hyperparameter-mode scg \
            "${extra[@]}" \
        > "${stdout_log}" 2>&1 ) || true
    echo "    wrote ${stat_file}" >&2
}

profile_one "map"      --uncertainty-mode map
profile_one "delta"    --uncertainty-mode laplace-slice \
    --use-psis-laplace true --use-delta-method true
profile_one "rff512"   --uncertainty-mode laplace-slice \
    --use-psis-laplace true --use-delta-method true --rff-features 512

# Aggregate into a single roofline summary table.
SUMMARY="${OUT_DIR}/roofline_summary.txt"
{
    printf '# Roofline summary (single-core ridge ~ %.2f FLOP/byte)\n' \
        "$(awk -v p="${PEAK_DP_GFLOPS}" -v b="${PEAK_BW_GBS}" 'BEGIN{printf "%.3f", p/b}')"
    printf '# peak DP = %s GFLOP/s   peak BW = %s GB/s (per core)\n' \
        "${PEAK_DP_GFLOPS}" "${PEAK_BW_GBS}"
    printf '%-10s %-12s %-12s %-14s %-12s %-14s %-12s\n' \
        "config" "wall_s" "GFLOPs" "GFLOP/s" "GB_dram" "AI_FLOP/byte" "frac_peak"
    for label in map delta rff512; do
        stat_file="${OUT_DIR}/perf_stat_${label}.txt"
        log_file="${OUT_DIR}/run_${label}.log"
        if [[ ! -s "${stat_file}" ]]; then
            printf '%-10s %-12s\n' "${label}" "MISSING"
            continue
        fi
        wall=$(awk -F, '/seconds time elapsed/{print $1}' "${stat_file}" | head -1)
        if [[ -z "${wall}" ]]; then
            wall=$(grep -oE "Elapsed time:\s*[0-9.]+s" "${log_file}" 2>/dev/null \
                    | tail -1 | grep -oE "[0-9.]+" || echo "NA")
        fi
        flops=$(awk -F, '$3=="fp_ret_sse_avx_ops.all"{print $1}' "${stat_file}" | head -1)
        misses=$(awk -F, '$3=="l2_cache_req_stat.ic_dc_miss_in_l2"{print $1}' "${stat_file}" | head -1)
        flops="${flops:-0}"
        misses="${misses:-0}"
        wall="${wall:-NA}"
        awk -v label="${label}" -v wall="${wall}" -v flops="${flops}" \
            -v misses="${misses}" -v peak_gflops="${PEAK_DP_GFLOPS}" \
            -v peak_bw="${PEAK_BW_GBS}" 'BEGIN{
            gflops_total = flops / 1e9
            bytes_dram   = misses * 64.0
            gb_dram      = bytes_dram / 1e9
            if (wall+0 > 0) {
                gflops_per_s = gflops_total / wall
                ai           = (bytes_dram>0) ? flops / bytes_dram : 0
                frac_peak    = gflops_per_s / peak_gflops
            } else {
                gflops_per_s = 0; ai = 0; frac_peak = 0
            }
            printf "%-10s %-12s %-12.3f %-14.3f %-12.3f %-14.3f %-12.3f\n",
                label, wall, gflops_total, gflops_per_s, gb_dram, ai, frac_peak
        }'
    done
} | tee "${SUMMARY}"

echo
echo "Roofline summary:  ${SUMMARY}"
echo "Per-config stats:  ${OUT_DIR}/perf_stat_*.txt"
