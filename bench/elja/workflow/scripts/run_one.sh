#!/usr/bin/env bash
# Per-trial bench wrapper invoked by the run_one_trial Snakemake rule.
#
# Stages a clean env (libtorch + metatensor + vesin RPATHs, single-threaded
# BLAS / OMP), runs `mpirun -np <ranks> gprd <args>` from the repo root with a
# wall timer, then greps the log for Elapsed time / image evals / endpoint
# energy and writes the result as JSON next to the log.
set -euo pipefail

usage() {
    cat <<EOF >&2
Usage: $0 --repo PATH --build-dir DIR --pixi-env NAME \\
          --ranks N --system NAME --cfg NAME --trial T \\
          --log PATH --json PATH \\
          --sys-args "<...>" --cfg-flags "<...>" \\
          [--max-evals N] [--max-accurate-calls N] [--max-outer-iters N] \\
          [--max-internal-wall-s SECONDS] [--require-nonnegative-barriers]
EOF
    exit 2
}

REPO="" BUILD_DIR="" PIXI_ENV="" BIN_NAME="gprd" RANKS="" SYSTEM="" CFG="" TRIAL=""
LOG="" JSON="" SYS_ARGS="" CFG_FLAGS=""
MAX_EVALS="" MAX_ACCURATE_CALLS="" MAX_OUTER_ITERS=""
MAX_INTERNAL_WALL_S=""
REQUIRE_NONNEGATIVE_BARRIERS=0
PARITY_RC=125
PARITY_REASON=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)       REPO=$2; shift 2 ;;
        --build-dir)  BUILD_DIR=$2; shift 2 ;;
        --pixi-env)   PIXI_ENV=$2; shift 2 ;;
        --bin-name)   BIN_NAME=$2; shift 2 ;;
        --ranks)      RANKS=$2; shift 2 ;;
        --system)     SYSTEM=$2; shift 2 ;;
        --cfg)        CFG=$2; shift 2 ;;
        --trial)      TRIAL=$2; shift 2 ;;
        --log)        LOG=$2; shift 2 ;;
        --json)       JSON=$2; shift 2 ;;
        --sys-args)   SYS_ARGS=$2; shift 2 ;;
        --cfg-flags)  CFG_FLAGS=$2; shift 2 ;;
        --max-evals)  MAX_EVALS=$2; shift 2 ;;
        --max-accurate-calls) MAX_ACCURATE_CALLS=$2; shift 2 ;;
        --max-outer-iters) MAX_OUTER_ITERS=$2; shift 2 ;;
        --max-internal-wall-s) MAX_INTERNAL_WALL_S=$2; shift 2 ;;
        --require-nonnegative-barriers) REQUIRE_NONNEGATIVE_BARRIERS=1; shift ;;
        *) usage ;;
    esac
done

for v in REPO BUILD_DIR PIXI_ENV RANKS SYSTEM CFG TRIAL LOG JSON SYS_ARGS CFG_FLAGS; do
    [[ -z "${!v}" ]] && { echo "missing --$v" >&2; usage; }
done
for v in MAX_EVALS MAX_ACCURATE_CALLS MAX_OUTER_ITERS; do
    [[ -z "${!v}" || "${!v}" =~ ^[0-9]+$ ]] || {
        echo "--${v,,} must be a non-negative integer" >&2
        usage
    }
done
if [[ -n "$MAX_INTERNAL_WALL_S" && ! "$MAX_INTERNAL_WALL_S" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "--max-internal-wall-s must be a non-negative number" >&2
    usage
fi

mkdir -p "$(dirname "$LOG")" "$(dirname "$JSON")"
# Promote --log / --json to absolute paths BEFORE the cd "$REPO" below.
# The snakemake rule passes them relative to the orchestrator workdir
# (bench/elja/); without this, the cd would silently relocate them to
# the main repo's tree and snakemake's output-existence check fails.
LOG="$(readlink -f "$LOG")"
JSON="$(readlink -f "$JSON")"
RUN_WORK_DIR="$(dirname "$JSON")/work"
mkdir -p "$RUN_WORK_DIR"

cd "$REPO"

# The main repo manifest is a cheap guard that --repo points at the checkout
# containing the built Pixi env and binaries.
PIXI_MANIFEST="$REPO/pixi.toml"
if [[ ! -f "$PIXI_MANIFEST" ]]; then
    echo "main repo pixi manifest missing at $PIXI_MANIFEST" >&2; exit 5
fi

# Compose LD_LIBRARY_PATH by globbing the env's site-packages directly
# instead of importing torch. The login node's /lib64/libstdc++ is too old
# to load torch's _C extension, so any python -c "import torch" on the
# login node trips GLIBCXX. The glob produces the same path list either
# way; torch's minor-version subdirectory is the only sniff we need.
ENV_DIR="$REPO/.pixi/envs/$PIXI_ENV"
if [[ ! -d "$ENV_DIR" ]]; then
    echo "pixi env dir missing at $ENV_DIR; run pixi install -e $PIXI_ENV" >&2
    exit 6
fi
MPI_RUN="${MPI_RUN:-$ENV_DIR/bin/mpirun}"
if ! [[ -x "$MPI_RUN" ]]; then
    echo "mpirun not found at $MPI_RUN; run pixi install -e $PIXI_ENV" >&2
    exit 4
fi
PYVER=""
if [[ -d "$ENV_DIR/lib" ]]; then
    for py_dir in "$ENV_DIR"/lib/python3.??; do
        [[ -d "$py_dir" ]] || continue
        PYVER=${py_dir##*/}
        break
    done
fi
SP="$ENV_DIR/lib/${PYVER:-python}/site-packages"
TORCH_ABI=""
TORCH_VERSION_FILE="$SP/torch/version.py"
if [[ -f "$TORCH_VERSION_FILE" ]]; then
    TORCH_ABI=$(sed -n -E \
        "s/^__version__[[:space:]]*=[[:space:]]*['\"]([0-9]+\\.[0-9]+).*/\\1/p" \
        "$TORCH_VERSION_FILE" | head -1)
fi
LIB_PATHS=()
for sub in torch/lib metatensor/lib vesin/lib; do
    [[ -d "$SP/$sub" ]] && LIB_PATHS+=("$SP/$sub")
done
for pkg in metatensor metatomic; do
    pkg_torch_root="$SP/$pkg/torch"
    [[ -d "$pkg_torch_root" ]] || continue
    if [[ -z "$TORCH_ABI" ]]; then
        echo "torch ABI version not found in $TORCH_VERSION_FILE" >&2
        exit 7
    fi
    pkg_torch_lib="$pkg_torch_root/torch-$TORCH_ABI/lib"
    if [[ ! -d "$pkg_torch_lib" ]]; then
        echo "$pkg native library for torch-$TORCH_ABI missing at $pkg_torch_lib" >&2
        exit 7
    fi
    LIB_PATHS+=("$pkg_torch_lib")
done
# Subproject shared libraries built inside the build tree (readcon-core,
# readcon-db, ...) are not installed anywhere; RUNPATH entries minted with
# --enable-new-dtags do not propagate to dlopen'd dependents, so the
# loader needs the build-tree lib dirs explicitly.
if [[ -d "$REPO/$BUILD_DIR/subprojects" ]]; then
    while IFS= read -r so_dir; do
        LIB_PATHS+=("$so_dir")
    done < <(find "$REPO/$BUILD_DIR/subprojects" -name 'lib*.so*' \
                 -printf '%h\n' 2>/dev/null | sort -u)
fi
# Conda env's own libstdc++ must precede /lib64 so torch's _C loads.
LIB_PATHS=("$ENV_DIR/lib" "${LIB_PATHS[@]}")
LIB_DIRS=$(IFS=:; echo "${LIB_PATHS[*]}")
export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$ENV_DIR/bin${PATH:+:$PATH}"
# BLAS threads. Pinning these to 1 made sense while the belief was that
# MPI ranks parallelise the hot path; a live profile says otherwise (np=4
# put 92.8% of samples in MPI wait).
#
# The kernel that argument was measured against is gone. dsymv was 56% at
# np=1 only while the eigenreduction ran one-stage; the two-stage path now
# spends its time in dsbtrd's Givens rotations, and those thread poorly.
# Measured on the stable-basis eigensolve at n=2500, one cell alone on the
# node: 1 -> 3.47 s, 2 -> 2.96, 4 -> 6.05, 8 -> 7.62, 16 -> 9.67. Two
# threads is the only setting that beats one, and not by much.
#
# Default stays 1 so nothing changes unless a caller asks; the campaign
# passes cpus_per_task and gets that many, which is why cells are packed
# at two to three CPUs rather than given a share of the node.
GPR_BLAS_THREADS="${GPR_BLAS_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export OMP_NUM_THREADS="$GPR_BLAS_THREADS"
export OPENBLAS_NUM_THREADS="$GPR_BLAS_THREADS"
export MKL_NUM_THREADS="$GPR_BLAS_THREADS"
# libtorch stays single-threaded: the oracle is 5% of wall and its
# threads would contend with the reduction that is not.
export TORCH_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

BIN="$REPO/$BUILD_DIR/$BIN_NAME"
if [[ ! -x "$BIN" ]]; then
    echo "binary not found at $BIN; build it first" >&2
    exit 3
fi

# Diagnostic mirror of run.log on NFS, outside snakemake's output
# tracking so it survives --keep-incomplete=false rule failures. One
# file per (cell, slurm jobid) so concurrent jobs don't overwrite.
DIAG_DIR="$REPO/bench/elja/diag_logs"
mkdir -p "$DIAG_DIR"
DIAG_LOG="$DIAG_DIR/${SYSTEM}_${CFG}_np${RANKS}_trial${TRIAL}_job${SLURM_JOB_ID:-NA}.log"
: > "$LOG"
: > "$DIAG_LOG"
START_NS=""

latest_internal_wall() {
    grep -aoE 'Elapsed time:[[:space:]]*[0-9.]+' "$LOG" \
        | tail -1 | awk '{print $NF}' || true
}

elapsed_wall_s() {
    local end_ns=${1:-$(date +%s%N)}
    [[ -z "${START_NS:-}" ]] && return 1
    awk -v s="$START_NS" -v e="$end_ns" \
        'BEGIN{printf "%.3f", (e-s)/1e9}'
}

latest_gp_oie_outer_iters() {
    local value
    value=$(grep -aoE '\[gp_oie\][^\n]*outer=[0-9]+' "$LOG" \
            | tail -1 | grep -aoE 'outer=[0-9]+' \
            | grep -aoE '[0-9]+' || true)
    if [[ -n "${value:-}" ]]; then
        awk -v outer="$value" 'BEGIN { printf "%d\n", outer + 1 }'
    else
        printf 'null\n'
    fi
}

latest_evals() {
    local value
    value=$(grep -aoE 'Oracle calls:[[:space:]]*[0-9]+' "$LOG" \
            | tail -1 | grep -aoE '[0-9]+' || true)
    if [[ -z "${value:-}" ]]; then
        value=$(grep -aoE 'total number of image evaluations:[[:space:]]*[0-9]+' "$LOG" \
                | tail -1 | grep -aoE '[0-9]+' || true)
    fi
    if [[ -z "${value:-}" ]]; then
        value=$(grep -aoE 'Full-data rebuild: assemble observations n=[0-9]+' "$LOG" \
                | tail -1 | grep -aoE 'n=[0-9]+' \
                | grep -aoE '[0-9]+' || true)
    fi
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

latest_accurate_calls() {
    local value
    value=$(grep -aoE 'Accurate potential:[[:space:]]*[0-9.]+s across [0-9]+ calls' "$LOG" \
            | tail -1 | grep -aoE 'across [0-9]+ calls' \
            | grep -aoE '[0-9]+' || true)
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

latest_accurate_wall() {
    local value
    value=$(grep -aoE 'Accurate potential:[[:space:]]*[0-9.]+s' "$LOG" \
            | tail -1 | grep -aoE '[0-9.]+' || true)
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

latest_phase_wall() {
    local label=$1
    local value
    value=$(grep -aoE "${label}:[[:space:]]*[0-9.]+s" "$LOG" \
            | tail -1 | grep -aoE '[0-9.]+' || true)
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

latest_phase_calls() {
    local label=$1
    local value
    value=$(grep -aoE "${label}:[[:space:]]*[0-9.]+s across [0-9]+ calls" "$LOG" \
            | tail -1 | grep -aoE 'across [0-9]+ calls' \
            | grep -aoE '[0-9]+' || true)
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

# The same C / iostream defaultfloat token as tools/iostream_float.py.
iostream_float_token() {
    if [[ -n "${IOSTREAM_FLOAT_TOKEN:-}" ]]; then
        printf '%s\n' "$IOSTREAM_FLOAT_TOKEN"
        return
    fi
    local here root
    here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    root=$(cd "$here/../../../.." && pwd)
    IOSTREAM_FLOAT_TOKEN=$(sed -n 's/^IOSTREAM_FLOAT = r"\(.*\)"$/\1/p' \
        "$root/tools/iostream_float.py")
    if [[ -z "${IOSTREAM_FLOAT_TOKEN:-}" ]]; then
        printf 'iostream float token missing\n' >&2
        return 1
    fi
    printf '%s\n' "$IOSTREAM_FLOAT_TOKEN"
}

# Finite iostream token after a label, or null when that token is nan or inf.
# Returns 1 when the label is absent so a caller can fall through.
latest_labeled_float() {
    local label=$1
    local float_token value token lower
    float_token=$(iostream_float_token)
    value=$(grep -aoP "${label}:[[:space:]]*\\K${float_token}" "$LOG" \
            | tail -1 || true)
    if [[ -z "${value:-}" ]]; then
        printf 'null\n'
        return 1
    fi
    token=${value#+}
    token=${token#-}
    lower=$(printf '%s' "$token" | tr '[:upper:]' '[:lower:]')
    case "$lower" in
        nan|inf|infinity)
            printf 'null\n'
            return 2
            ;;
    esac
    printf '%s\n' "$value"
}

latest_endpoint() {
    local value
    # gprn reports a barrier; take that line first. Its dimer-refinement
    # stage also prints an absolute "Saddle energy (eV)", which is a total
    # energy and negative for every system here, so reading it as the
    # forward barrier fails the nonnegative-barrier gate on exactly the
    # cells that converged (baker_14_vinyl_alcohol: barrier 2.96291
    # against a 2.96286 reference, rejected on forward_eV=-4182.89).
    if [[ "$BIN_NAME" == "gprn" ]]; then
        # iostream defaultfloat prints 2, 0, 9e-05, and nan. A non-finite
        # token is a missing barrier. The following reads are a saddle
        # total energy and must not stand in for that line.
        local status=0
        value=$(latest_labeled_float 'Barrier energy \(eV\)') || status=$?
        if [[ "$status" -ne 1 ]]; then
            printf '%s\n' "$value"
            return
        fi
    fi
    # gprd paper summary reports the saddle energy itself.
    value=$(grep -aoE 'Saddle energy \(eV\):[[:space:]]*-?[0-9.]+' "$LOG" \
            | tail -1 | grep -aoE '\-?[0-9]+\.[0-9]+' || true)
    if [[ -n "${value:-}" ]]; then
        printf '%s\n' "$value"
        return
    fi
    value=$(grep -aoE '^-[0-9]+\.[0-9]+' "$LOG" | head -1 || true)
    if [[ -z "${value:-}" ]]; then
        value=$(grep -aoE 'Barrier energy \(eV\):[[:space:]]*-?[0-9.]+' "$LOG" \
                | tail -1 | grep -aoE '\-?[0-9]+\.[0-9]+' || true)
    fi
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

latest_reverse_barrier() {
    local value status=0
    value=$(latest_labeled_float 'Reverse barrier \(eV\)') || status=$?
    if [[ "$status" -eq 1 || -z "${value:-}" ]]; then
        printf 'null\n'
        return
    fi
    printf '%s\n' "$value"
}

latest_converged() {
    grep -aoE 'Converged: (yes|no)' "$LOG" \
        | tail -1 | awk '{print $2}' || true
}

latest_outer_iters() {
    local value
    if [[ "$BIN_NAME" == "gprn" && -z "$(latest_converged)" ]]; then
        value=$(latest_gp_oie_outer_iters)
        if [[ "$value" != "null" ]]; then
            printf '%s\n' "$value"
            return
        fi
    fi
    value=$(grep -aoE 'Outer relaxation iteration:[[:space:]]*[0-9]+' "$LOG" \
            | tail -1 | grep -aoE '[0-9]+' || true)
    [[ -n "${value:-}" ]] && printf '%s\n' "$value" || printf 'null\n'
}

parity_violation_reason() {
    local phase=${1:-final}
    local evals accurate_calls outer_iters internal_wall wall_s
    local barrier reverse_barrier
    if [[ -n "$MAX_EVALS" ]]; then
        evals=$(latest_evals)
        if [[ "$evals" != "null" && "$evals" -gt "$MAX_EVALS" ]]; then
            printf 'evals=%s exceeds max_evals=%s' "$evals" "$MAX_EVALS"
            return 0
        fi
    fi
    if [[ -n "$MAX_ACCURATE_CALLS" ]]; then
        accurate_calls=$(latest_accurate_calls)
        if [[ "$accurate_calls" != "null" && "$accurate_calls" -gt "$MAX_ACCURATE_CALLS" ]]; then
            printf 'accurate_calls=%s exceeds max_accurate_calls=%s' \
                "$accurate_calls" "$MAX_ACCURATE_CALLS"
            return 0
        fi
    fi
    if [[ -n "$MAX_OUTER_ITERS" ]]; then
        outer_iters=$(latest_outer_iters)
        if [[ "$outer_iters" != "null" && "$outer_iters" -gt "$MAX_OUTER_ITERS" ]]; then
            printf 'outer_iters=%s exceeds max_outer_iters=%s' \
                "$outer_iters" "$MAX_OUTER_ITERS"
            return 0
        fi
    fi
    if [[ -n "$MAX_INTERNAL_WALL_S" ]]; then
        internal_wall=$(latest_internal_wall)
        if [[ -n "${internal_wall:-}" ]] && awk -v v="$internal_wall" -v m="$MAX_INTERNAL_WALL_S" 'BEGIN { exit !(v > m) }'; then
            printf 'internal_wall_s=%s exceeds max_internal_wall_s=%s' \
                "$internal_wall" "$MAX_INTERNAL_WALL_S"
            return 0
        fi
        if [[ "$phase" == "running" && "$BIN_NAME" == "gprn" &&
              -z "$(latest_converged)" ]]; then
            wall_s=$(elapsed_wall_s || true)
            if [[ -n "${wall_s:-}" ]] && awk -v v="$wall_s" -v m="$MAX_INTERNAL_WALL_S" 'BEGIN { exit !(v > m) }'; then
                printf 'wall_external_s=%s exceeds max_internal_wall_s=%s' \
                    "$wall_s" "$MAX_INTERNAL_WALL_S"
                return 0
            fi
        fi
    fi
    if [[ "$REQUIRE_NONNEGATIVE_BARRIERS" -eq 1 &&
          "$BIN_NAME" == "gprn" && "$phase" == "final" &&
          "$(latest_converged)" == "yes" ]]; then
        barrier=$(latest_endpoint)
        reverse_barrier=$(latest_reverse_barrier)
        if [[ "$barrier" != "null" ]] &&
           awk -v v="$barrier" 'BEGIN { exit !(v < 0.0) }'; then
            printf 'negative_barrier forward_eV=%s reverse_eV=%s' \
                "$barrier" "$reverse_barrier"
            return 0
        fi
        if [[ "$reverse_barrier" != "null" ]] &&
           awk -v v="$reverse_barrier" 'BEGIN { exit !(v < 0.0) }'; then
            printf 'negative_barrier forward_eV=%s reverse_eV=%s' \
                "$barrier" "$reverse_barrier"
            return 0
        fi
    fi
    return 1
}

emit_json() {
    local rc=$1
    local end_ns=${2:-$(date +%s%N)}
    local wall_s internal_wall evals accurate_calls accurate_wall endpoint converged outer_iters
    local gp_optimize_wall gp_optimize_calls
    local gp_fixed_theta_refresh_wall gp_fixed_theta_refresh_calls
    local gp_predict_wall gp_predict_calls gp_mean_wall gp_mean_calls
    local gp_variance_wall gp_variance_calls gp_mode_wall gp_mode_calls
    local other_control_wall
    local gprn_partial_log=0

    [[ -z "${START_NS:-}" ]] && START_NS="$end_ns"
    wall_s=$(elapsed_wall_s "$end_ns")
    if [[ "$BIN_NAME" == "gprn" && -z "$(latest_converged)" ]]; then
        gprn_partial_log=1
    fi

    # Parsing. Prefer gprd's own "Elapsed time" line; fall back to the
    # wrapper wall timer. Partial logs from scheduler termination still
    # produce a record with null parsed fields.
    if [[ "$gprn_partial_log" -eq 1 ]]; then
        internal_wall=""
    else
        internal_wall=$(latest_internal_wall)
    fi
    [[ -z "${internal_wall:-}" ]] && internal_wall="$wall_s"

    # Parse oracle / endpoint from both gprd (dimer) and gprn (NEB) logs.
    # gprd writes 'total number of image evaluations: N' + an endpoint line
    # like '-7.18356'. gprn writes 'Oracle calls: N (neb=..., dimer=...)' +
    # 'Barrier energy (eV): X.YZ' + 'Converged: yes|no'.
    evals=$(latest_evals)
    accurate_calls=$(latest_accurate_calls)
    accurate_wall=$(latest_accurate_wall)
    gp_optimize_wall=$(latest_phase_wall "GP optimize")
    gp_optimize_calls=$(latest_phase_calls "GP optimize")
    gp_fixed_theta_refresh_wall=$(latest_phase_wall "GP fixed-theta refresh")
    gp_fixed_theta_refresh_calls=$(latest_phase_calls "GP fixed-theta refresh")
    gp_predict_wall=$(latest_phase_wall "GP predict")
    gp_predict_calls=$(latest_phase_calls "GP predict")
    gp_mean_wall=$(latest_phase_wall "mean")
    gp_mean_calls=$(latest_phase_calls "mean")
    gp_variance_wall=$(latest_phase_wall "variance")
    gp_variance_calls=$(latest_phase_calls "variance")
    gp_mode_wall=$(latest_phase_wall "GP mode")
    gp_mode_calls=$(latest_phase_calls "GP mode")
    other_control_wall=$(latest_phase_wall "Search control / geometry")
    if [[ "$other_control_wall" == "null" ]]; then
        other_control_wall=$(latest_phase_wall "Other/control")
    fi
    endpoint=$(latest_endpoint)

    # NEB-only: capture convergence + outer iter count for the summary.
    converged=$(latest_converged)
    outer_iters=$(latest_outer_iters)

    # Emit JSON. Stick to plain printf to avoid pulling in python on every job.
    {
        printf '{'
        printf '"system":"%s",' "$SYSTEM"
        printf '"config":"%s",' "$CFG"
        printf '"ranks":%s,' "$RANKS"
        printf '"trial":%s,' "$TRIAL"
        printf '"wall_external_s":%s,' "$wall_s"
        printf '"wall_internal_s":%s,' "$internal_wall"
        printf '"evals":%s,' "${evals:-null}"
        printf '"accurate_calls":%s,' "${accurate_calls:-null}"
        printf '"accurate_wall_s":%s,' "${accurate_wall:-null}"
        printf '"gp_optimize_wall_s":%s,' "${gp_optimize_wall:-null}"
        printf '"gp_optimize_calls":%s,' "${gp_optimize_calls:-null}"
        printf '"gp_fixed_theta_refresh_wall_s":%s,' "${gp_fixed_theta_refresh_wall:-null}"
        printf '"gp_fixed_theta_refresh_calls":%s,' "${gp_fixed_theta_refresh_calls:-null}"
        printf '"gp_predict_wall_s":%s,' "${gp_predict_wall:-null}"
        printf '"gp_predict_calls":%s,' "${gp_predict_calls:-null}"
        printf '"gp_mean_wall_s":%s,' "${gp_mean_wall:-null}"
        printf '"gp_mean_calls":%s,' "${gp_mean_calls:-null}"
        printf '"gp_variance_wall_s":%s,' "${gp_variance_wall:-null}"
        printf '"gp_variance_calls":%s,' "${gp_variance_calls:-null}"
        printf '"gp_mode_wall_s":%s,' "${gp_mode_wall:-null}"
        printf '"gp_mode_calls":%s,' "${gp_mode_calls:-null}"
        printf '"other_control_wall_s":%s,' "${other_control_wall:-null}"
        printf '"endpoint_eV":%s,' "${endpoint:-null}"
        if [[ -n "${converged:-}" ]]; then
            printf '"converged":"%s",' "$converged"
        fi
        if [[ -n "${outer_iters:-}" ]]; then
            printf '"outer_iters":%s,' "$outer_iters"
        fi
        printf '"rc":%s,' "$rc"
        if [[ -n "${PARITY_REASON:-}" ]]; then
            printf '"parity_reason":"%s",' "$PARITY_REASON"
        fi
        printf '"hostname":"%s",' "$(hostname)"
        printf '"slurm_jobid":"%s"' "${SLURM_JOB_ID:-NA}"
        printf '}\n'
    } > "$JSON"
}

RUN_PID=""
handle_termination() {
    trap - TERM INT
    if [[ -n "${RUN_PID:-}" ]]; then
        kill -TERM "-$RUN_PID" 2>/dev/null || true
        kill -TERM "$RUN_PID" 2>/dev/null || true
        wait "$RUN_PID" 2>/dev/null || true
    fi
    emit_json 124 "$(date +%s%N)"
    exit 124
}
trap handle_termination TERM INT

# Snakemake's slurm executor wraps the rule shell in 'srun -n 1
# --cpus-per-task=C python -m snakemake' which overrides the
# step-scoped SLURM_NTASKS and SLURM_TASKS_PER_NODE to 1. PRRTE
# (mpirun's runtime) reads those to size the available slots, sees
# 1, and rejects any mpirun -np>1 launch with the 'number of slots
# available' error. The parent sbatch allocation actually reserved
# N tasks (rule resources.tasks=N); we just need to expose that to
# PRRTE. Override the step-scoped values to the rule's wildcard
# rank count.
export SLURM_NTASKS=$RANKS
export SLURM_TASKS_PER_NODE=$RANKS
unset SLURM_STEP_NUM_TASKS SLURM_NPROCS

START_NS=$(date +%s%N)
# Run with the resolved Pixi env on PATH/LD_LIBRARY_PATH so the binary's
# runtime deps (libtorch ABI, MPI libs) match what was used at build time.
# setsid keeps child MPI ranks in a killable process group.
set +e
export MPI_RUN PIXI_MANIFEST PIXI_ENV RANKS BIN SYS_ARGS CFG_FLAGS LOG DIAG_LOG
export RUN_WORK_DIR
setsid bash -c '
    cd "$RUN_WORK_DIR"
    {
        if [[ "$RANKS" == "1" ]]; then
            "$BIN" $SYS_ARGS $CFG_FLAGS
        elif [[ -n "${SLURM_JOB_ID:-}" && -z "${RUN_ONE_FORCE_MPIRUN:-}" ]]; then
            srun --nodes=1 --ntasks="$RANKS" --cpus-per-task=1 --overlap \
                --export=ALL "$BIN" $SYS_ARGS $CFG_FLAGS
        else
            OMPI_MCA_btl='\''^ofi'\'' "$MPI_RUN" -np "$RANKS" \
                -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
                -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS \
                -x TORCH_NUM_THREADS -x GPR_BLAS_THREADS \
                -x HDF5_USE_FILE_LOCKING \
                -x GPR_NO_PC -x GPR_PC -x GPR_PC_ALPHA -x GPR_TRACE_LS \
                -x GPR_FORCE_SERIAL_DUAL -x GPR_INTERNAL_TRUST -x GPR_COND_CAP \
                "$BIN" $SYS_ARGS $CFG_FLAGS
        fi
    } 2>&1 | tee "$LOG" >"$DIAG_LOG"
    exit "${PIPESTATUS[0]}"
' &
RUN_PID=$!
while kill -0 "$RUN_PID" 2>/dev/null; do
    if reason=$(parity_violation_reason running); then
        PARITY_REASON=$reason
        printf 'parity guard: %s\n' "$reason" | tee -a "$LOG" >> "$DIAG_LOG"
        kill -TERM "-$RUN_PID" 2>/dev/null || true
        kill -TERM "$RUN_PID" 2>/dev/null || true
        sleep 1
        kill -KILL "-$RUN_PID" 2>/dev/null || true
        kill -KILL "$RUN_PID" 2>/dev/null || true
        RUN_PID=""
        set -e
        END_NS=$(date +%s%N)
        # Parity-screened runs are benchmark records, not incomplete files.
        emit_json "$PARITY_RC" "$END_NS"
        exit 0
    fi
    sleep "${PARITY_POLL_SECONDS:-1}"
done
wait "$RUN_PID"
RC=$?
RUN_PID=""
set -e
END_NS=$(date +%s%N)
if reason=$(parity_violation_reason final); then
    PARITY_REASON=$reason
    printf 'parity guard: %s\n' "$reason" | tee -a "$LOG" >> "$DIAG_LOG"
    emit_json "$PARITY_RC" "$END_NS"
    exit 0
fi
emit_json "$RC" "$END_NS"

# Non-zero rc propagates so Snakemake marks the job failed. Parity-screened
# runs exit from the monitor with rc=125 in JSON because they are complete
# benchmark records. gprn returns rc=2 for a clean non-converged optimization;
# keep that status in the JSON but preserve the benchmark row.
if [[ "$BIN_NAME" == "gprn" && "$RC" -eq 2 ]]; then
    exit 0
fi
exit "$RC"
