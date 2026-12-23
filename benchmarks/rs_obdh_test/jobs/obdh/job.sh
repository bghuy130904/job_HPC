#!/bin/bash
#SBATCH --job-name=obdh_rs_obdh_test
#SBATCH --output=/data/giahuy/Result/OBDH/rs_obdh_test/_output/curve_%A_%a.out
#SBATCH --error=/data/giahuy/Result/OBDH/rs_obdh_test/_error/curve_%A_%a.err
#SBATCH --partition=Bigmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=1
#SBATCH --mem=50G
#SBATCH --time=48:00:00
#SBATCH --array=0-2%2
set -euo pipefail

# Keep the driver log and calculation output in the same OUTPUT_DIR.
for argument in "$@"; do
    case "$argument" in
        --outdir|--outdir=*|--system|--system=*|--methods|--methods=*)
            printf 'Use OUTPUT_DIR for the result directory. The job assigns systems and methods.\n' >&2
            exit 2 ;;
    esac
done
CODE_ROOT="${CODE_ROOT:-/home/giahuy/Code/job}"
# Private scratch per job/task on the shared /data filesystem.
SCRATCH_ROOT="${SCRATCH_ROOT:-/data/giahuy/pyscf_tmp/rs_obdh_test}"
# Each worker owns its HDF5 scratch files.
export HDF5_USE_FILE_LOCKING=FALSE
INPUT_FILE="$CODE_ROOT/benchmarks/rs_obdh_test/methods/obdh/calc_OBDH_standard.py"
INPUT_JSON="$CODE_ROOT/benchmarks/rs_obdh_test/inputs/stretch_inputs.json"
RESULT_ROOT="${RESULT_ROOT:-/data/giahuy/Result/benchmark-layout-v1/OBDH/rs_obdh_test}"
if [[ "${RS_HIERARCHY:-0}" == 1 && "${RS_CORR_SCAN:-0}" == 1 ]]; then
    printf 'Select RS_HIERARCHY or RS_CORR_SCAN, not both.\n' >&2
    exit 2
fi
if [[ "${RS_HIERARCHY:-0}" == 1 ]]; then
    INPUT_FILE="$CODE_ROOT/benchmarks/rs_obdh_test/methods/obdh/bench_RS_hierarchy.py"
    ARRAY_SPEC="${ARRAY_SPEC:-3-4%2}"
elif [[ "${RS_CORR_SCAN:-0}" == 1 ]]; then
    INPUT_FILE="$CODE_ROOT/benchmarks/rs_obdh_test/methods/obdh/scan_RS_correlation.py"
    ARRAY_SPEC="${ARRAY_SPEC:-3-4%2}"
else
    ARRAY_SPEC="${ARRAY_SPEC:-0-2%2}"
fi

if [[ "${1:-}" == "--submit" ]]; then
    shift
    export RESULT_ROOT CODE_ROOT SCRATCH_ROOT
    mkdir -p "$RESULT_ROOT/_output" "$RESULT_ROOT/_error"
    exec sbatch --export=ALL --array="$ARRAY_SPEC" --job-name=obdh_rs_obdh_test \
        --output="$RESULT_ROOT/_output/curve_%A_%a.out" \
        --error="$RESULT_ROOT/_error/curve_%A_%a.err" "$0" "$@"
fi
if [[ "${1:-}" == "--merge" ]]; then
    shift
    : "${OUTPUT_DIR:?Set OUTPUT_DIR to the completed array result directory.}"
    module load python3.9
    source "${PYCMF_V1_VENV:-/home/giahuy/.venv}/bin/activate" || exit 1
    unset PYTHONPATH
    exec python -u "$INPUT_FILE" --outdir "$OUTPUT_DIR" --merge "$@" \
        >> "$OUTPUT_DIR/merge.txt" 2>&1
fi
if [[ -z "${SLURM_JOB_ID:-}" || ! "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-4]$ ]]; then
    printf 'Use: bash %s --submit (run) or --merge (report)\n' "$0" >&2
    exit 2
fi

SYS=(He2_plus OH FH He2 Ne2)
S=${SYS[$SLURM_ARRAY_TASK_ID]}
if [[ ( "${RS_CORR_SCAN:-0}" == 1 || "${RS_HIERARCHY:-0}" == 1 ) && "$S" != He2 && "$S" != Ne2 ]]; then
    printf 'RS correlation scan and hierarchy support He2 and Ne2 only.\n' >&2
    exit 2
fi
METHODS=(obdh lc_obdh rs_obdh)
if [[ "$S" != OH && "$S" != FH ]]; then
    METHODS+=(lc_obdh_lr_corr lc_obdh_sr_lyp)
fi
OUTPUT_DIR="${OUTPUT_DIR:-$RESULT_ROOT/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}"

start=$(date +%s)
mkdir -p "$OUTPUT_DIR"
OUTPUT_FILE="$OUTPUT_DIR/curve_$S.txt"
printf 'START %s job=%s task=%s host=%s\nCode: %s\nInput: %s\nSystem: %s\nOutput: %s\nLoading Python environment...\n' \
    "$(date -Is)" "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)" \
    "$INPUT_FILE" "$INPUT_JSON" "$S" "$OUTPUT_DIR" >> "$OUTPUT_FILE"
TASK_TMP_ROOT="$SCRATCH_ROOT/$SLURM_JOB_ID/$SLURM_ARRAY_TASK_ID"
mkdir -p "$TASK_TMP_ROOT"
JOB_TMP_DIR=$(mktemp -d "$TASK_TMP_ROOT/run.XXXXXXXX")
trap 'if [[ "${KEEP_TMP:-0}" != 1 && "$JOB_TMP_DIR" == "$TASK_TMP_ROOT"/run.* ]]; then rm -rf -- "$JOB_TMP_DIR"; fi' EXIT
export TMPDIR="$JOB_TMP_DIR"
export PYSCF_TMPDIR="$TMPDIR"
printf 'PySCF scratch: %s\nHDF5 file locking: %s\n' \
    "$PYSCF_TMPDIR" "$HDF5_USE_FILE_LOCKING" >> "$OUTPUT_FILE"
module load python3.9
source "${PYCMF_V1_VENV:-/home/giahuy/.venv}/bin/activate" || exit 1
unset PYTHONPATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

if [[ "${RS_HIERARCHY:-0}" == 1 ]]; then
    python -u "$INPUT_FILE" \
        --outdir "$OUTPUT_DIR" --system "$S" \
        --basis "${BASIS:-aug-cc-pvtz}" --grid 4 \
        --threads "$SLURM_CPUS_PER_TASK" --max-memory "${MAX_MEMORY:-47000}" \
        "$@" >> "$OUTPUT_FILE" 2>&1
elif [[ "${RS_CORR_SCAN:-0}" == 1 ]]; then
    python -u "$INPUT_FILE" \
        --outdir "$OUTPUT_DIR" --system "$S" \
        --basis "${BASIS:-aug-cc-pvtz}" --grid 4 \
        --threads "$SLURM_CPUS_PER_TASK" --max-memory "${MAX_MEMORY:-47000}" \
        --diagnostic --cache-eri "$@" >> "$OUTPUT_FILE" 2>&1
else
    python -u "$INPUT_FILE" \
        --input "$INPUT_JSON" --outdir "$OUTPUT_DIR" --system "$S" \
        --methods "${METHODS[@]}" \
        --basis "${BASIS:-aug-cc-pvtz}" \
        --alpha "${ALPHA_X:-0.53}" "${ALPHA_C:-0.27}" --omega "${OMEGA:-0.3}" \
        --grid 4 --ob-cycles 300 --ob-tol 1e-8 \
        --threads "$SLURM_CPUS_PER_TASK" --max-memory "${MAX_MEMORY:-47000}" \
        "$@" >> "$OUTPUT_FILE" 2>&1
fi

end=$(date +%s)
runtime=$((end-start))
printf 'Hoàn tất. Output: %s. Thời gian: %02d:%02d:%02d\n' \
    "$OUTPUT_FILE" $((runtime/3600)) $(((runtime%3600)/60)) $((runtime%60))
