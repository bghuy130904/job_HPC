#!/bin/bash
#SBATCH --job-name=diss_dft
#SBATCH --output=/data/giahuy/Result/DFT/bench_dip_noneq_config/_output/diss_%A_%a_%N.out
#SBATCH --error=/data/giahuy/Result/DFT/bench_dip_noneq_config/_error/diss_%A_%a_%N.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --threads-per-core=1
#SBATCH --mem=50G
#SBATCH --time=40:00:00
#SBATCH --array=0-1          ### 0 = FH, 1 = FCl (moi he chay LIEN TUC, khong chia nho)

CODE_ROOT="${CODE_ROOT:-/home/giahuy/Code/job}"
CODE="$CODE_ROOT/benchmarks/dipole_dissociation/methods/dft/calc_dissociation.py"
INPUT="$CODE_ROOT/benchmarks/dipole_dissociation/inputs/dissociation_inputs.json"
REF="$CODE_ROOT/benchmarks/dipole_dissociation/inputs/dissociation_reference.json"
OUTDIR="/data/giahuy/Result/benchmark-layout-v1/DFT/bench_dip_noneq_config"

SYS=(FH FCl)
S=${SYS[$SLURM_ARRAY_TASK_ID]}

mkdir -p "$OUTDIR/_output" "$OUTDIR/_error" "$OUTDIR/rows"

export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
mkdir -p "$TMPDIR"

module load python3.9
source "${PYCMF_V1_VENV:-/home/giahuy/.venv-pycmf-v1}/bin/activate" || exit 1
unset PYTHONPATH

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYSCF_MAX_MEMORY=$(( SLURM_MEM_PER_NODE * 75 / 100 ))
echo "he=$S | SLURM cap ${SLURM_MEM_PER_NODE} MB -> PYSCF_MAX_MEMORY=${PYSCF_MAX_MEMORY} MB"

set -o pipefail
start=$(date +%s)

# solver cua pyCMF in bang print() thuan, khong bit duoc bang verbose=0.
# Chuyen stdout sang file rieng de .out chi giu dong tom tat cua script.
python "$CODE" --input "$INPUT" --outdir "$OUTDIR" --system "$S" \
       --ref-json "$REF" --methods pbe0 b3lyp b2plyp b2gpplyp pbe0dh pbeqidh \
    | grep -E "^\[|^  r=|MERGE|===|branch_switch|hysteresis|method|benchmark|PBE0|B3LYP|B2PLYP|B2GPPLYP|PBE0DH|PBEQIDH"

status=$?
if (( status != 0 )); then exit "$status"; fi

end=$(date +%s); rt=$((end - start))
printf "He %s xong. Thoi gian: %02d:%02d:%02d\n" "$S" $((rt/3600)) $(((rt%3600)/60)) $((rt%60))