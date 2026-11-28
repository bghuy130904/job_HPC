#!/bin/bash

#SBATCH --job-name=ligands_4 ### Job name
#SBATCH --output=/data/giahuy/Result/DFT_in_DFT/PBE0_in_DFT/bench_MIPC/_output/ligands_4.out          ### Standard output file
#SBATCH --error=/data/giahuy/Result/DFT_in_DFT/PBE0_in_DFT/bench_MIPC/_error/ligands_4.err             ### Standard error file
#SBATCH --partition=Bigmem            ### queue
#SBATCH --nodes=1                     ### Number of nodes
#SBATCH --ntasks=1                    ### Number of tasks per node
#SBATCH --cpus-per-task=16            ### Number of CPU cores per task
#SBATCH --threads-per-core=1
#SBATCH --mem=100G

start=$(date +%s)
# input-file/code trong đường dẫn /home
CODE_ROOT="${CODE_ROOT:-/home/giahuy/Code/job}"
INPUT_FILE="$CODE_ROOT/benchmarks/mipc/methods/pbe0/ligands.py"
# Ghi output trực tiếp ra /data
OUTPUT_DIR="/data/giahuy/Result/benchmark-layout-v1/DFT_in_DFT/PBE0_in_DFT/bench_MIPC/system_4"
mkdir -p $OUTPUT_DIR
OUTPUT_FILE="$OUTPUT_DIR/ligands_4_xcenv_obdh.txt"

# ====================================================================#
# LƯU Ý: 2 DÒNG COMMAND NÀY LÀ BẮT BUỘC PHẢI CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

#Load các Module như bình thường

module load python3.9
source "${PYCMF_V1_VENV:-/home/giahuy/.venv-pycmf-v1}/bin/activate" || exit 1
unset PYTHONPATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p "$TMPDIR"
PYTHONPATH= python -u "$INPUT_FILE" > "$OUTPUT_FILE" 2>&1 || exit $?

echo "Job hoàn tất."
echo "Output đã được ghi trực tiếp vào: $OUTPUT_FILE"

#Ket thuc dem gio
end=$(date +%s)

runtime=$((end - start))

hours=$((runtime / 3600))
minutes=$(((runtime % 3600) / 60))
seconds=$((runtime % 60))

printf "Thời gian: %02d:%02d:%02d (giờ:phút:giây)\n" $hours $minutes $seconds
