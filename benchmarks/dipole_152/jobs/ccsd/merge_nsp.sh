#!/bin/bash
set -euo pipefail
module load python3.9
source "${PYCMF_V1_VENV:-/home/giahuy/.venv-pycmf-v1}/bin/activate" || exit 1
unset PYTHONPATH
CODE_ROOT="${CODE_ROOT:-/home/giahuy/Code/job}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/giahuy/Result/benchmark-layout-v1/CCSD/dipole_moments/nsp_v2}"
python -u "$CODE_ROOT/benchmarks/dipole_152/methods/ccsd/calc_dipmomt_ccsd_ff.py" \
    --outdir "$OUTPUT_DIR" --merge \
    --ref-json "$CODE_ROOT/benchmarks/dipole_152/references/ref_nsp.json" \
    "$@" >> "$OUTPUT_DIR/merge.txt" 2>&1
