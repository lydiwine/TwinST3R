#!/bin/bash
# Runs the smoke test: one torchrun per config (GPU memory is released between configs), then builds the report.
#
# Usage (from the repo root):
#   bash tests/run_smoke.sh                                  # C1 C2 C3 C4 C5 C0, real settings, 100 steps
#   OUT=results/smoke_dry CONFIGS="C1 C4" bash tests/run_smoke.sh --steps 2   # quick plumbing check
#   OUT=results/smoke_bs2 CONFIGS=C4 bash tests/run_smoke.sh --batch_size 2 --accum_iter 8   # OOM mitigation test
# Extra arguments are forwarded to tests/smoke_100it.py. A failing config does not stop the loop
# (its failure_rank*.json says where it died).
set -u
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
NPROC=${NPROC:-2}
CONFIGS=${CONFIGS:-"C1 C2 C3 C4 C5 C0"}
OUT=${OUT:-results/smoke_100it}

i=0
for c in $CONFIGS; do
    mkdir -p "$OUT/$c"
    echo ">>> [$(date +%H:%M:%S)] $c"
    torchrun --nproc_per_node="$NPROC" --master_port=$((29610 + i)) tests/smoke_100it.py \
        --config "$c" --out_root "$OUT" "$@" 2>&1 | tee -a "$OUT/$c/stdout.log"
    i=$((i + 1))
done

python tests/smoke_report.py --root "$OUT"
