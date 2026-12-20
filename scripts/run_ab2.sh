#!/bin/bash
# A2 (mpc_if2, ungated rear constraint), B2 (mpc_res2), A3 (mpc_if2 with the gated rear constraint), 5 seeds each, 5 at a time; idempotent and resumable.
cd "$(dirname "$0")/.."
for m in mpc_if2:A2 mpc_res2:B2 mpc_if2:A3; do for s in 0 1 2 3 4; do
  [ -f "results/blend_${m##*:}/models/blend_${m##*:}_s$s.zip" ] || echo "${m%%:*} ${m##*:} $s"
done; done | xargs -P 5 -L 1 bash -c 'OMP_NUM_THREADS=1 python3 training/train_blend.py --seed $2 --timesteps 800000 --mode $0 --energy-weight 1.0 --out results/blend_$1 >> /tmp/train_$1_s$2.log 2>&1'
