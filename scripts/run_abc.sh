#!/bin/bash
# Train A (mpc_if), B (mpc_res), C (accel), 5 seeds each, 5 at a time. Idempotent: finished runs are
# skipped, interrupted runs resume from their checkpoint (training/train_blend.py).
cd "$(dirname "$0")/.."
for m in mpc_if:A mpc_res:B accel:C; do for s in 0 1 2 3 4; do
  [ -f "results/blend_${m##*:}/models/blend_${m##*:}_s$s.zip" ] || echo "${m%%:*} ${m##*:} $s"
done; done | xargs -P 5 -L 1 bash -c 'OMP_NUM_THREADS=1 python3 training/train_blend.py --seed $2 --timesteps 800000 --mode $0 --energy-weight 1.0 --out results/blend_$1 >> /tmp/train_$1_s$2.log 2>&1'
