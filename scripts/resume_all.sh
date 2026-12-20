#!/bin/bash
# Relaunch whatever a machine restart killed: training (checkpointed) and the evaluation of every
# method whose 5 models exist (cached per job). Safe to run repeatedly.
cd "$(dirname "$0")/.."
RUNNER=${RUNNER:-scripts/run_ab2.sh}
# relaunch only if no training process is alive (avoids two processes on one checkpoint)
pgrep -f "$RUNNER" >/dev/null || pgrep -f "^python3 training/train_blend" >/dev/null || (nohup $RUNNER >> /tmp/runner.log 2>&1 &)
declare -A KIND=([A]=MIF [B]=MRES [C]=ACL [A2]=MIF2 [B2]=MRES2 [A3]=MIF2)
for m in A2 B2 A3; do
  n=$(ls results/blend_$m/models/blend_${m}_s*.zip 2>/dev/null | wc -l)
  out=evaluation/blend_results/results_$m.json
  if [ "$n" -ge 5 ] && [ ! -f "$out" ] && ! pgrep -f "blend_eval.*results_$m.json" >/dev/null; then
    ctrls="BCC"; for s in 0 1 2 3 4; do ctrls="$ctrls ${KIND[$m]}:results/blend_$m/models/blend_${m}_s$s.zip"; done
    [ "$m" = A3 ] && ctrls="$ctrls MPCR:0.25 MPCR:0.5"
    (OMP_NUM_THREADS=1 nohup python3 -m evaluation.blend_eval --suite both --workers 2 --ctrls $ctrls --out $out >> /tmp/eval$m.log 2>&1 &)
  fi
done
