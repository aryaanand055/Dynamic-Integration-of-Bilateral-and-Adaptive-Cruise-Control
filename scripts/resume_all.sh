#!/bin/bash
# Relaunch whatever a machine restart killed: A/B/C training (checkpointed) and the evaluation of every
# method whose 5 models exist (cached per job). Safe to run repeatedly.
cd "$(dirname "$0")/.."
pgrep -f "scripts/run_abc.sh" >/dev/null || (nohup scripts/run_abc.sh >> /tmp/abc.log 2>&1 &)
declare -A KIND=([A]=MIF [B]=MRES [C]=ACL)
for m in A B C; do
  n=$(ls results/blend_$m/models/blend_${m}_s*.zip 2>/dev/null | wc -l)
  out=evaluation/blend_results/results_$m.json
  if [ "$n" -ge 5 ] && [ ! -f "$out" ] && ! pgrep -f "blend_eval.*results_$m" >/dev/null; then
    ctrls="BCC"; for s in 0 1 2 3 4; do ctrls="$ctrls ${KIND[$m]}:results/blend_$m/models/blend_${m}_s$s.zip"; done
    (OMP_NUM_THREADS=1 nohup python3 -m evaluation.blend_eval --suite both --workers 1 --ctrls $ctrls --out $out >> /tmp/eval$m.log 2>&1 &)
  fi
done
