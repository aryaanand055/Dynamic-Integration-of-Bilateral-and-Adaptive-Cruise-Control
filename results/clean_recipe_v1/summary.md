# clean_recipe_v1: mean ± std across seeds

350,000 timesteps per run, seeds [0, 1, 2, 3, 4]. Reference columns are single checkpoints evaluated with the same protocol.

| Metric | 6d (n=5) | 9d (n=5) | TD3_74_T12 | TD3_76_T3 |
| :--- | :---: | :---: | :---: | :---: |
| DII (0-100) | 84.7 ± 5.9 | 90.6 ± 2.6 | 93.4 | 93.0 |
| Accel sign flips / min | 4.4 ± 4.4 | 2.4 ± 0.5 | 2.2 | 2.8 |
| RMS jerk (m/s^3) | 1.72 ± 0.89 | 0.85 ± 0.16 | 0.72 | 0.62 |
| Scenarios with collisions (of 11) | 4.0 ± 1.7 | 1.0 ± 2.2 | 0.0 | 0.0 |
| Min gap, 11 scenarios (m) | -1.77 ± 1.68 | 4.08 ± 2.84 | 4.92 | 4.99 |
| Sc. 5 wave ratio | 1.88 ± 0.47 | 1.45 ± 0.42 | 1.17 | 0.97 |
| Sc. 2 urban energy (kWh) | 1.550 ± 0.154 | 1.839 ± 0.218 | 1.817 | 1.760 |
| Peak cut-in ratio s_f/X | 1.71 ± 0.73 | 0.92 ± 0.46 | 0.63 | 0.66 |
| IDM similarity (gap-matched) | 0.361 ± 0.043 | 0.355 ± 0.024 | 0.359 | 0.382 |
| NGSIM 403 collisions | 0 ± 0 | 0 ± 0 | 0 | 0 |
| NGSIM mean headway (s) | 1.910 ± 0.276 | 1.713 ± 0.183 | 1.492 | 1.602 |
| NGSIM mean abs jerk (m/s^3) | 0.640 ± 0.118 | 0.922 ± 0.102 | 0.940 | 1.138 |
| Collision scenarios @ 200 ms / 30 cm | 0.0 ± 0.0 | 1.0 ± 2.2 | 0.0 | 0.0 |
| Collision scenarios @ 300 ms / 50 cm | 0.0 ± 0.0 | 1.0 ± 2.2 | 3.0 | 0.0 |

Per-seed values are in `summary.json` under `variants.<variant>.per_seed`.

## Held-out suite (never used in training or model selection)

| Metric | 6d (n=5) | 9d (n=5) | ACC | BCC | ACC+BCC | IDM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Scenarios with collisions (of 30) | 11.0 ± 8.1 | 2.2 ± 4.9 | 17.0 | 0.0 | 2.0 | 0.0 |
| Worst min gap (m) | -2.05 ± 1.81 | 2.74 ± 2.77 | -2.72 | 0.82 | -0.97 | 4.11 |
| Mean abs jerk (m/s^3) | 0.63 ± 0.08 | 0.58 ± 0.10 | 0.83 | 0.43 | 0.55 | 0.22 |
| Energy vs ACC+BCC (geo. mean) | 0.633 ± 0.130 | 0.798 ± 0.157 | 1.519 | 0.747 | 1.000 | 0.485 |
| Median speed-oscillation amplification | 1.42 ± 0.17 | 1.07 ± 0.07 | 1.62 | 1.04 | 1.26 | 0.89 |
| Scenarios amplifying (>1) | 26.4 ± 1.7 | 20.2 ± 3.8 | 29.0 | 19.0 | 26.0 | 9.0 |
