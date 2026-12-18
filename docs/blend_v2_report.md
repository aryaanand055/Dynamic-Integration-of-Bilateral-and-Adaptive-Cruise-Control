# Learned iF correction on top of the SAE rule (blend v2): results

v2 changes three things from v1 (`docs/blend_v1_report.md`):
- **Residual action:** iF = clip(iF_SAE + 0.5 * a_RL, 0, 1), where iF_SAE is the SAE hand rule's
  smoothed output (`simulation/blend_city.py`, controller `RESIDUAL`). With a zero action it
  reproduces the SAE rule exactly (max difference 0.0).
- **Observation:** 9-D (v1's 8-D plus the SAE rule's current iF).
- **Training:** 800k timesteps (2x v1), energy weight 1.0 (2x v1). All other settings are unchanged.

Five seeds trained from scratch (`training/train_blend.py --mode residual --energy-weight 1.0
--timesteps 800000`, about 55 min each on 1 CPU thread). All five are reported. The evaluation is
the same 60 scenarios as v1. Raw data: `evaluation/blend_results/results_v2.json`. Ratios are
geometric means against plain BCC. The ACC and acceleration-champion rows are copied from v1, and
they were run on identical scenarios.

## Stress suite without `internal_stop` (25 scenarios)

| Controller | Scen. with collision | Energy vs BCC | Speed vs BCC | Cut-in exposure (%) | Median speed amp. | Mean abs jerk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACC | 1 | 0.854 | 1.116 | 0.0 | 1.12 | 0.20 |
| BCC | 5 | 1.000 | 1.000 | 19.4 | 1.77 | 1.18 |
| SAE iF rule | 0 | 0.855 | 1.113 | 2.6 | 1.26 | 0.72 |
| TD3_76_T3 + supervisor | 0 | 0.738 | 1.112 | 6.2 | 1.37 | 0.67 |
| Learned iF v1, 5 seeds | 2.0 ± 1.5 | 0.864 ± 0.072 | 1.093 ± 0.039 | 2.8 ± 4.8 | 1.17 ± 0.04 | 0.56 ± 0.10 |
| **Residual v2, 5 seeds** | 1.2 ± 0.7 | **0.816 ± 0.012** | 1.116 ± 0.000 | **0.08 ± 0.13** | 1.14 ± 0.01 | 0.42 ± 0.06 |

Per seed, energy is 0.824, 0.815, 0.826, 0.825, 0.793 and scenarios with a collision are 1, 2, 1, 2, 0.
**Every v2 collision is in the tailgater family.** Each one is a single 0.1 s step of rear contact
from the scripted tailgater, with a front gap of at least 7 m. The SAE rule has none. BCC has
5 real collisions there, with gaps down to -9 m.

## Held-out suite (30 scenarios)

| Controller | Scen. with collision | Energy vs BCC | Cut-in exposure (%) | Median speed amp. | Mean abs jerk |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACC | 17 | 1.964 | 0.85 | 1.58 | 0.85 |
| BCC | 1 | 1.000 | 0.95 | 1.03 | 0.45 |
| SAE iF rule | 2 | 1.323 | 0.62 | 1.24 | 0.56 |
| TD3_76_T3 + supervisor | 0 | 0.995 | 0.08 | 1.15 | 0.72 |
| Learned iF v1, 5 seeds | 1.6 ± 1.2 | 1.212 ± 0.068 | 0.36 ± 0.24 | 1.21 ± 0.06 | 0.59 ± 0.05 |
| **Residual v2, 5 seeds** | 1.2 ± 0.4 | 1.199 ± 0.066 | 0.31 ± 0.12 | 1.19 ± 0.04 | 0.55 ± 0.03 |

All seeds collide in H10, the heavy sensor degradation scenario, for 5 to 37 steps. BCC has
1 step of rear contact there and the SAE rule has 8 steps. Seed 3 also collides in H07, as the
SAE rule does.

## Verdict

- **Better than v1 in every respect.** Seed spread is 6x smaller on stress energy (std 0.012 vs
  0.072). No seed fails the rear-slowdown, rear-stop or cut-in families. Jerk is 25% lower.
- **Against the SAE rule:** 4.6% less energy on the stress suite and 9% less on held-out traffic.
  Cut-in exposure is 30x lower and jerk is 40% lower. It loses on tailgater contact (1.2 vs 0
  scenarios) and on H10 severity. The energy gain is real but modest.
- **Against plain BCC on ordinary traffic it still loses:** 20% more energy and amplification of
  1.19 vs 1.03. This is structural: the linear analysis shows amplification falls monotonically
  with iF, so any blend gives up wave damping in exchange for robustness.
- **Against the old acceleration champion (with supervisor) it is still worse on energy** in both
  suites (0.816 vs 0.738 on stress, 1.20 vs 1.00 on held-out). The residual's case rests on
  structure and robustness without a hand-built supervisor, not on raw energy.
