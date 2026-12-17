# Learned integration factor (blend v1): results

TD3 sets the ACC/BCC integration factor iF of each car (`env/blend_env.py`, controller
`simulation/blend_city.py`), with no supervisory layer. Five seeds trained from scratch with one
fixed recipe (`training/train_blend.py`, 400k timesteps, about 29 min each on 1 CPU thread).
All five seeds are reported; none was picked.

Evaluation: `python -m evaluation.blend_eval --suite both --ctrls ...` on
- the **BCC stress suite** (30 scenarios, 6 families: rear slowdown, rear stop, tailgater,
  rear-sensor noise/dropout, cut-ins, internal stop; seeds disjoint from training), and
- the **held-out suite** (30 scenarios, `evaluation/heldout_scenarios.py`; OU lead generator not
  used in training).

Raw results: `evaluation/blend_results/results_v1.json`. Ratios are geometric means per scenario
against plain BCC. TD3_76_T3 / TD3_74_T12 are the earlier acceleration champions **with** their
supervisory layer (as deployed), which favours them.

## Stress suite without `internal_stop` (25 scenarios)

`internal_stop` is left out of this table because every controller, ACC included, collides in all
4 of its collision scenarios: the scripted stop (4.5 m/s^2 from cruise at a 0.7-1.0 s time gap) is
not avoidable with this actuator model, so it does not separate controllers.

| Controller | Scen. with collision | Energy vs BCC | Speed vs BCC | Cut-in exposure (% time) | Median speed amp. | Mean abs jerk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACC | 1 | 0.854 | 1.116 | 0.0 | 1.12 | 0.20 |
| BCC | 5 | 1.000 | 1.000 | 19.4 | 1.77 | 1.18 |
| SAE iF rule | 0 | 0.855 | 1.113 | 2.6 | 1.26 | 0.72 |
| TD3_76_T3 + supervisor | 0 | 0.738 | 1.112 | 6.2 | 1.37 | 0.67 |
| TD3_74_T12 + supervisor | 3 | 0.780 | 1.111 | 4.3 | 1.22 | 0.60 |
| **Learned iF, 5 seeds (mean ± std)** | 2.0 ± 1.7 | 0.864 ± 0.081 | 1.093 ± 0.043 | 2.8 ± 5.4 | 1.17 ± 0.04 | 0.56 ± 0.12 |

Per seed, scenarios with a collision: 2, 1, 5, 1, 1. Seed 0 fails the rear slowdown/stop families
(it leaves iF high and the gaps balloon); seed 2 fails the tailgater family.

## Held-out suite (30 scenarios)

| Controller | Scen. with collision | Energy vs BCC | Cut-in exposure (%) | Median speed amp. | Mean abs jerk |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACC | 17 | 1.964 | 0.85 | 1.58 | 0.85 |
| BCC | 1 | 1.000 | 0.95 | 1.03 | 0.45 |
| SAE iF rule | 2 | 1.323 | 0.62 | 1.24 | 0.56 |
| TD3_76_T3 + supervisor | 0 | 0.995 | 0.08 | 1.15 | 0.72 |
| TD3_74_T12 + supervisor | 0 | 1.036 | 0.46 | 1.22 | 0.59 |
| **Learned iF, 5 seeds** | 1.6 ± 1.3 | 1.212 ± 0.076 | 0.36 ± 0.27 | 1.21 ± 0.07 | 0.59 ± 0.05 |

## Verdict

- Against **plain BCC**, the learned iF wins where BCC is structurally weak: on the stress suite it
  cuts collisions (5 -> 1-2 on 3 of 5 seeds), energy (-14 %), speed loss (+9 %) and cut-in
  exposure (19 % -> under 1 % on 3 of 5 seeds). On ordinary held-out traffic it **loses** to BCC:
  21 % more energy and more speed oscillation (1.21 vs 1.03).
- Against the **SAE hand-designed iF rule**, it is not clearly better: about equal on the stress
  suite (energy 0.86 vs 0.86, collisions 2.0 vs 0) and better on held-out energy (1.21 vs 1.32).
- Against the **earlier acceleration champions** (with supervisor), it is worse on energy and
  collisions in both suites. Its advantages are interpretability (every action is an iF in [0, 1]
  between two analysable linear laws) and no hand-built supervisor.
- **Seed instability** is real: 2 of 5 seeds fail one family each.

The linear analysis (`analysis/string_stability.py`) shows the L2 speed amplification of a fixed
blend falls monotonically as iF rises, so no blend can damp waves better than pure BCC in the
linear regime. The learned controller's case has to be robustness, not wave damping.
