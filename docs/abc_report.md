# MPC + TD3 comparison (A / B / C): results

Three learned controllers, each with 5 seeds trained from scratch (800k timesteps, `training/train_blend.py`),
were evaluated on the same 60 scenarios as v1/v2: 30 BCC stress scenarios and 30 held-out scenarios, none
seen in training. All seeds are reported. No controller has a supervisory layer.

- **A** `mpc_if`: bilateral MPC (`simulation/mpc_follower.py`). TD3 sets iF, the weight of the BCC term
  (front/rear gap balance plus rear speed) in the MPC cost.
- **B** `mpc_res`: front-only MPC plus a TD3 acceleration correction (up to ±1.5 m/s²), applied
  through a second constrained QP so the minimum-gap constraint still holds.
- **C** `accel`: pure TD3 acceleration with a Lagrangian safety constraint. The first dual-update
  setting drove lambda to its cap and the policy learned to stand still, so C was retrained with the
  gentler update now in `env/blend_env.py`.

The baselines are BCC, ACC, the SAE rule, front-only MPC (weights tuned on training scenarios only,
`scripts/tune_mpc.py`) and MPC with a fixed bilateral weight (`MPCF:x`). Ratios are geometric means
against BCC. Aggregation: `scripts/aggregate_blend.py`. Raw results:
`evaluation/blend_results/results_{mpc_fixed,A,B,C}.json`.

## Stress suite without internal_stop (25 scenarios)

| Controller | Collision scen. (max over seeds) | Energy | Speed | Cut-in exposure % | Speed amp. | Jerk |
|---|---|---|---|---|---|---|
| BCC | 5 | 1.000 | 1.000 | 19.4 | 1.77 | 1.18 |
| SAE rule | 0 | 0.855 | 1.113 | 2.6 | 1.26 | 0.72 |
| MPC | 0 | 0.735 | 1.116 | 0.0 | 0.995 | 0.13 |
| MPC, fixed iF 0.25 | 0 | 0.708 | 1.107 | 3.5 | 1.09 | 0.29 |
| MPC, fixed iF 0.5 | 0 | 0.692 | 1.099 | 5.4 | 1.17 | 0.44 |
| A | 1.0 ± 1.3 (3) | 0.726 ± 0.004 | 1.113 | 0.6 | 1.08 | 0.39 |
| **B** | **0 (0)** | **0.708 ± 0.015** | **1.130** | **0.0** | **0.972** | 0.26 |
| C | 3.0 ± 2.8 (8) | 0.802 ± 0.077 | 1.014 | 16.0 | 1.15 | 1.44 |

## Held-out suite (30 scenarios)

| Controller | Collision scen. (max) | Energy | Speed | Cut-in exposure % | Speed amp. | Jerk |
|---|---|---|---|---|---|---|
| BCC | 1 | 1.000 | 1.000 | 0.95 | 1.03 | 0.45 |
| SAE rule | 2 | 1.323 | 1.014 | 0.62 | 1.24 | 0.56 |
| MPC | 1 | 1.191 | 1.019 | 0.0 | 0.990 | 0.62 |
| MPC, fixed iF 0.25 | 0 | 1.055 | 1.019 | 0.0 | 1.10 | 0.43 |
| MPC, fixed iF 0.5 | 1 | 1.015 | 1.017 | 0.0 | 1.14 | 0.40 |
| **A** | 1 (1) | **0.998 ± 0.014** | 1.014 | 0.01 | 1.10 | 0.41 |
| B | 0.8 (1) | 1.104 ± 0.030 | 1.039 | 0.09 | 1.04 | 0.63 |
| C | 4.6 ± 3.7 (10) | 0.790 ± 0.111 | 0.922 | 15.4 | 1.04 | 0.97 |

In the held-out suite, the one collision every MPC variant has is H10 (heavy sensor degradation).
A's stress collisions are single 0.1 s rear touches by the scripted tailgater (seeds 1 and 2).

## Verdict against the rules fixed before the runs

1. *Every seed has no more collision scenarios than MPC.*
   - A fails (tailgater touches in 2 of 5 seeds).
   - B passes in both suites.
   - C fails badly (up to 8 and 10 scenarios).
2. *Beats MPC on energy or wave damping in both suites without being worse on the other.*
   - B passes on the stress suite: 3.7 % less energy and less amplification.
   - On held-out traffic B uses 7.3 % less energy but its amplification is 1.04 vs 0.99, so it
     **narrowly fails** this rule. Per seed it is 0.999 to 1.094.
3. Strictly applied, **no learned controller passes**, and plain MPC remains the reference.
   - B is the closest and needs only held-out wave damping.
   - A has the largest held-out energy saving (16 % vs MPC, and better than any fixed iF at equal
     damping) but needs the tailgater fix.

C's held-out energy (0.79) is not a real gain. It drives 8 % slower, keeps 15 % cut-in exposure and
has up to 10 collision scenarios. Pure TD3 without a supervisor is not competitive with MPC here.
