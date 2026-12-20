# A3 and B2: fixed MPC+TD3 candidates (second round)

Second round after the first A/B results (`docs/abc_report.md`), which failed the pre-set criteria.

- **A2** (`mpc_if2`): bilateral MPC plus a soft rear-gap constraint. Removed the tailgater touches, but
  caused a queue collision in one held-out scenario (R06_ou_10cars, 8 collision scenarios with the fixed-iF
  version too). Kept for the record.
- **A3** (`mpc_if2`, gated): the rear constraint is active only while the car behind closes in
  (rear closing speed > 0.5 m/s and rear TTC < 4 s).
- **B2** (`mpc_res2`): B's reward plus wave damping weighted 3x and a penalty on the size of the
  learned correction.

Five seeds each, 800k timesteps, same 60 scenarios, same pre-set criteria as `docs/abc_report.md`.
Raw results: `evaluation/blend_results/results_{A3,B2}.json`.

## Stress suite without internal_stop (25 scenarios)

| Controller | Collision scen. (per seed) | Energy vs BCC | Speed amp. | Jerk |
|---|---|---|---|---|
| MPC | 0 | 0.735 | 0.995 | 0.13 |
| A (first round) | 1.0 ± 1.3 (3) | 0.726 ± 0.004 | 1.08 | 0.39 |
| **A3** | **0 (0,0,0,0,0)** | 0.722 ± 0.011 | 1.12 | 0.41 |
| B (first round) | 0 | 0.708 ± 0.015 | 0.972 | 0.26 |
| **B2** | 1.0 (5,0,0,0,0) | 0.703 ± 0.009 | 1.02 | 0.23 |

## Held-out suite (30 scenarios)

| Controller | Collision scen. (per seed) | Energy vs BCC | Speed amp. | Jerk |
|---|---|---|---|---|
| MPC | 1 | 1.191 | 0.990 | 0.62 |
| A (first round) | 1 | 0.998 ± 0.014 | 1.10 | 0.41 |
| **A3** | 0.8 (1,1,1,1,0) | **0.994 ± 0.025** | 1.08 | 0.44 |
| B (first round) | 0.8 | 1.104 ± 0.030 | 1.04 | 0.63 |
| **B2** | 0.2 (1,0,0,0,0) | **0.983 ± 0.089** | 1.02 | 0.51 |

## Verdict against the pre-set rules

1. *Every seed has no more collision scenarios than MPC (0 stress, 1 held-out).*
   - A3: passes on stress (0 in all seeds). On held-out, its collisions are the H10 scenario, same as MPC.
   - B2: **fails** on stress. Seed 0 has 5 scenario crashes, all in the tailgater family (a single
     rear touch each, gaps at 13–18 m at the touch). The other four seeds have none.
2. *Beats MPC on energy or wave damping in both suites, without being worse on the other.*
   - A3: energy 0.722 vs 0.735 on stress, 0.994 vs 1.191 on held-out. Waves are worse in both
     (1.12 and 1.08 vs 0.99 and 0.99). **Fails** on waves.
   - B2: energy 0.703 vs 0.735 and 0.983 vs 1.191. Speed amplification 1.02 vs 0.99 on stress,
     0.99 on held-out. **Close to passing**: only the stress wave metric is marginally worse.

Strictly applied, **neither passes.** A3 meets the crash rule but fails on waves. B2 has the best
energy and wave numbers across both suites but breaks the crash rule on one seed.

## Notes

- The A2 rear constraint only worked after gating: ungated it caused a queue crash (R06), gated it
  caused none on R06 and removes the tailgater touches of A.
- The B2 tailgater touches are the same single-step rear contact the earlier blend had. They were
  not removed by the wave reward.
