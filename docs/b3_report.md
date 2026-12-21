# B3: B2 with the gated rear-gap constraint

B3 (`mpc_res3`) is B2 (`mpc_res2`: MPC + TD3 acceleration correction, extra wave-damping reward, correction
penalty) with the gated soft rear-gap constraint from A3 switched on in the MPC. 5 seeds, 800k timesteps,
same 60 scenarios and pre-set criteria as `docs/abc_report.md` and `docs/ab2_report.md`.
Raw results: `evaluation/blend_results/results_B3.json`. Models: `results/blend_B3/models/`.

The rear constraint and the MPC_RES branch change were checked to leave B and B2 exactly unchanged: a B2
re-run on H10 matches the cached result to every reported digit.

## Stress suite without internal_stop (25 scenarios)

| Controller | Collision scen. (per seed) | Energy vs BCC | Speed amp. | Jerk |
|---|---|---|---|---|
| MPC | 0 | 0.735 | 0.995 | 0.13 |
| B (round 1) | 0 | 0.708 ± 0.015 | 0.972 | 0.26 |
| B2 | 1 (5,0,0,0,0) | 0.703 ± 0.009 | 1.018 | 0.23 |
| **B3** | **0 (0,0,0,0,0)** | **0.743 ± 0.070** | 1.017 | 0.30 |

## Held-out suite (30 scenarios)

| Controller | Collision scen. (per seed) | Energy vs BCC | Speed amp. | Jerk |
|---|---|---|---|---|
| MPC | 1 | 1.191 | 0.990 | 0.62 |
| B (round 1) | 0.8 | 1.104 ± 0.030 | 1.015 | 0.63 |
| B2 | 0.2 (1,0,0,0,0) | 0.983 ± 0.089 | 1.023 | 0.51 |
| **B3** | **0.8 (2,0,1,0,1)** | **1.006 ± 0.078** | 1.005 | 0.60 |

Held-out crash scenarios: seed 0 crashes in H10 and in R06 (the queue scenario that also broke A2 and A3's
ungated version). Seeds 2 and 4 each have one held-out crash.

## Verdict against the pre-set rules

1. *Every seed no more collision scenarios than MPC.*
   - Stress: **passes** (0 in every seed).
   - Held-out: **fails**. Seed 0 has 2 scenarios with a crash against MPC's 1; seeds 2 and 4 each have 1.
2. *Beats MPC on energy or wave damping in both suites, not worse on the other.*
   - Stress energy 0.743 vs MPC 0.735: **worse**. Speed amplification 1.017 vs 0.995: **worse**.
   - Held-out energy 1.006 vs 1.191: better. Held-out speed amplification 1.005 vs 0.990: worse.
   - **Fails**: no metric beats MPC in both suites.

**B3 does not pass.** It removes the stress crashes that B2 had, but the gated rear rule brings back a
held-out crash in the R06 queue scenario and gives back the stress-energy gain that B2 and B had. Compared
with B2, it trades the one stress crash for two held-out crashes and loses about 4% of stress energy.

Fixed-weight MPC with the same rear constraint (`MPCR`, from `results_A3.json`) and plain fixed-weight MPC
(`MPCF`, from `results_mpc_fixed.json`) are the simpler baselines to compare against for the paper.
