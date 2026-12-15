# Held-out evaluation of the TD3 champions

Date: 2026-12-15. Models: Track A `models/TD3_74_T12.zip` (6D), Track B `models/TD3_76_T3.zip` (9D).
Full generated tables: [`docs/heldout_report_tables.md`](heldout_report_tables.md). Raw numbers:
`evaluation/heldout_results/heldout_results.json`.

## Why

Both champions were selected by their scores on the 11 scenarios in
`evaluation/evaluate_all_scenarios.py` and on the 403 Zhu/NGSIM test events. Training
(`env/accel_traffic_env.py`) uses archetypes that mirror those 11 scenarios and the same lead
profiles (`data.csv`, `highway_traffic.csv`, ...). So those numbers are training/validation numbers,
not test numbers. The Zhu 403 events are not in training, but they were used for selection, so they
count as a validation set.

## Held-out set

30 scenarios, defined in `evaluation/heldout_scenarios.py`. None was used in training or in
selection, and each one moves at least one axis outside the training distribution.

| ID | What | Outside training because |
| :--- | :--- | :--- |
| H01 | 30-car platoon, two stops | training always uses 15 cars |
| H02 | 5-car platoon, 20 -> 8 -> 20 m/s | 5 cars |
| H03 | sinusoidal wave, period 7 s | training periods 12-22 s |
| H04 | wave 18 +/- 6 m/s, period 32 s | training amplitude <= 4.5 m/s, period <= 22 s |
| H05 | 30 m/s cruise, -4 m/s^2 drop to 14 m/s | training v_des <= 28 m/s |
| H06 | crawl jam, 0-6 m/s, v_des 7 m/s | training v_des >= 12 m/s |
| H07 | three -5 m/s^2 stops with 2 s holds | training: single stops, 10-20 s holds |
| H08 | min_dis 8 m, reaction_time 1.2 s | training 5-7 m, 0.7-1.0 s |
| H09 | 20 cars, 4 sluggish IDM humans (T = 2.0 s) | training: 15 cars, 1-2 humans, T <= 1.6 s |
| H10 | sensor delay 0.4 s, noise 0.6 m | training <= 0.3 s, <= 0.5 m |
| R00-R19 | random lead speed from an Ornstein-Uhlenbeck process with sparse hard brakes; 10, 20 or 25 cars; seeds 20261215+k | this generator, and these platoon lengths, are not in training |

Every controller sees the same scenario, platoon, sensor stream (fixed noise seed) and physical limits.
Baselines: ACC, BCC, ACC+BCC (repo `City`) and IDM (gap-matched `FixedIDMCity`, s0 = min_dis,
T = reaction_time). Rerun with:

```
python -m evaluation.heldout_eval                       # both champions + 4 baselines, ~3 min on 3 workers
python -m evaluation.heldout_eval --models A_s1=models/X.zip A_s2=models/Y.zip   # e.g. multi-seed models
```

## Results (all 30 held-out scenarios)

| Controller | Scen. with collision | Worst min gap (m) | Worst min TTC (s) | Time gap < 1 s (%) | Mean abs jerk (m/s^3) | Energy vs ACC+BCC | Median speed-osc. amplification | Scen. amplifying |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TD3_74_T12 (A) | 0/30 | 4.15 | 1.35 | 19.4 | 0.57 | 0.78 | 1.23 | 25/30 |
| TD3_76_T3 (B) | 0/30 | 3.20 | 1.22 | 30.5 | 0.69 | 0.74 | 1.17 | 23/30 |
| ACC | 17/30 | -2.72 | 0.00 | 4.3 | 0.83 | 1.52 | 1.62 | 29/30 |
| BCC | 0/30 | 0.82 | 0.60 | 2.1 | 0.43 | 0.75 | 1.04 | 19/30 |
| ACC+BCC | 2/30 | -0.97 | 0.00 | 1.6 | 0.55 | 1.00 | 1.26 | 26/30 |
| IDM | 0/30 | 4.11 | 1.41 | 0.0 | 0.22 | 0.49 | 0.89 | 9/30 |

Speed-oscillation amplification = max over followers of std(v_i) / std(v_lead), first 5 s skipped;
above 1 means the platoon amplifies the leader's speed fluctuations.

## What this shows

1. **Safety generalizes.** Both champions have zero collisions and keep at least 3.2 m on all 30
   held-out scenarios, including the 30-car platoon, 30 m/s, crawl speeds and worse-than-training
   sensors. ACC collides in 17/30 and ACC+BCC in 2/30 (H07, H10). Caveat: the RL cars run with the
   RLCity supervisory layer (AEB envelope, command filter, deadband, standstill hold) and the
   baselines do not, so this comparison is not yet fair. That is point 1 of the review and is not
   addressed here.
2. **Energy holds up.** Both champions use about 22-26 % less energy than ACC+BCC, similar to BCC.
3. **String stability does not fully generalize.** On the random OU episodes both champions amplify
   speed fluctuations in 19-20 of 20 episodes (median 1.40x and 1.39x), about the same as ACC+BCC
   (1.41x) and worse than BCC (1.10x). On the deterministic waves (H03, H04) they are fine
   (0.82-1.05x). The 0.97x shockwave result from training Scenario 5 should not be presented as a
   general property.
4. **Track B follows closer.** TD3_76_T3 spends 30 % of time below a 1 s time gap (35 % on random
   episodes) versus 19 % for Track A and about 2 % for the classical controllers.
5. **Gap-matched IDM is a strong baseline.** It has no collisions, the lowest jerk (0.22 m/s^3),
   the lowest energy and the only damping platoon (median 0.89x). Part of its energy advantage
   comes from driving about 3 % slower than the leader on average (it lets gaps open), while the
   other controllers run at 1.5-4.5 % above (closing the initial gaps). The paper should include
   IDM, or a similarly tuned classical controller, in its main comparison.

## Limitations

- All scenarios are synthetic or from generators. No new real-world trajectories are included,
  because the only unused real data in the repo (the Zhu test set) was already used for selection.
  Adding unseen real data (e.g. EPA UDDS/HWFET/US06 drive cycles or other NGSIM/highD segments) needs
  a download.
- One run per model, as the models have one seed each. Rerun with the multi-seed models when available.
