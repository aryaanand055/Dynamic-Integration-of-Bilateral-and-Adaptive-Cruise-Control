# Track B Report — Tier 3 Architectural Upgrade (`obs_dim = 9`)

- **Isolated Worktree**: `C:\Users\aryaa\.gemini\antigravity\worktrees\79085b76-4249-4e37-9804-08e1debbc131\subagent-Tier-3-Architecture-Specialist-self-a918de2c`
- **Champion Model**: `models/TD3_76_T3.zip` (`models/TD3_76_T3_vecnormalize.pkl`)
- **Runner-Up**: `models/TD3_77_T3.zip` (`models/TD3_77_T3_vecnormalize.pkl`)
- **TensorBoard Run ID**: `TD3_76_T3_1`
- **Observation Space**: `obs_dim = 9` (6D canonical + `a_front_est` + `dv_dot_est` + gated `smooth_rear_consensus`)
- **Unit Tests**: `48 / 48` passed (`48.133 s`, exit code `0`)

## Comparison (`TD3_71` 6D vs. `TD3_76_T3` 9D vs. `TD3_77_T3` 9D)

| Metric | `TD3_71` (`6D` Base) | `TD3_76_T3` (`9D` Champion) | `TD3_77_T3` (`9D` Runner-Up) |
| :--- | :---: | :---: | :---: |
| **Sc. 5 Sinusoidal Shockwave** | `1.44x` | **`0.97x` (`2.307 kWh`, `0.28 m/s^3`)** | `0.98x` (`2.474 kWh`, `0.32 m/s^3`) |
| **Sc. 2 Urban Energy / MinGap** | `3.319 kWh / 5.04 m` | **`1.762 kWh / 5.77 m`** | `1.841 kWh / 6.01 m` |
| **Sc. 2 Cut-In `s_f/X` / `T(s_f>X)`** | `1.42x / 10.3 s` | **`0.99x / 0.0 s`** | `1.00x / 0.6 s` |
| **Overall DII (`R-Decoup` / `Flips/m`)** | `93.0` (`1.00` / `2.1`) | **`92.9` (`1.00` / `2.8`)** | `92.7` (`1.00` / `3.4`) |
| **Overall Cut-In % / `CIVI_X` / `T(s_f>X)`** | `0.0% / 0.000 / 2.0 s` | **`0.0% / 0.000 / 0.0 s`** | `0.0% / 0.000 / 0.0 s` |
| **Sc. 11 highD Wave / Energy / Jerk** | `0.48x / 4.196 kWh / 0.13` | **`0.55x / 3.779 kWh / 0.10`** (`4.1 flips/m`) | `0.49x` |
| **IDM Similarity (Gap-Matched / Default)** | `0.353 / 0.287` | **`0.381 / 0.309`** | `0.372 / —` |
| **Zhu 403 Col / Near-Crash** | `0 / 0` | **`0 / 0`** | `0 / 0` |
| **Zhu 403 Mean Hw / \|Jerk\|** | `1.559 s / 0.716 m/s^3` | **`1.602 s / 1.138 m/s^3`** | `1.559 s / 1.117 m/s^3` |
| **11-Sc Nominal Collisions** | `0 / 11` | **`0 / 11`** (`mean_jerk = 0.204`) | `0 / 11` (`0.21`) |
| **4-Tier Robustness (`0/100/200/300 ms` + noise)** | `0 / 0 / 0 / 1 (93)` | **`0 / 0 / 0 / 0` (`0` steps)** | **`0 / 0 / 0 / 0` (`0` steps)** |
