# Track A Report — Tier 1 + Tier 2 Refinement (`obs_dim = 6`)

- **Isolated Worktree**: `C:\Users\aryaa\.gemini\antigravity\worktrees\79085b76-4249-4e37-9804-08e1debbc131\subagent-Tier-1-2-6D-Refinement-Specialist-self-95e626bd`
- **Champion Model**: `models/TD3_74_T12.zip` (`models/TD3_74_T12_vecnormalize.pkl`)
- **TensorBoard Run ID**: `TD3_74_T12_1`
- **Constraint Check**: Strictly `obs_dim = 6` (zero new input states added)
- **Unit Tests**: `48 / 48` passed (`37.471 s`, exit code `0`)

## Candidate Comparison (`obs_dim = 6`)

| Metric | `TD3_71` (Baseline) | `TD3_74_T12` (Champion) | `_s74_72_60_40` | `_s74_72_71_65_20_15` |
| :--- | :---: | :---: | :---: | :---: |
| **Overall DII (`R-Decoup`)** | `92.99` (`1.000`) | **`93.40` (`0.999`)** | `92.37` (`1.000`) | `92.59` (`1.000`) |
| **Cut-In `Peak s_f/X` / `T(s_f>X)` / `%`** | `1.02x / 2.0s / 0.0%` | **`0.63x / 0.0s / 0.0%`** | `0.60x / 0.0s / 0.0%` | `0.63x / 0.0s / 0.0%` |
| **Sc. 2 Urban Energy / MinGap** | `3.319 kWh / 5.04 m` | **`1.817 kWh / 5.99 m`** | `2.030 kWh / 6.58 m` | `2.068 kWh / 6.21 m` |
| **Sc. 4 Emergency MinGap** | `4.93 m` | **`4.94 m`** | `5.00 m` | `4.97 m` |
| **Sc. 5 Wave / Energy / Jerk** | `1.44x / 2.420 kWh / 0.27` | **`1.17x / 2.704 kWh / 0.33`** | `1.32x / 2.840 kWh / 0.39` | `1.16x / 2.873 kWh / 0.46` |
| **Sc. 11 highD Energy / Wave / Flips/min** | `4.196 kWh / 0.48x / 3.14` | **`3.619 kWh / 0.50x / 6.21`** | `3.734 kWh / 0.61x / 6.29` | `3.615 kWh / 0.71x / 5.29` |
| **Zhu 403 Col / Near-Crash** | `0 / 0` | **`0 / 0`** | `0 / 0` | `0 / 0` |
| **Zhu 403 Mean Hw / \|Jerk\|** | `1.559 s / 0.716 m/s^3` | **`1.492 s / 0.939 m/s^3`** | `1.484 s / 0.896 m/s^3` | `1.472 s / 0.926 m/s^3` |
| **Pure-Delay `0/100/200/300 ms` (0 cm)** | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** (`minG=3.33m`) | `0 / 0 / 0 / 0` (`minG=3.51m`) | `0 / 0 / 0 / 0` (`minG=4.32m`) |
| **Delay+Noise `0/100/200/300 ms` (0/15/30/50 cm)** | `0 / 0 / 0 / 1 (93)` | **`0 / 0 / 0 / 3 (6)`** | `0 / 0 / 0 / 2 (4)` | `0 / 0 / 0 / 3 (26)` |
