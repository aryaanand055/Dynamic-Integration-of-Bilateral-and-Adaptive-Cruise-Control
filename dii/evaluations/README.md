# Evaluation scripts (Zhu et al. 2020 measures, NGSIM and repo scenarios)

Scripts and small result files from the TD3_57 / TD3_67 / TD3_68 / TD3_70 evaluations.

| Folder | What it holds |
|---|---|
| `td3_67_ngsim/` | NGSIM I-80 replay (Zhu 2020 protocol) for TD3_57 and TD3_67, ablation runs, jerk-source check, CDF plot |
| `zhu_on_scenarios/` | Zhu 2020 measures (TTC<5 s, headway, jerk, collisions/near-crashes, RMSPE, KS) computed per scenario on the 11 repo scenarios, with NGSIM tables appended (CSV, JSON, PDF) |
| `td3_68/` | TD3_68 (commit fc67ba2) NGSIM and scenario runs, compared against code at 5fa0785 |
| `td3_70/` | TD3_70 (commit 839c05e) NGSIM and broad-measure re-check |

Notes:
- The scripts were run from `/mnt/project-files/dii/...` and hardcode those paths (NGSIM `.mat` data, model zips, output folders). To run from the repo, point them at `dii/human_comparison/zhu2020_data/` and `dii/human_comparison/np_td3.py`.
- Model weights (`TD3_57_be303cf.zip`, TD3_68, TD3_69 seeds) and the large per-step distribution files (`*_test_dists.npz`) are not committed. TD3_57 can be rebuilt from commit be303cf.
- The `*_dii_*.json` / `code_5fa0785_*.json` files hold the older 0-100 DII outputs and are kept only for reference; current reporting uses the Zhu 2020 measures only.
