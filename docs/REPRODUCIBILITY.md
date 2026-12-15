# Reproducibility

This page explains how to get every reported RL number from a clean checkout. There are two kinds of model:

1. **The two final models** (`TD3_74_T12`, 6D observation; `TD3_76_T3`, 9D observation). They were made by a long chain of fine-tunes and weight-averaged "model soups" (see `docs/l_training_log.md`, phases 26–38). They cannot be retrained exactly from this repository, so they are published as files.
2. **The clean recipe** (`configs/clean_recipe.json`). This is one from-scratch training setup, run with 5 seeds for each observation size. Every seed is reported, with no checkpoint picking, no soups and no fine-tuning.

## 1. Get the models

All model files are attached to the GitHub release **`models-v1`** (Releases → models-v1). Every file has a SHA-256 checksum in `SHA256SUMS`:

| File | SHA-256 |
| :--- | :--- |
| `TD3_74_T12.zip` | `93045d41a2680e5bf2980cd0d05d2c47548e68b0aded2ec4c75dd850de806934` |
| `TD3_74_T12_vecnormalize.pkl` | `61461681523952d479f85f9947f3f4f343a7feddbf10a9aaf3cb5c14f292ce53` |
| `TD3_76_T3.zip` (= root `td3_accel_agent.zip`) | `7501f9d8c4342924afeb7f642a0543fd51b10804d8b345e34c6760cddad1c9e0` |
| `TD3_76_T3_vecnormalize.pkl` | `9dd0ee9d110e35eed741ddeb70238f7b1287cec18e8db221dbff2f7b34856f3d` |
| `clean_recipe_v1_{6d,9d}_s{0..4}.zip` + `_vecnormalize.pkl` | see `SHA256SUMS` in the release |

Put the final models in `models/` and the clean-recipe models in `results/clean_recipe_v1/models/`, then check them:

```bash
sha256sum -c SHA256SUMS
```

The final models were trained on Windows 10 with Python 3.11.9, SB3 2.8.0, PyTorch 2.11.0 (CPU), NumPy 2.4.4 and Gymnasium 1.2.3 (from `system_info.txt` inside each zip).

**Loading on other Python versions.** SB3 checkpoints store the learning-rate schedule as pickled Python bytecode, which only loads on the Python version that saved it. A 3.11 checkpoint can crash the interpreter on 3.13. Always load through `simulation.config.load_td3(path)`, which replaces the stored schedule. All scripts in this repository now do this.

## 2. Check the final models' reported numbers

```bash
python scripts/benchmark_td3_69.py --model models/TD3_74_T12.zip     # NGSIM 403 + 11 scenarios
python scripts/benchmark_td3_69.py --model models/TD3_76_T3.zip
python scripts/evaluate_sensor_robustness.py --model models/TD3_76_T3.zip
```

On Linux with Python 3.13, these match the JSONs produced on the original Windows machine to within 0.03 m in min gap and 0.02 m/s³ in mean jerk. Small differences come from floating-point differences between platforms.

## 3. Rerun the clean multi-seed recipe

```bash
python training/train_multiseed.py all --config configs/clean_recipe.json --jobs 4 \
    --reference models/TD3_74_T12.zip models/TD3_76_T3.zip
```

This trains 10 runs (5 seeds × 6D/9D, 350k timesteps each), evaluates every run with one fixed protocol, and writes `results/clean_recipe_v1/summary.md` and `summary.json` with mean ± std. The protocol covers NGSIM 403, the 11 scenarios, DII, cut-in exposure, IDM similarity, and 4 perception-degradation levels. Each run trains single-threaded (`OMP_NUM_THREADS=1`), so results don't depend on how many runs share the machine. On a 4-core machine the whole job takes about 35 minutes to train and 5 minutes to evaluate. You can rerun any stage on its own with `train`, `evaluate` or `aggregate`. Finished runs are skipped.

To add the held-out suite (`evaluation/heldout_eval.py`), run it on the same seeds with names `<variant>_s<seed>` and run `aggregate` again:

```bash
python -m evaluation.heldout_eval --workers 4 \
    --models 6d_s0=results/clean_recipe_v1/models/clean_recipe_v1_6d_s0.zip ... 9d_s4=... \
    --out results/clean_recipe_v1/heldout_results.json --md results/clean_recipe_v1/heldout_tables.md
python training/train_multiseed.py aggregate
```

`results/clean_recipe_v1/environment.json` records the commit, Python and package versions of the run.

## 4. Clean-recipe results (run of 2026-12-15)

The full tables are in `results/clean_recipe_v1/summary.md`. Main points:

- **9D recipe: 4 of 5 seeds are collision-free** on the 11 scenarios, under all perception-degradation levels, and on all 30 held-out scenarios. Seed 4 collides in 5/11 scenarios and 11/30 held-out scenarios. Mean DII 90.6 ± 2.6, against 93.0 for the hand-refined TD3_76_T3.
- **6D recipe: no seed is collision-free.** It collides in 4.0 ± 1.7 of 11 scenarios and 11 ± 8 of 30 held-out scenarios, with DII 84.7 ± 5.9. The 6D result (TD3_74_T12) depends on its fine-tuning lineage and does not come out of a from-scratch run of this length.
- **Wave damping is not reproduced from scratch.** The scenario 5 wave ratio is 1.45 ± 0.42 for 9D and 1.88 ± 0.47 for 6D, against 0.97 for TD3_76_T3. On the held-out suite, the 9D median speed-oscillation amplification is 1.07 ± 0.07, the same as BCC (1.04). IDM is lower (0.89).
- **Energy holds up.** Held-out energy relative to ACC+BCC is 0.80 ± 0.16 for 9D and 0.63 ± 0.13 for 6D.
- **The 6D seeds collide only with ideal perception.** Every 6D seed has 0 collisions at 100, 200 and 300 ms of delay with noise. In that setting, `RLCity.driver_decision()` turns on its noise-aware predictive AEB floor, which is gated on `sensor_delay > 0 or sensor_noise > 0`. The robustness sweep is therefore measuring the AEB layer, not the policy. This is more evidence for running the with/without-safety-layer ablation.
- **NGSIM 403 shows no collisions for any model,** including the untrained smoke-test policies. NGSIM collisions therefore can't tell controllers apart while the RL safety layer in `simulation/rl_city.py` (AEB envelope, command filter) is active.

## 5. What this means for the paper

- Report the clean-recipe 9D numbers as mean ± std over seeds. Present TD3_74_T12 / TD3_76_T3 as the best single policies, and describe how they were made (fine-tune chain + soups).
- The 6D-vs-9D comparison is now a proper ablation with 5 seeds per arm.
- If you claim a result for "the method", it should hold for the recipe, not only for the hand-refined checkpoint. Today that is true for safety (4/5 seeds) and energy, but not for wave damping.
