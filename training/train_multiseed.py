"""
Reproducible multi-seed TD3 training and evaluation.

Trains every (variant, seed) pair in a recipe file from scratch, evaluates each
resulting policy with the same fixed protocol, and reports mean +/- std across
seeds. Nothing is hand-picked: every seed that finishes is reported.

Usage (from the repository root):

    # Everything: train all seeds, evaluate, aggregate
    python training/train_multiseed.py all --config configs/clean_recipe.json --jobs 4

    # Or step by step
    python training/train_multiseed.py train     --config configs/clean_recipe.json --jobs 4
    python training/train_multiseed.py evaluate  --config configs/clean_recipe.json --jobs 4
    python training/train_multiseed.py aggregate --config configs/clean_recipe.json

    # Evaluate any extra checkpoints with the same protocol, as reference rows
    python training/train_multiseed.py evaluate --config configs/clean_recipe.json \
        --reference models/TD3_74_T12.zip models/TD3_76_T3.zip

Outputs go to results/<recipe name>/:
    models/<run_id>.zip, models/<run_id>_vecnormalize.pkl
    logs/<run_id>.train.log, logs/<run_id>.eval.log
    eval/<run_id>.json            per-model metrics
    summary.json, summary.md      mean +/- std per variant
    environment.json              git commit, Python and package versions
"""
import argparse
import contextlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.config import MODELS_DIR  # noqa: E402

SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


# --------------------------------------------------------------------------- #
# Paths and recipe
# --------------------------------------------------------------------------- #
def load_recipe(path):
    with open(path, "r", encoding="utf-8") as f:
        recipe = json.load(f)
    out = PROJECT_ROOT / "results" / recipe["name"]
    for sub in ("models", "logs", "eval"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return recipe, out


def run_ids(recipe):
    for variant in recipe["variants"]:
        for seed in recipe["seeds"]:
            yield variant, seed, f"{recipe['name']}_{variant}_s{seed}"


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _train_one(recipe, out, variant, seed, run_id):
    dst = out / "models" / f"{run_id}.zip"
    if dst.exists():
        return run_id, "skipped (already trained)"
    v = recipe["variants"][variant]
    cmd = [
        sys.executable, str(PROJECT_ROOT / recipe.get("trainer", "training/train_td3_accel.py")),
        "--timesteps", str(recipe["timesteps"]),
        "--lr", str(recipe["lr"]),
        "--gradient-steps", str(recipe["gradient_steps"]),
        "--target-noise", str(recipe["target_noise"]),
        "--obs-dim", str(v["obs_dim"]),
        "--seed", str(seed),
        "--run-id", run_id,
        "--no-update-active",
    ]
    env = dict(os.environ, **SINGLE_THREAD_ENV)
    log_path = out / "logs" / f"{run_id}.train.log"
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        return run_id, f"FAILED (exit {proc.returncode}, see {log_path})"
    # train_td3_accel.py saves into models/; move the result into the recipe folder
    for name in (f"{run_id}.zip", f"{run_id}_vecnormalize.pkl"):
        shutil.move(str(MODELS_DIR / name), str(out / "models" / name))
    shutil.rmtree(MODELS_DIR / "checkpoints" / run_id, ignore_errors=True)
    return run_id, f"ok ({(time.time() - t0) / 60:.1f} min)"


def cmd_train(recipe, out, jobs):
    todo = list(run_ids(recipe))
    print(f"Training {len(todo)} runs with {jobs} parallel jobs -> {out / 'models'}")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_train_one, recipe, out, *t) for t in todo]
        for f in as_completed(futs):
            rid, status = f.result()
            print(f"  {rid}: {status}", flush=True)


# --------------------------------------------------------------------------- #
# Evaluation (one fixed protocol for every model)
# --------------------------------------------------------------------------- #
def _f(x):
    """JSON-safe float."""
    x = float(x)
    return None if not np.isfinite(x) else x


def evaluate_model(model_path):
    """Run the fixed evaluation protocol on one checkpoint and return flat metrics."""
    from dii.human_comparison import np_td3
    from dii.human_comparison import zhu_exact as ZE
    import scipy.io as sio
    from evaluation.evaluate_all_scenarios import evaluate_model_on_scenarios, get_scenarios
    from evaluation.driver_intuitiveness import run_driver_intuitiveness_suite
    from scripts.evaluate_sensor_robustness import ROBUSTNESS_CONFIGS

    model_path = str(model_path)
    scenarios = get_scenarios()
    m = {"model": model_path}

    # 1. Zhu et al. (2020) NGSIM I-80 test set, 403 human car-following events
    test_mat = PROJECT_ROOT / "dii" / "human_comparison" / "zhu2020_data" / "testSet.mat"
    events = [x for x in sio.loadmat(str(test_mat))["validationData"][:, 0]]
    actor = np_td3.NumpyTD3(model_path)
    hw, jerk, ttc, min_ttc, coll, near, vf, vl_ = [], [], [], [], 0, 0, [], []
    for e in events:
        g, v, vl, a, c = ZE.rollout("RL", e, actor)
        mm = ZE.metrics(g, v, vl, a)
        hw.append(mm["headway"]); jerk.append(mm["jerk"]); ttc.append(mm["ttc"])
        min_ttc.append(mm["min_ttc"])
        coll += int(g.min() < 0); near += int(bool(c))
        vf.append(np.mean(v)); vl_.append(np.mean(vl))
    hw, jerk, ttc = np.concatenate(hw), np.concatenate(jerk), np.concatenate(ttc)
    m["ngsim_collisions"] = coll
    m["ngsim_near_crashes"] = near
    m["ngsim_mean_headway_s"] = _f(np.mean(hw))
    m["ngsim_mean_abs_jerk"] = _f(np.mean(jerk))
    m["ngsim_min_ttc_s"] = _f(np.min(min_ttc))
    m["ngsim_pct_ttc_below_3s"] = _f(np.mean(ttc < 3.0) * 100)
    m["ngsim_speed_ratio_pct"] = _f(np.mean(vf) / np.mean(vl_) * 100)

    # 2. The 11 operational scenarios: safety, jerk, energy, wave damping
    with contextlib.redirect_stdout(io.StringIO()):
        sc = evaluate_model_on_scenarios(model_path, scenarios=scenarios)
    m["sc_collision_scenarios"] = int(sum(r["collisions_rl"] > 0 for r in sc.values()))
    m["sc_min_gap_m"] = _f(min(r["min_gap_rl"] for r in sc.values()))
    m["sc_mean_jerk"] = _f(np.mean([r["mean_jerk_rl"] for r in sc.values()]))
    m["sc_total_energy_kwh"] = _f(sum(r["energy_rl"] for r in sc.values()))
    for sid, r in sc.items():
        m[f"sc.{sid}.min_gap_m"] = _f(r["min_gap_rl"])
        m[f"sc.{sid}.energy_kwh"] = _f(r["energy_rl"])
        m[f"sc.{sid}.wave_ratio"] = _f(r["damping_rl"])

    # 3. Driver Intuitiveness Index, cut-in exposure, IDM human similarity
    with contextlib.redirect_stdout(io.StringIO()):
        dii = run_driver_intuitiveness_suite(model_path, scenarios=scenarios, save_outputs=False)
    rl = dii["overall_dii"]["RL"]
    m["dii"] = _f(rl["DII"])
    for k in ("C1", "C2", "C3", "C4", "C5", "rear_decoupling"):
        m[f"dii_{k}"] = _f(rl[k])
    m["dii_rms_jerk"] = _f(rl["raw"]["rms_jerk"])
    m["dii_flips_per_min"] = _f(rl["raw"]["sign_changes_per_min"])
    m["cutin_peak_x_ratio"] = _f(rl["cut_in"]["max_x_ratio"])
    m["cutin_t_breach_s"] = _f(rl["cut_in"]["t_x_breach"])
    m["cutin_p"] = _f(rl["cut_in"]["p_cut_in"])
    m["idm_similarity_gap_matched"] = _f(dii["overall_idm_gap"]["RL"]["human_similarity"])
    m["idm_similarity_default"] = _f(dii["overall_idm_def"]["RL"]["human_similarity"])

    # 4. Perception robustness sweep (delay + noise)
    for cfg in ROBUSTNESS_CONFIGS:
        np.random.seed(42)
        with contextlib.redirect_stdout(io.StringIO()):
            r = evaluate_model_on_scenarios(model_path, scenarios=scenarios,
                                            sensor_delay=cfg["delay"], sensor_noise=cfg["noise"])
        tag = f"{int(round(cfg['delay'] * 1000))}ms_{int(round(cfg['noise'] * 100))}cm"
        m[f"robust_{tag}_collision_scenarios"] = int(sum(x["collisions_rl"] > 0 for x in r.values()))
        m[f"robust_{tag}_min_gap_m"] = _f(min(x["min_gap_rl"] for x in r.values()))
    return m


def _eval_one(model_path, out_json, log_path):
    if Path(out_json).exists():
        return str(model_path), "skipped (already evaluated)"
    os.environ.update(SINGLE_THREAD_ENV)
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        m = evaluate_model(model_path)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    return str(model_path), f"ok ({(time.time() - t0) / 60:.1f} min)"


def cmd_evaluate(recipe, out, jobs, references=()):
    todo = []
    for _, _, rid in run_ids(recipe):
        p = out / "models" / f"{rid}.zip"
        if p.exists():
            todo.append((p, out / "eval" / f"{rid}.json", out / "logs" / f"{rid}.eval.log"))
        else:
            print(f"  {rid}: no model, skipping")
    for ref in references:
        p = Path(ref).resolve()
        todo.append((p, out / "eval" / f"reference_{p.stem}.json", out / "logs" / f"reference_{p.stem}.eval.log"))
    print(f"Evaluating {len(todo)} models with {jobs} parallel jobs")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_eval_one, *t) for t in todo]
        for f in as_completed(futs):
            name, status = f.result()
            print(f"  {Path(name).name}: {status}", flush=True)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
HEADLINE = [
    ("dii", "DII (0-100)", 1),
    ("dii_flips_per_min", "Accel sign flips / min", 1),
    ("dii_rms_jerk", "RMS jerk (m/s^3)", 2),
    ("sc_collision_scenarios", "Scenarios with collisions (of 11)", 1),
    ("sc_min_gap_m", "Min gap, 11 scenarios (m)", 2),
    ("sc.sinusoidal_string_stability.wave_ratio", "Sc. 5 wave ratio", 2),
    ("sc.urban_stop_and_go.energy_kwh", "Sc. 2 urban energy (kWh)", 3),
    ("cutin_peak_x_ratio", "Peak cut-in ratio s_f/X", 2),
    ("idm_similarity_gap_matched", "IDM similarity (gap-matched)", 3),
    ("ngsim_collisions", "NGSIM 403 collisions", 0),
    ("ngsim_mean_headway_s", "NGSIM mean headway (s)", 3),
    ("ngsim_mean_abs_jerk", "NGSIM mean abs jerk (m/s^3)", 3),
    ("robust_200ms_30cm_collision_scenarios", "Collision scenarios @ 200 ms / 30 cm", 1),
    ("robust_300ms_50cm_collision_scenarios", "Collision scenarios @ 300 ms / 50 cm", 1),
]


def _stats(vals):
    a = np.array([v for v in vals if v is not None], dtype=float)
    if a.size == 0:
        return None
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def cmd_aggregate(recipe, out):
    per_variant = {}
    for variant, seed, rid in run_ids(recipe):
        p = out / "eval" / f"{rid}.json"
        if p.exists():
            per_variant.setdefault(variant, {})[seed] = json.load(open(p, encoding="utf-8"))
    refs = {p.stem.replace("reference_", ""): json.load(open(p, encoding="utf-8"))
            for p in sorted((out / "eval").glob("reference_*.json"))}

    summary = {"recipe": recipe, "variants": {}, "references": refs}
    for variant, seeds in per_variant.items():
        keys = sorted({k for m in seeds.values() for k in m if k != "model"})
        summary["variants"][variant] = {
            "seeds": sorted(seeds),
            "stats": {k: _stats([seeds[s].get(k) for s in seeds]) for k in keys},
            "per_seed": seeds,
        }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Markdown table: mean +/- std (n seeds) per variant, reference checkpoints alongside
    variants = list(summary["variants"])
    cols = [f"{v} (n={len(summary['variants'][v]['seeds'])})" for v in variants] + list(refs)
    lines = [f"# {recipe['name']}: mean ± std across seeds", "",
             f"{recipe['timesteps']:,} timesteps per run, seeds {recipe['seeds']}. "
             "Reference columns are single checkpoints evaluated with the same protocol.", "",
             "| Metric | " + " | ".join(cols) + " |",
             "| :--- | " + " | ".join([":---:"] * len(cols)) + " |"]
    for key, label, nd in HEADLINE:
        row = []
        for v in variants:
            s = summary["variants"][v]["stats"].get(key)
            row.append("—" if s is None else f"{s['mean']:.{nd}f} ± {s['std']:.{nd}f}")
        for r in refs.values():
            x = r.get(key)
            row.append("—" if x is None else f"{x:.{nd}f}")
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    lines += ["", "Per-seed values are in `summary.json` under `variants.<variant>.per_seed`."]

    # Optional: held-out suite (evaluation/heldout_eval.py), if it was run on these seeds
    # with names <variant>_s<seed>, e.g.  --models 6d_s0=results/<name>/models/<name>_6d_s0.zip ...
    ho_path = out / "heldout_results.json"
    try:
        from evaluation.heldout_eval import summarize as ho_summarize
    except ImportError:
        ho_summarize = None
    if ho_path.exists() and ho_summarize is not None:
        ho = json.load(open(ho_path, encoding="utf-8"))
        ho_s = ho_summarize(ho["results"], ho["controllers"], ho["scenarios"])
        ho_keys = [("scenarios_with_collision", "Scenarios with collisions (of %d)" % len(ho["scenarios"]), 1),
                   ("worst_min_gap_m", "Worst min gap (m)", 2),
                   ("mean_abs_jerk", "Mean abs jerk (m/s^3)", 2),
                   ("energy_vs_accbcc_geomean", "Energy vs ACC+BCC (geo. mean)", 3),
                   ("median_speed_std_amp", "Median speed-oscillation amplification", 2),
                   ("scenarios_amplifying", "Scenarios amplifying (>1)", 1)]
        baselines = [c for c in ho["controllers"] if c in ("ACC", "BCC", "ACC+BCC", "IDM")]
        summary["heldout"] = {"per_controller": ho_s, "variants": {}}
        hcols = [f"{v} (n={len(summary['variants'][v]['seeds'])})" for v in variants] + baselines
        lines += ["", "## Held-out suite (never used in training or model selection)", "",
                  "| Metric | " + " | ".join(hcols) + " |",
                  "| :--- | " + " | ".join([":---:"] * len(hcols)) + " |"]
        for key, label, nd in ho_keys:
            row = []
            for v in variants:
                vals = [ho_s[f"{v}_s{s}"][key] for s in summary["variants"][v]["seeds"] if f"{v}_s{s}" in ho_s]
                st = _stats(vals)
                summary["heldout"]["variants"].setdefault(v, {})[key] = st
                row.append("—" if st is None else f"{st['mean']:.{nd}f} ± {st['std']:.{nd}f}")
            row += [f"{ho_s[b][key]:.{nd}f}" for b in baselines]
            lines.append(f"| {label} | " + " | ".join(row) + " |")
        with open(out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# Environment record
# --------------------------------------------------------------------------- #
def write_environment(out):
    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True).strip())
    except Exception:
        commit, dirty = None, None
    info = {
        "git_commit": commit, "git_dirty": dirty,
        "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "packages": {m: ver(m) for m in ("numpy", "scipy", "torch", "gymnasium", "stable_baselines3", "pandas")},
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(out / "environment.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "evaluate", "aggregate", "all"])
    ap.add_argument("--config", default="configs/clean_recipe.json")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--reference", nargs="*", default=[],
                    help="Extra checkpoints to evaluate with the same protocol (reported as single rows)")
    ap.add_argument("--timesteps", type=int, default=None, help="Override recipe timesteps (smoke tests only)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="Override recipe seeds (smoke tests only)")
    ap.add_argument("--name", default=None, help="Override recipe name / output folder (smoke tests only)")
    args = ap.parse_args()

    recipe_path = Path(args.config)
    if not recipe_path.is_absolute():
        recipe_path = PROJECT_ROOT / recipe_path
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    if args.timesteps:
        recipe["timesteps"] = args.timesteps
    if args.seeds:
        recipe["seeds"] = args.seeds
    if args.name:
        recipe["name"] = args.name
    tmp = PROJECT_ROOT / "results" / recipe["name"]
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    recipe, out = load_recipe(tmp / "recipe.json")

    write_environment(out)
    if args.command in ("train", "all"):
        cmd_train(recipe, out, args.jobs)
    if args.command in ("evaluate", "all"):
        cmd_evaluate(recipe, out, args.jobs, args.reference)
    if args.command in ("aggregate", "all"):
        cmd_aggregate(recipe, out)


if __name__ == "__main__":
    main()
