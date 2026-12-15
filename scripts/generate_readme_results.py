"""
Regenerate every README results table and figure from saved TD3 checkpoints.

This script only *calls* the repository's existing evaluation code; it does not change how any
controller, scenario or metric behaves:

  * evaluation/driver_intuitiveness.run_driver_intuitiveness_suite  -> DII, cut-in / X-factor,
    IDM human-similarity tables (11 curated scenarios, ACC / BCC / ACC+BCC / RL / IDM refs)
    and plots/dii_comparison, cut_in_vulnerability, idm_comparison figures
  * evaluation/evaluate_all_scenarios.evaluate_model_on_scenarios    -> per-scenario energy,
    shockwave ratio, collisions (nominal), and the sensor-robustness sweep using the
    ROBUSTNESS_CONFIGS of scripts/evaluate_sensor_robustness.py (same np.random.seed(42))
  * dii/human_comparison/zhu_exact.rollout + metrics, np_td3.NumpyTD3 -> Zhu et al. (2020)
    NGSIM I-80 403-event held-out test set (same protocol as scripts/benchmark_td3_69.py)
  * evaluation/run_headless.run_headless                             -> simulation_results / energy_consumption
  * tests/test_leader_stop_plot.simulate_and_plot                    -> leader_stop_restart_comparison
  * evaluation/evaluate_analytics.evaluate                           -> analytics_plot (6-D models only:
    that script builds AccelTrafficEnv() with its default obs_dim=6)

Outputs (nothing is written to models/):
  docs/readme_results.md    machine-generated Markdown tables (pasted / referenced by readme.md)
  docs/readme_results.json  raw numbers per model + aggregates
  plots/*_track_a.png, plots/*_track_b.png and the un-suffixed canonical figures
  logs/generate_readme_results.log  full stdout of the evaluation code

Usage (from the repository root):
  .venv\\Scripts\\python.exe scripts/generate_readme_results.py
  .venv\\Scripts\\python.exe scripts/generate_readme_results.py \\
      --track-a models/TD3_74_T12.zip models/TD3_74_T12_seed1.zip \\
      --track-b models/TD3_76_T3.zip models/TD3_76_T3_seed1.zip
When more than one model is given for a track, RL numbers are reported as mean +/- std (sample std,
ddof=1) across those models; figures are drawn from the first model of each track.
"""
import argparse
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# stable_baselines3 must be imported before np_td3 (np_td3 installs an SB3 stub only if SB3 is absent)
import stable_baselines3  # noqa: F401,E402

from simulation.config import DEFAULT_SIM_PARAMS  # noqa: E402
from evaluation.evaluate_all_scenarios import get_scenarios, evaluate_model_on_scenarios  # noqa: E402
from evaluation import driver_intuitiveness as DI  # noqa: E402

DEFAULT_TRACK_A = ["models/TD3_74_T12.zip"]
DEFAULT_TRACK_B = ["models/TD3_76_T3.zip"]
TRACK_LABEL = {"A": "Track A (6-D obs)", "B": "Track B (9-D obs)"}
BASELINES = ["ACC", "BCC", "ACC+BCC"]
IDM_REFS = ["IDM_gap_matched", "IDM_default"]
CTRL_LABEL = {"ACC": "ACC", "BCC": "BCC", "ACC+BCC": "ACC+BCC",
              "IDM_gap_matched": "IDM (Gap-Ref)", "IDM_default": "IDM (Default)"}


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else (str(f))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def stat(vals):
    vals = [float(v) for v in vals]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals), "values": vals}


def fmt(vals, nd=2, suffix=""):
    """Single value -> '1.23'; several seeds -> '1.23 ± 0.04'."""
    if not isinstance(vals, (list, tuple)):
        vals = [vals]
    vals = [float(v) for v in vals]
    if any(not math.isfinite(v) for v in vals):
        return "inf" if len(vals) == 1 else "/".join(f"{v:.{nd}f}" for v in vals)
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}{suffix}"
    return f"{np.mean(vals):.{nd}f} ± {np.std(vals, ddof=1):.{nd}f}{suffix}"


def git_rev():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "simulation", "env", "evaluation"],
                                        cwd=REPO, text=True).strip()
        return rev + (" (+uncommitted changes under simulation/env/evaluation)" if dirty else "")
    except Exception:
        return "unknown"


def model_obs_dim(path):
    from dii.human_comparison import np_td3
    return int(np_td3.NumpyTD3(str(path)).observation_space.shape[0])


def rel(p):
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------------------------
# evaluations (each just calls existing repo code)
# ----------------------------------------------------------------------------------------------
def run_dii(model_path, scenarios):
    sim = dict(DEFAULT_SIM_PARAMS)
    return DI.run_driver_intuitiveness_suite(str(model_path), scenarios=scenarios, save_outputs=False, sim_params=sim)


def run_scenarios_and_robustness(model_path, scenarios, robustness=True):
    from scripts.evaluate_sensor_robustness import ROBUSTNESS_CONFIGS
    cfgs = ROBUSTNESS_CONFIGS if robustness else ROBUSTNESS_CONFIGS[:1]
    out = {}
    for cfg in cfgs:
        np.random.seed(42)  # identical to scripts/evaluate_sensor_robustness.py
        res = evaluate_model_on_scenarios(str(model_path), scenarios=scenarios,
                                          sensor_delay=cfg["delay"], sensor_noise=cfg["noise"])
        out[cfg["name"]] = {"config": cfg, "scenarios": res}
    return out


def zhu_events(limit=None):
    import scipy.io as sio
    mat = REPO / "dii" / "human_comparison" / "zhu2020_data" / "testSet.mat"
    ev = [x for x in sio.loadmat(str(mat))["validationData"][:, 0]]
    return ev[:limit] if limit else ev


def summarize_zhu(per_event, collisions, near_crashes, speeds):
    """Aggregate exactly like scripts/benchmark_td3_69.evaluate_model_benchmark."""
    cat = {k: np.concatenate([m[k] for m in per_event]) for k in ("ttc", "headway", "jerk")}
    min_ttcs = [m["min_ttc"] for m in per_event]
    fs, ls = speeds
    return {
        "events": len(per_event),
        "collisions": int(collisions),
        "near_crashes": int(near_crashes),
        "mean_headway": float(np.mean(cat["headway"])),
        "median_headway": float(np.median(cat["headway"])),
        "p5_headway": float(np.percentile(cat["headway"], 5)),
        "p95_headway": float(np.percentile(cat["headway"], 95)),
        "mean_jerk": float(np.mean(cat["jerk"])),
        "min_ttc": float(np.min(min_ttcs)),
        "time_below_3s_ttc": float(np.mean(cat["ttc"] < 3.0) * 100),
        "speed_ratio_pct": float(np.mean(fs) / np.mean(ls) * 100),
    }


def run_zhu(ctrl, events, model=None):
    from dii.human_comparison import zhu_exact as ZE
    per, coll, near, fs, ls = [], 0, 0, [], []
    for e in events:
        g, v, vl, a, c = ZE.rollout(ctrl, e, model)
        per.append(ZE.metrics(g, v, vl, a))
        coll += int(g.min() < 0)
        near += int(bool(c))
        fs.append(np.mean(v)); ls.append(np.mean(vl))
    return summarize_zhu(per, coll, near, (fs, ls))


def run_zhu_human(events):
    from dii.human_comparison import zhu_exact as ZE
    DT = ZE.DT
    per = [ZE.metrics(e[:, 0], e[:, 1], e[:, 3], np.r_[0.0, np.diff(e[:, 1]) / DT][1:]) for e in events]
    return summarize_zhu(per, 0, 0, ([np.mean(e[:, 1]) for e in events], [np.mean(e[:, 3]) for e in events]))


def make_figures(track, model_path, dii_res, plots_dir, log):
    """Per-track figures from the first model of a track. Returns {figure_name: path}."""
    sfx = f"_track_{track.lower()}"
    scen = [s for s in get_scenarios() if s["id"] in dii_res["all_dii"]]
    figs = {}
    p = plots_dir / f"dii_comparison{sfx}.png"
    DI.generate_dii_plots(dii_res["all_dii"], scen, output_png=p); figs["dii_comparison"] = p
    p = plots_dir / f"cut_in_vulnerability{sfx}.png"
    DI.generate_cut_in_plots(dii_res["all_dii"], scen, output_png=p); figs["cut_in_vulnerability"] = p
    p = plots_dir / f"idm_comparison{sfx}.png"
    DI.generate_idm_plots(dii_res["idm_comp_gap_all"], dii_res["idm_comp_def_all"], scen, output_png=p)
    figs["idm_comparison"] = p

    from tests.test_leader_stop_plot import simulate_and_plot
    p = plots_dir / f"leader_stop_restart_comparison{sfx}.png"
    simulate_and_plot(str(model_path), output_png=p); figs["leader_stop_restart_comparison"] = p

    # run_headless always writes plots/simulation_results.png + plots/energy_consumption.png;
    # copy them to track-suffixed names right after each call.
    from evaluation.run_headless import run_headless
    from simulation.config import PLOTS_DIR
    run_headless(str(model_path))
    for name in ("simulation_results", "energy_consumption"):
        dst = plots_dir / f"{name}{sfx}.png"
        if (PLOTS_DIR / f"{name}.png").resolve() != dst.resolve():
            shutil.copyfile(PLOTS_DIR / f"{name}.png", dst)
        figs[name] = dst

    if model_obs_dim(model_path) == 6:
        from evaluation.evaluate_analytics import evaluate as analytics_eval
        np.random.seed(0)
        p = plots_dir / f"analytics_plot{sfx}.png"
        analytics_eval(str(model_path), output_plot=p); figs["analytics_plot"] = p
    else:
        log(f"  [skip] analytics_plot for {rel(model_path)}: evaluation/evaluate_analytics.py builds a 6-D env")
    import matplotlib.pyplot as plt
    plt.close("all")
    return figs


# ----------------------------------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------------------------------
def build_markdown(R):
    tracks = [t for t in ("A", "B") if R["tracks"].get(t)]
    models = {t: [m["model"] for m in R["tracks"][t]] for t in tracks}
    base_src = R["baseline_source"]
    L = []
    w = L.append
    w("<!-- MACHINE-GENERATED by scripts/generate_readme_results.py - do not edit by hand. -->")
    w("# README results (machine-generated)")
    w("")
    w(f"- Generated: {R['meta']['generated']} (git `{R['meta']['git']}`)")
    for t in tracks:
        w(f"- **RL {TRACK_LABEL[t]}**: " + ", ".join(f"`{m}`" for m in models[t])
          + (f" — values are mean ± std over {len(models[t])} models" if len(models[t]) > 1 else ""))
    w(f"- ACC / BCC / ACC+BCC / IDM rows do not depend on the RL model; they are taken from the `{base_src}` run.")
    w("- Rerun: `.venv\\Scripts\\python.exe scripts/generate_readme_results.py "
      + " ".join(f"--track-{t.lower()} " + " ".join(models[t]) for t in tracks) + "`")
    w("- RL rows include the RLCity supervisory layer (free-cruise FSM, command filter, deadzone, jerk limit, "
      "standstill hold, AEB floor under degraded perception); ACC/BCC/ACC+BCC run without that layer.")
    w("")

    def rl_rows(getter, cols_fmt):
        rows = []
        for t in tracks:
            runs = R["tracks"][t]
            name = ", ".join(Path(m).stem for m in models[t])
            cells = [fmt([getter(r, c) for r in runs], nd, sfx) for c, nd, sfx in cols_fmt]
            rows.append((f"**RL {t}** ({name})", cells))
        return rows

    def base_rows(getter, cols_fmt, ctrls):
        b = R["baseline_run"]
        return [(f"**{CTRL_LABEL[c]}**", [fmt(getter(b, c, col), nd, sfx) for col, nd, sfx in cols_fmt]) for c in ctrls]

    def table(header, rows):
        w("| " + " | ".join(header) + " |")
        w("| :--- | " + " | ".join([":---:"] * (len(header) - 1)) + " |")
        for name, cells in rows:
            w("| " + name + " | " + " | ".join(cells) + " |")
        w("")

    # ---- T1: overall DII --------------------------------------------------------------------
    w("## 1. Overall 11-scenario Driver Intuitiveness Index (DII)")
    w("Source: `evaluation/driver_intuitiveness.py` (`run_driver_intuitiveness_suite`), nominal perception. "
      "Means over the 11 scenarios; Min Gap is the minimum over scenarios; Collision steps are summed.")
    w("")
    cols = [("DII", 1, ""), ("C1", 2, ""), ("C2", 2, ""), ("C3", 2, ""), ("C4", 2, ""), ("rear_decoupling", 2, ""),
            ("rms_jerk", 2, ""), ("sign_changes_per_min", 1, ""), ("wave_ratio", 2, ""), ("min_gap", 2, ""),
            ("collisions", 0, "")]

    def dii_get(m, col):
        if col in ("DII", "C1", "C2", "C3", "C4", "rear_decoupling"):
            return m[col]
        return m["raw"][col]
    hdr = ["Controller", "DII", "C1 Approp", "C2 Smooth", "C3 Calm", "C4 Comfort", "R-Decoup", "RMS Jerk (m/s³)",
           "Flips/min", "Wave Ratio", "Min Gap (m)", "Collision steps"]
    rows = base_rows(lambda b, c, col: dii_get(b["dii"]["overall_dii"][c], col), cols, BASELINES)
    rows += rl_rows(lambda r, col: dii_get(r["dii"]["overall_dii"]["RL"], col), cols)
    rows += base_rows(lambda b, c, col: dii_get(b["dii"]["overall_dii"][c], col), cols, IDM_REFS)
    table(hdr, rows)

    # ---- T2: overall cut-in -----------------------------------------------------------------
    w("## 2. Overall 11-scenario cut-in vulnerability (X-factor)")
    w("Source: same run as Table 1. Max Gap / Peak Ξ / Peak P(cut-in) are maxima over scenarios; "
      "T(s_f>X) and Hw>2 s are summed; CIVI_X and leakage are means.")
    w("")
    cols = [("max_gap", 1, ""), ("max_x_ratio", 2, "×"), ("t_x_breach", 1, ""), ("civi_x", 3, ""),
            ("t_headway_2s", 1, ""), ("p_cut_in", 1, "%"), ("leakage_ratio", 2, "")]
    hdr = ["Controller", "Max Gap (m)", "Peak s_f/X (Ξ)", "Total T(s_f>X) (s)", "Mean CIVI_X", "Total Hw>2 s (s)",
           "Peak Cut-In Prob", "Leakage Ratio"]
    rows = base_rows(lambda b, c, col: b["dii"]["overall_dii"][c]["cut_in"][col], cols, BASELINES)
    rows += rl_rows(lambda r, col: r["dii"]["overall_dii"]["RL"]["cut_in"][col], cols)
    rows += base_rows(lambda b, c, col: b["dii"]["overall_dii"][c]["cut_in"][col], cols, IDM_REFS)
    table(hdr, rows)

    # ---- T3: scenario 6 ---------------------------------------------------------------------
    sid = "three_car_trailing_halt"
    w("## 3. Scenario 6 isolation (`three_car_trailing_halt`, trailing car halts at t = 5 s)")
    w("")
    cols = [("max_gap", 1, ""), ("mean_x", 1, ""), ("max_x_ratio", 2, "×"), ("t_x_breach", 1, ""), ("civi_x", 3, ""),
            ("t_headway_2s", 1, ""), ("p_cut_in", 1, "%")]
    hdr = ["Controller", "Max Gap (m)", "Mean X (m)", "Peak Ξ", "T(s_f>X) (s)", "CIVI_X", "Hw>2 s (s)", "Cut-In Prob"]
    rows = base_rows(lambda b, c, col: b["dii"]["all_dii"][sid][c]["cut_in"][col], cols, BASELINES)
    rows += rl_rows(lambda r, col: r["dii"]["all_dii"][sid]["RL"]["cut_in"][col], cols)
    table(hdr, rows)

    # ---- T4: scenario 11 --------------------------------------------------------------------
    sid = "highway_empirical_highd"
    w("## 4. Scenario 11 isolation (`highway_empirical_highd`, highD / NGSIM empirical highway trace)")
    w("")

    def s11(m, col):
        if col == "DII":
            return m["DII"]
        if col in ("rms_jerk", "sign_changes_per_min", "min_gap"):
            return m["raw"][col]
        return m["cut_in"][col]
    cols = [("DII", 1, ""), ("rms_jerk", 2, ""), ("sign_changes_per_min", 1, ""), ("min_gap", 2, ""), ("max_gap", 1, ""),
            ("max_x_ratio", 2, "×"), ("civi_x", 3, ""), ("p_cut_in", 1, "%")]
    hdr = ["Controller", "DII", "RMS Jerk (m/s³)", "Flips/min", "Min Gap (m)", "Max Gap (m)", "Peak Ξ", "CIVI_X",
           "Cut-In Prob"]
    rows = base_rows(lambda b, c, col: s11(b["dii"]["all_dii"][sid][c], col), cols, BASELINES)
    rows += rl_rows(lambda r, col: s11(r["dii"]["all_dii"][sid]["RL"], col), cols)
    rows += base_rows(lambda b, c, col: s11(b["dii"]["all_dii"][sid][c], col), cols, ["IDM_gap_matched"])
    table(hdr, rows)

    # ---- T5: IDM similarity -----------------------------------------------------------------
    w("## 5. Similarity to the IDM human reference (mean over 11 scenarios)")
    w("Source: same run as Table 1. Human similarity = exp(-accel RMSE / 0.5).")
    w("")
    cols = [("accel_rmse", 3, ""), ("w1_headway", 3, ""), ("human_similarity", 3, "")]
    hdr = ["Controller", "Accel RMSE vs Gap-Ref IDM", "W1 headway vs Gap-Ref (s)", "Similarity (Gap-Ref)",
           "Accel RMSE vs Default IDM", "W1 headway vs Default (s)", "Similarity (Default)"]
    rows = []
    b = R["baseline_run"]
    for c in BASELINES:
        rows.append((f"**{c}**", [fmt(b["dii"]["overall_idm_gap"][c][k], nd) for k, nd, _ in cols]
                     + [fmt(b["dii"]["overall_idm_def"][c][k], nd) for k, nd, _ in cols]))
    for t in tracks:
        runs = R["tracks"][t]
        name = ", ".join(Path(m).stem for m in models[t])
        rows.append((f"**RL {t}** ({name})",
                     [fmt([r["dii"]["overall_idm_gap"]["RL"][k] for r in runs], nd) for k, nd, _ in cols]
                     + [fmt([r["dii"]["overall_idm_def"]["RL"][k] for r in runs], nd) for k, nd, _ in cols]))
    table(hdr, rows)

    # ---- T6: per-scenario energy / shockwave / collisions -------------------------------------
    scen = [s for s in get_scenarios() if s["id"] in R["meta"]["scenarios"]]
    n_sc = len(scen)
    nominal = "Nominal (Ideal)"
    w("## 6. Per-scenario operational metrics (nominal perception)")
    w("Source: `evaluation/evaluate_all_scenarios.py` (`evaluate_model_on_scenarios`). Energy = total traction "
      "energy of all cars (kWh); Wave = max follower deceleration / disturbance deceleration; "
      "Coll = collision steps (front contact, gap < 0.5 m).")
    w("")
    hdr = ["#", "Scenario"] + [f"Energy {c}" for c in BASELINES] + [f"Energy RL {t}" for t in tracks] \
        + [f"Wave {c}" for c in BASELINES] + [f"Wave RL {t}" for t in tracks] + ["Coll ACC/BCC/ACC+BCC"] \
        + [f"Coll RL {t}" for t in tracks] + [f"Min Gap RL {t} (m)" for t in tracks]
    w("| " + " | ".join(hdr) + " |")
    w("| :-: | :--- | " + " | ".join([":---:"] * (len(hdr) - 2)) + " |")
    bs = R["baseline_run"]["scen"][nominal]["scenarios"]
    key = {"ACC": "acc", "BCC": "bcc", "ACC+BCC": "accbcc"}
    all_ids = [s["id"] for s in get_scenarios()]
    for sc in scen:
        sid = sc["id"]
        cells = [str(all_ids.index(sid) + 1), f"`{sid}`"]
        cells += [fmt(bs[sid][f"energy_{key[c]}"], 3) for c in BASELINES]
        cells += [fmt([r["scen"][nominal]["scenarios"][sid]["energy_rl"] for r in R["tracks"][t]], 3) for t in tracks]
        cells += [fmt(bs[sid][f"damping_{key[c]}"], 2, "×") for c in BASELINES]
        cells += [fmt([r["scen"][nominal]["scenarios"][sid]["damping_rl"] for r in R["tracks"][t]], 2, "×") for t in tracks]
        cells += ["/".join(str(int(bs[sid][f"collisions_{key[c]}"])) for c in BASELINES)]
        cells += [fmt([r["scen"][nominal]["scenarios"][sid]["collisions_rl"] for r in R["tracks"][t]], 0) for t in tracks]
        cells += [fmt([r["scen"][nominal]["scenarios"][sid]["min_gap_rl"] for r in R["tracks"][t]], 2) for t in tracks]
        w("| " + " | ".join(cells) + " |")
    w("")

    # ---- T7: robustness ---------------------------------------------------------------------
    if all(len(r["scen"]) > 1 for t in tracks for r in R["tracks"][t]):
        w("## 7. Perception-degradation sweep (11 scenarios)")
        w("Source: `evaluate_model_on_scenarios` with the four `ROBUSTNESS_CONFIGS` of "
          "`scripts/evaluate_sensor_robustness.py` (np.random.seed(42) before each condition). "
          "Cells: scenarios with ≥1 collision step / number of scenarios (total collision steps). The noise-/delay-aware AEB floor "
          "in `RLCity` is active for 6-D (Track A) models only; the baselines get no AEB.")
        w("")
        cfg_names = list(R["baseline_run"]["scen"].keys())
        hdr = ["Condition"] + list(BASELINES) + [f"RL {t}" for t in tracks] + [f"RL {t} mean jerk (m/s³)" for t in tracks]
        w("| " + " | ".join(hdr) + " |")
        w("| :--- | " + " | ".join([":---:"] * (len(hdr) - 1)) + " |")

        def coll_summary(scres, k):
            steps = [int(v[f"collisions_{k}"]) for v in scres.values()]
            return sum(1 for s in steps if s > 0), sum(steps)
        for cn in cfg_names:
            cells = [cn]
            bres = R["baseline_run"]["scen"][cn]["scenarios"]
            for c in BASELINES:
                n, s = coll_summary(bres, key[c]); cells.append(f"{n} / {n_sc} ({s})")
            for t in tracks:
                ns = [coll_summary(r["scen"][cn]["scenarios"], "rl") for r in R["tracks"][t]]
                if len(ns) == 1:
                    cells.append(f"{ns[0][0]} / {n_sc} ({ns[0][1]})")
                else:
                    cells.append(f"{fmt([n for n, _ in ns], 1)} / {n_sc} ({fmt([s for _, s in ns], 1)})")
            for t in tracks:
                cells.append(fmt([np.mean([v["mean_jerk_rl"] for v in r["scen"][cn]["scenarios"].values()])
                                  for r in R["tracks"][t]], 3))
            w("| " + " | ".join(cells) + " |")
        w("")
        if R.get("baseline_mismatch"):
            w(f"Note: baseline collision counts under noise differed between runs ({R['baseline_mismatch']}); "
              f"the table shows the `{base_src}` run.")
            w("")

    # ---- T8: Zhu NGSIM ----------------------------------------------------------------------
    if R.get("zhu_baselines"):
        w("## 8. Real human drivers: Zhu et al. (2020) NGSIM I-80 test set")
        w("Source: `dii/human_comparison/zhu_exact.py` (`rollout`, `metrics`) with the aggregation of "
          "`scripts/benchmark_td3_69.py`; the controller replaces the human follower, the lead replays the recorded "
          "lead speed. Collisions = gap < 0 m; near-crashes = front or rear gap < 0.5 m after 0.5 s.")
        w("")
        cols = [("collisions", 0, ""), ("near_crashes", 0, ""), ("mean_headway", 3, ""), ("median_headway", 3, ""),
                ("p5_headway", 2, ""), ("p95_headway", 2, ""), ("mean_jerk", 3, ""), ("min_ttc", 2, ""),
                ("time_below_3s_ttc", 3, "%"), ("speed_ratio_pct", 1, "%")]
        n_ev = R["zhu_human"]["events"]
        hdr = ["Controller", f"Collisions / {n_ev}", "Near-crashes", "Mean Hw (s)", "Median Hw (s)", "P5 Hw (s)",
               "P95 Hw (s)", "Mean abs jerk (m/s³)", "Min TTC (s)", "Time TTC<3 s", "Speed vs lead"]
        rows = [("**Human (NGSIM data)**", [fmt(R["zhu_human"][k], nd, s) for k, nd, s in cols])]
        rows += [(f"**{c}**", [fmt(R["zhu_baselines"][c][k], nd, s) for k, nd, s in cols]) for c in BASELINES]
        rows += rl_rows(lambda r, col: r["zhu"][col], cols)
        table(hdr, rows)

    # ---- figures -----------------------------------------------------------------------------
    w("## Figures")
    for t in tracks:
        figs = R["figures"].get(t, {})
        if figs:
            w(f"- {TRACK_LABEL[t]} (`{models[t][0]}`): " + ", ".join(f"`{v}`" for v in figs.values()))
    w("")
    if R.get("canonical_figures"):
        w("- Un-suffixed canonical figures (copies): " + ", ".join(f"`{Path(k).name}` ← `{Path(v).name}`" for k, v in R["canonical_figures"].items()))
    w("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track-a", nargs="*", default=DEFAULT_TRACK_A, help="Track A (6-D) model zips (seeds)")
    ap.add_argument("--track-b", nargs="*", default=DEFAULT_TRACK_B, help="Track B (9-D) model zips (seeds)")
    ap.add_argument("--out-md", default="docs/readme_results.md")
    ap.add_argument("--out-json", default="docs/readme_results.json")
    ap.add_argument("--plots-dir", default="plots")
    ap.add_argument("--log", default="logs/generate_readme_results.log")
    ap.add_argument("--canonical-track", default="B", choices=["A", "B"],
                    help="Track whose figures are copied to the un-suffixed plots/*.png names "
                         "(default B: td3_accel_agent.zip is a copy of TD3_76_T3)")
    ap.add_argument("--skip-robustness", action="store_true", help="Only the nominal scenario evaluation")
    ap.add_argument("--skip-zhu", action="store_true", help="Skip the NGSIM 403-event comparison")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Smoke test: 2 scenarios, 10 NGSIM events")
    args = ap.parse_args()

    os.chdir(REPO)
    out_md, out_json = REPO / args.out_md, REPO / args.out_json
    plots_dir = REPO / args.plots_dir
    for p in (out_md.parent, out_json.parent, plots_dir, (REPO / args.log).parent):
        p.mkdir(parents=True, exist_ok=True)
    logf = open(REPO / args.log, "w", encoding="utf-8")

    def log(msg):
        print(msg, file=sys.__stdout__, flush=True)
        logf.write(msg + "\n"); logf.flush()

    tracks = {"A": [rel(REPO / m) for m in args.track_a], "B": [rel(REPO / m) for m in args.track_b]}
    for t, ms in tracks.items():
        for m in ms:
            if not (REPO / m).exists():
                sys.exit(f"Model not found: {m}")
    scenarios = get_scenarios()
    if args.quick:  # keep the scenarios that have dedicated README tables
        scenarios = [s for s in scenarios if s["id"] in
                     ("urban_stop_and_go", "three_car_trailing_halt", "highway_empirical_highd")]

    R = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_rev(), "quick": args.quick,
                  "sim_params": DEFAULT_SIM_PARAMS, "scenarios": [s["id"] for s in scenarios]},
         "tracks": {t: [] for t in tracks}, "figures": {}}
    events = None if args.skip_zhu else zhu_events(10 if args.quick else None)

    t0 = time.time()
    for t, ms in tracks.items():
        for k, m in enumerate(ms):
            dim = model_obs_dim(REPO / m)
            log(f"[{time.time() - t0:7.1f}s] Track {t}: {m} (obs_dim={dim})")
            run = {"model": m, "obs_dim": dim}
            with contextlib.redirect_stdout(logf):
                log(f"  DII suite ...")
                run["dii"] = run_dii(REPO / m, scenarios)
                log(f"  [{time.time() - t0:7.1f}s] scenario eval{' + robustness sweep' if not args.skip_robustness else ''} ...")
                run["scen"] = run_scenarios_and_robustness(REPO / m, scenarios, robustness=not args.skip_robustness)
                if events is not None:
                    log(f"  [{time.time() - t0:7.1f}s] NGSIM {len(events)} events ...")
                    from dii.human_comparison import np_td3
                    run["zhu"] = run_zhu("RL", events, np_td3.NumpyTD3(str(REPO / m)))
                if not args.skip_figures and k == 0:
                    log(f"  [{time.time() - t0:7.1f}s] figures ...")
                    R["figures"][t] = {n: rel(p) for n, p in make_figures(t, REPO / m, run["dii"], plots_dir, log).items()}
            R["tracks"][t].append(run)
            o = run["dii"]["overall_dii"]["RL"]
            log(f"  -> DII {o['DII']:.2f}, flips/min {o['raw']['sign_changes_per_min']:.2f}, "
                f"collision steps {o['raw']['collisions']}, min gap {o['raw']['min_gap']:.2f} m")

    # Baselines come from the canonical track's first run (identical across runs in the nominal case)
    base_track = args.canonical_track if R["tracks"].get(args.canonical_track) else next(t for t in R["tracks"] if R["tracks"][t])
    R["baseline_run"] = R["tracks"][base_track][0]
    R["baseline_source"] = R["baseline_run"]["model"]
    mism = []
    for t in R["tracks"]:
        for r in R["tracks"][t]:
            for cn, d in r["scen"].items():
                for sid, v in d["scenarios"].items():
                    for c in ("acc", "bcc", "accbcc"):
                        if v[f"collisions_{c}"] != R["baseline_run"]["scen"][cn]["scenarios"][sid][f"collisions_{c}"]:
                            mism.append(f"{r['model']}:{cn}:{sid}:{c}")
    R["baseline_mismatch"] = "; ".join(mism[:10]) if mism else ""

    if events is not None:
        with contextlib.redirect_stdout(logf):
            log(f"[{time.time() - t0:7.1f}s] NGSIM baselines + human reference ...")
            R["zhu_human"] = run_zhu_human(events)
            R["zhu_baselines"] = {c: run_zhu(c, events) for c in BASELINES}

    if not args.skip_figures and R["figures"].get(base_track):
        R["canonical_figures"] = {}
        sources = dict(R["figures"][base_track])
        for t in R["figures"]:
            for n, p in R["figures"][t].items():
                sources.setdefault(n, p)   # e.g. analytics_plot exists only for 6-D models
        for n, p in sources.items():
            dst = plots_dir / f"{n}.png"
            shutil.copyfile(REPO / p, dst)
            R["canonical_figures"][rel(dst)] = p

    # aggregates for JSON consumers
    agg = {}
    for t, runs in R["tracks"].items():
        if not runs:
            continue
        o = [r["dii"]["overall_dii"]["RL"] for r in runs]
        agg[t] = {"models": [r["model"] for r in runs],
                  "DII": stat([x["DII"] for x in o]),
                  "flips_per_min": stat([x["raw"]["sign_changes_per_min"] for x in o]),
                  "rms_jerk": stat([x["raw"]["rms_jerk"] for x in o]),
                  "wave_ratio": stat([x["raw"]["wave_ratio"] for x in o]),
                  "min_gap": stat([x["raw"]["min_gap"] for x in o]),
                  "collision_steps": stat([x["raw"]["collisions"] for x in o]),
                  "peak_x_ratio": stat([x["cut_in"]["max_x_ratio"] for x in o]),
                  "civi_x": stat([x["cut_in"]["civi_x"] for x in o])}
        if all("zhu" in r for r in runs):
            agg[t]["ngsim_mean_headway"] = stat([r["zhu"]["mean_headway"] for r in runs])
            agg[t]["ngsim_mean_jerk"] = stat([r["zhu"]["mean_jerk"] for r in runs])
            agg[t]["ngsim_collisions"] = stat([r["zhu"]["collisions"] for r in runs])
    R["aggregate"] = agg

    md = build_markdown(R)
    out_md.write_text(md, encoding="utf-8")
    payload = dict(R)
    payload.pop("baseline_run")  # it is one of the track runs already
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(jsonable(payload), f, indent=1)
    log(f"[{time.time() - t0:7.1f}s] wrote {rel(out_md)}, {rel(out_json)}; log: {args.log}")
    logf.close()


if __name__ == "__main__":
    main()
