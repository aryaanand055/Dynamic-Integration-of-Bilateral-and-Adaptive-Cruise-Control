import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import scipy.io as sio

from stable_baselines3 import TD3

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from dii.human_comparison import np_td3
from dii.human_comparison import zhu_exact as ZE
from evaluation.evaluate_all_scenarios import evaluate_model_on_scenarios, get_scenarios

DATA_DIR = REPO_DIR / 'dii' / 'human_comparison' / 'zhu2020_data'
TEST_MAT = DATA_DIR / 'testSet.mat'

def evaluate_model_benchmark(model_path, verbose=True):
    model_path = Path(model_path)
    if not model_path.exists():
        if model_path.with_suffix('.zip').exists():
            model_path = model_path.with_suffix('.zip')
        else:
            raise FileNotFoundError(f"Model {model_path} not found")
    
    print(f"\n=======================================================")
    print(f"BENCHMARKING MODEL: {model_path.name}")
    print(f"=======================================================")

    # 1. Evaluate on 403 Zhu held-out test events
    print("\n--- 1. Evaluating on 403 Held-Out Zhu (NGSIM) Test Events ---")
    ev = [x for x in sio.loadmat(str(TEST_MAT))['validationData'][:, 0]]
    
    # Fast pure numpy TD3 actor
    np_model = np_td3.NumpyTD3(str(model_path))
    
    all_ttc = []
    all_headway = []
    all_jerk = []
    min_ttcs = []
    collisions = 0
    near_crashes = 0
    follower_speeds = []
    lead_speeds = []
    
    for i, e in enumerate(ev):
        # Use canonical 'RL' (RLCity) rather than legacy double-filtered 'TD3_56' (FilteredRLCity)
        g, v, vl, a, coll = ZE.rollout('RL', e, np_model)
        m = ZE.metrics(g, v, vl, a)
        all_ttc.append(m['ttc'])
        all_headway.append(m['headway'])
        all_jerk.append(m['jerk'])
        min_ttcs.append(m['min_ttc'])
        if g.min() < 0:
            collisions += 1
        if coll:
            near_crashes += 1
        follower_speeds.append(np.mean(v))
        lead_speeds.append(np.mean(vl))
    
    cat_ttc = np.concatenate(all_ttc) if len(all_ttc) else np.array([])
    cat_hw = np.concatenate(all_headway) if len(all_headway) else np.array([])
    cat_jerk = np.concatenate(all_jerk) if len(all_jerk) else np.array([])
    
    time_below_3s_ttc = float(np.mean(cat_ttc < 3.0) * 100) if len(cat_ttc) else 0.0
    mean_hw = float(np.mean(cat_hw)) if len(cat_hw) else 0.0
    median_hw = float(np.median(cat_hw)) if len(cat_hw) else 0.0
    p5_hw = float(np.percentile(cat_hw, 5)) if len(cat_hw) else 0.0
    p95_hw = float(np.percentile(cat_hw, 95)) if len(cat_hw) else 0.0
    mean_jerk = float(np.mean(cat_jerk)) if len(cat_jerk) else 0.0
    min_ttc_global = float(np.min(min_ttcs)) if len(min_ttcs) else np.inf
    speed_ratio = float(np.mean(follower_speeds) / np.mean(lead_speeds) * 100) if len(lead_speeds) else 100.0

    print(f"Events Evaluated:       {len(ev)}")
    print(f"Collisions:             {collisions}")
    print(f"Near Crashes (<0.5m):   {near_crashes}")
    print(f"Mean Headway:           {mean_hw:.3f} s (Target: 1.40 - 1.90 s, Real Human: 1.68 s)")
    print(f"Median Headway:         {median_hw:.3f} s")
    print(f"Headway [P5, P95]:      [{p5_hw:.2f} s, {p95_hw:.2f} s]")
    print(f"Mean |Jerk|:            {mean_jerk:.3f} m/s^3 (Target: <= 1.10 m/s^3)")
    print(f"Min TTC:                {min_ttc_global:.2f} s")
    print(f"Time < 3s TTC:          {time_below_3s_ttc:.2f}% (Baseline: 0.53%)")
    print(f"Speed Ratio vs Lead:    {speed_ratio:.1f}%")

    # 2. Evaluate on the 11 Operational Scenarios
    print("\n--- 2. Evaluating on 11 Repo Operational Scenarios ---")
    scenarios = get_scenarios()
    scen_results = evaluate_model_on_scenarios(str(model_path), scenarios=scenarios)
    
    total_collision_steps = 0
    collision_scenarios = 0
    scen_summary = {}
    for sid, r in scen_results.items():
        colls = r.get('collisions_rl', 0)
        mg = r.get('min_gap_rl', 0.0)
        jrk = r.get('mean_jerk_rl', 0.0)
        total_collision_steps += colls
        if colls > 0:
            collision_scenarios += 1
        scen_summary[sid] = {'min_gap': mg, 'collisions': colls, 'mean_jerk': jrk}
        print(f"  {sid:30s} | min_gap: {mg:5.2f} m | coll: {colls} | jerk: {jrk:4.2f} m/s^3")
    
    print(f"\nScenarios with Collisions: {collision_scenarios} / 11 (Total Collision Steps: {total_collision_steps})")

    out_data = {
        'model': str(model_path),
        'ngsim_403': {
            'collisions': collisions,
            'near_crashes': near_crashes,
            'mean_headway': mean_hw,
            'median_headway': median_hw,
            'p5_headway': p5_hw,
            'p95_headway': p95_hw,
            'mean_jerk': mean_jerk,
            'min_ttc': min_ttc_global,
            'time_below_3s_ttc': time_below_3s_ttc,
            'speed_ratio_pct': speed_ratio
        },
        'scenarios_11': {
            'total_collisions': collision_scenarios,
            'total_collision_steps': total_collision_steps,
            'scenarios': scen_summary
        }
    }
    
    out_json = model_path.with_suffix('.benchmark.json')
    with open(out_json, 'w') as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved benchmark summary to: {out_json}")
    return out_data

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help="Path to model checkpoint")
    args = parser.parse_args()
    evaluate_model_benchmark(args.model)
