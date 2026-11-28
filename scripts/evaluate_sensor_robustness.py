import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np

# Ensure project root is in sys.path
REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from stable_baselines3 import TD3
from evaluation.evaluate_all_scenarios import evaluate_model_on_scenarios, get_scenarios

ROBUSTNESS_CONFIGS = [
    {
        "name": "Nominal (Ideal)",
        "delay": 0.00,
        "noise": 0.00,
        "description": "Ideal perception: 0 ms delay, 0 cm noise"
    },
    {
        "name": "Mild (1 dt / 100ms CAN)",
        "delay": 0.10,
        "noise": 0.15,
        "description": "100 ms latency (1 dt), 15 cm radar range noise"
    },
    {
        "name": "Moderate (2 dt / 200ms Latency)",
        "delay": 0.20,
        "noise": 0.30,
        "description": "200 ms latency (2 dt), 30 cm radar range noise"
    },
    {
        "name": "Severe (3 dt / 300ms Heavy)",
        "delay": 0.30,
        "noise": 0.50,
        "description": "300 ms latency (3 dt), 50 cm heavy radar range noise"
    }
]

def run_sensor_robustness_sweep(model_path="models/TD3_69.zip"):
    print("=" * 70)
    print(f"RUNNING SENSOR ROBUSTNESS & PERCEPTION DEGRADATION SWEEP: {model_path}")
    print("=" * 70)
    
    scenarios = get_scenarios()
    sweep_results = {}
    
    for cfg in ROBUSTNESS_CONFIGS:
        cfg_name = cfg["name"]
        delay = cfg["delay"]
        noise = cfg["noise"]
        print(f"\n>>> Testing Condition: {cfg_name} (Delay = {delay*1000:.0f} ms, Noise = {noise*100:.0f} cm) <<<")
        
        # Set fixed random seed for reproducible noise across conditions
        np.random.seed(42)
        res = evaluate_model_on_scenarios(
            model_path,
            sensor_delay=delay,
            sensor_noise=noise,
            scenarios=scenarios
        )
        
        total_collision_steps = 0
        collision_scenarios = 0
        scenario_metrics = {}
        all_jerks = []
        
        for sc in scenarios:
            sid = sc['id']
            r = res.get(sid, {})
            coll = r.get('collisions_rl', 0)
            mg = r.get('min_gap_rl', 0.0)
            jrk = r.get('mean_jerk_rl', 0.0)
            damp = r.get('damping_rl', 0.0)
            
            total_collision_steps += coll
            if coll > 0:
                collision_scenarios += 1
            all_jerks.append(jrk)
            scenario_metrics[sid] = {
                'collisions': coll,
                'min_gap': mg,
                'mean_jerk': jrk,
                'damping': damp
            }
            
        mean_jerk_global = float(np.mean(all_jerks)) if all_jerks else 0.0
        sweep_results[cfg_name] = {
            'config': cfg,
            'total_collisions': collision_scenarios,
            'total_collision_steps': total_collision_steps,
            'mean_jerk': mean_jerk_global,
            'scenarios': scenario_metrics
        }
        print(f"  Result: Scenarios w/ Collisions = {collision_scenarios}/11 (Steps: {total_collision_steps}) | Mean Jerk = {mean_jerk_global:.3f} m/s^3")

    out_file = Path(model_path).parent / f"{Path(model_path).stem}_sensor_robustness.json"
    with open(out_file, 'w') as f:
        json.dump(sweep_results, f, indent=2)
    print(f"\n[OK] Full robustness results saved to: {out_file}")
    
    # Print formatted comparative markdown table
    print("\n" + "=" * 80)
    print("SENSOR ROBUSTNESS SWEEP COMPARATIVE SUMMARY TABLE")
    print("=" * 80)
    header = f"| Metric / Scenario | Nominal (0ms, 0cm) | Mild (100ms, 15cm) | Moderate (200ms, 30cm) | Severe (300ms, 50cm) |"
    sep = f"| :--- | :---: | :---: | :---: | :---: |"
    print(header)
    print(sep)
    
    c_nom = sweep_results["Nominal (Ideal)"]
    c_mil = sweep_results["Mild (1 dt / 100ms CAN)"]
    c_mod = sweep_results["Moderate (2 dt / 200ms Latency)"]
    c_sev = sweep_results["Severe (3 dt / 300ms Heavy)"]
    
    print(f"| **Active Collisions (11 Scenarios)** | **{c_nom['total_collisions']} / 11** | **{c_mil['total_collisions']} / 11** | **{c_mod['total_collisions']} / 11** | **{c_sev['total_collisions']} / 11** |")
    print(f"| **Urban Stop-and-Go Min Gap** | {c_nom['scenarios']['urban_stop_and_go']['min_gap']:.2f} m | {c_mil['scenarios']['urban_stop_and_go']['min_gap']:.2f} m | {c_mod['scenarios']['urban_stop_and_go']['min_gap']:.2f} m | {c_sev['scenarios']['urban_stop_and_go']['min_gap']:.2f} m |")
    print(f"| **Full Stop & Hold Min Gap** | {c_nom['scenarios']['full_stop_standstill_hold']['min_gap']:.2f} m | {c_mil['scenarios']['full_stop_standstill_hold']['min_gap']:.2f} m | {c_mod['scenarios']['full_stop_standstill_hold']['min_gap']:.2f} m | {c_sev['scenarios']['full_stop_standstill_hold']['min_gap']:.2f} m |")
    print(f"| **Emergency Braking (-4.5 m/s²)** | {c_nom['scenarios']['lead_emergency_braking']['min_gap']:.2f} m | {c_mil['scenarios']['lead_emergency_braking']['min_gap']:.2f} m | {c_mod['scenarios']['lead_emergency_braking']['min_gap']:.2f} m | {c_sev['scenarios']['lead_emergency_braking']['min_gap']:.2f} m |")
    print(f"| **3-Car Lead Stop Min Gap** | {c_nom['scenarios']['three_car_lead_stop']['min_gap']:.2f} m | {c_mil['scenarios']['three_car_lead_stop']['min_gap']:.2f} m | {c_mod['scenarios']['three_car_lead_stop']['min_gap']:.2f} m | {c_sev['scenarios']['three_car_lead_stop']['min_gap']:.2f} m |")
    print(f"| **Internal Car #3 Rupture Min Gap** | {c_nom['scenarios']['internal_car3_emergency_brake']['min_gap']:.2f} m | {c_mil['scenarios']['internal_car3_emergency_brake']['min_gap']:.2f} m | {c_mod['scenarios']['internal_car3_emergency_brake']['min_gap']:.2f} m | {c_sev['scenarios']['internal_car3_emergency_brake']['min_gap']:.2f} m |")
    print(f"| **Mean Jerk Across Scenarios** | {c_nom['mean_jerk']:.2f} m/s³ | {c_mil['mean_jerk']:.2f} m/s³ | {c_mod['mean_jerk']:.2f} m/s³ | {c_sev['mean_jerk']:.2f} m/s³ |")
    print(f"| **highD Highway Shockwave Ratio** | {c_nom['scenarios']['highway_empirical_highd']['damping']:.2f}x | {c_mil['scenarios']['highway_empirical_highd']['damping']:.2f}x | {c_mod['scenarios']['highway_empirical_highd']['damping']:.2f}x | {c_sev['scenarios']['highway_empirical_highd']['damping']:.2f}x |")
    print("=" * 80)
    return sweep_results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="models/TD3_69.zip", help="Path to model file")
    args = parser.parse_args()
    run_sensor_robustness_sweep(args.model)
