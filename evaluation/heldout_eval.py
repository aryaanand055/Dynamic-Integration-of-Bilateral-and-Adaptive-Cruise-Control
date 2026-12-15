"""
Held-out evaluation: runs RL models and the ACC, BCC, ACC+BCC and IDM baselines on the
scenarios in evaluation/heldout_scenarios.py, none of which was used in training or in model
selection.

Usage (from the repo root):
    python -m evaluation.heldout_eval                                   # both champions
    python -m evaluation.heldout_eval --models A=models/TD3_74_T12.zip B=models/TD3_76_T3.zip
    python -m evaluation.heldout_eval --models A_s1=... A_s2=... --workers 8 --random 20

Writes evaluation/heldout_results/heldout_results.json (per scenario, per controller) and
docs/heldout_report_tables.md (generated tables). Every controller sees the same scenario,
lead profile, platoon, sensor delay/noise and physical limits. The RL controller runs as
deployed: policy + RLCity supervisory layer (AEB envelope, command filter, deadband,
standstill hold). The baselines run without that layer, as in evaluate_all_scenarios.py.
"""
import os
import sys
import json
import math
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.city import City
from simulation.rl_city import RLCity
from simulation.config import DEFAULT_SIM_PARAMS, resolve_model_path
from evaluation.heldout_scenarios import get_heldout_scenarios, HELDOUT_SEED, N_RANDOM_EPISODES

BASELINES = ['ACC', 'BCC', 'ACC+BCC', 'IDM']
DEFAULT_MODELS = {'TD3_74_T12 (Track A)': 'models/TD3_74_T12.zip',
                  'TD3_76_T3 (Track B)': 'models/TD3_76_T3.zip'}
OUT_DIR = PROJECT_ROOT / 'evaluation' / 'heldout_results'
REPORT_MD = PROJECT_ROOT / 'docs' / 'heldout_report_tables.md'
MAX_V = 32.0          # above every held-out lead speed, so no controller is speed-capped by the sim
WARMUP_S = 5.0        # ignore the first 5 s for oscillation-amplification statistics


def _human_profile(spec, v_des):
    from evaluation.evaluate_all_scenarios import HUMAN_PROFILES
    hp = dict(HUMAN_PROFILES[spec]) if isinstance(spec, str) else dict(spec)
    hp.setdefault('delta', 4.0)
    hp.setdefault('v0', v_des)
    return hp


def _idm_acc(city, car, idx, hp, car_states, road_len):
    """Same IDM law as City.driver_decision uses for human cars (kept here so the IDM baseline
    city, which overwrites every follower, can restore the scenario's human drivers)."""
    others = [c for c in city.cars if c is not car and not getattr(c, 'has_exited', False)]
    front = min(others, key=lambda o: ((car.pos - o.pos) % road_len) or float('inf'))
    fi = city.cars.index(front)
    fpos, fvel = car_states[fi]
    cpos, cvel = car_states[idx]
    gap = max(city.ring_gap(cpos, fpos, front.length, road_len), 0.1)
    v, vf = max(0.0, cvel), max(0.0, fvel)
    s_star = hp['s0'] + max(0.0, v * hp['T'] + v * (v - vf) / (2.0 * math.sqrt(max(1e-4, hp['a_max'] * hp['b']))))
    acc = hp['a_max'] * (1.0 - (v / hp['v0']) ** hp['delta'] - (s_star / gap) ** 2)
    return max(city.min_a, min(city.max_a, acc))


def _make_idm_city(params):
    from dii.human_comparison.zhang_scenarios import FixedIDMCity
    from evaluation.driver_intuitiveness import get_gap_matched_idm_params

    class HeldoutIDMCity(FixedIDMCity):
        def driver_decision(self):
            prev = {i: c.acceleration for i, c in enumerate(self.cars)}
            super().driver_decision()
            states = self.get_perceived_car_states()
            L = self.roads[0].length
            for i, c in enumerate(self.cars):
                if i > 0 and getattr(c, 'is_human', False) and getattr(c, 'human_profile', None):
                    a = _idm_acc(self, c, i, c.human_profile, states, L)
                    c.acceleration = max(prev[i] - 0.5, min(prev[i] + 0.5, a))  # 5 m/s^3 jerk limit

    return HeldoutIDMCity(idm_params=get_gap_matched_idm_params(params))


def build_city(ctrl, sc):
    params = dict(DEFAULT_SIM_PARAMS)
    params.update(sc.get('params', {}))
    params['v_des'] = sc['v_des']
    params['car_number'] = sc['car_number']
    params['max_v'] = MAX_V
    args = [params[k] for k in ['car_number', 'kd', 'kv', 'kc', 'v_des', 'max_v', 'min_v', 'min_dis',
                                'reaction_time', 'headway_time', 'max_a', 'min_a', 'min_gap']]
    if ctrl == 'RL':
        city, model = RLCity(), 'ACC'
    elif ctrl == 'IDM':
        city, model = _make_idm_city(params), 'ACC'
    else:
        city, model = City(), ctrl
    city.init(*args, dt=params['dt'], model=model,
              sensor_delay=sc.get('sensor_delay', 0.0), sensor_noise=sc.get('sensor_noise', 0.0),
              noise_seed=HELDOUT_SEED)  # identical noise stream for every controller
    for idx, spec in sc.get('human_assignments', {}).items():
        idx = int(idx)
        if idx < len(city.cars):
            car = city.cars[idx]
            car.is_human = True
            car.driver_type = 'HUMAN'
            car.human_profile = _human_profile(spec, sc['v_des'])
    city.lead_velocity_profile = list(sc['profile'])
    city.follower_velocity_profile = []
    for i, car in enumerate(city.cars):
        car.is_rl = (ctrl == 'RL' and i > 0 and not getattr(car, 'is_human', False))
        car.rl_action = 0.0
    return city, params


def run_one(ctrl, sc, model_path=None):
    """Roll out one controller on one scenario. Returns a metrics dict."""
    from env.accel_traffic_env import AccelTrafficEnv
    city, params = build_city('RL' if model_path else ctrl, sc)
    dt = params['dt']
    model, obs_dim = None, 6
    if model_path:
        try:  # load_td3 works around a checkpoint-loading crash on Python 3.13 (retraining branch)
            from simulation.config import load_td3
            model = load_td3(resolve_model_path(model_path))
        except ImportError:
            from stable_baselines3 import TD3
            model = TD3.load(resolve_model_path(model_path), device='cpu')
        obs_dim = int(model.observation_space.shape[0])

    L = city.roads[0].length
    ev = [i for i, c in enumerate(city.cars) if i > 0 and not getattr(c, 'is_human', False)]
    steps = int(round(sc['dur'] / dt))
    v_hist = np.zeros((steps, len(city.cars)))
    a_prev = None
    jerks, gaps_all, tgaps = [], [], []
    coll_steps, min_gap, min_ttc, lead_max_decel = 0, float('inf'), float('inf'), 0.0
    fol_max_decel = np.zeros(len(ev))

    for step in range(steps):
        if model is not None:
            obs = AccelTrafficEnv.get_city_obs(city, params['v_des'], obs_dim=obs_dim)
            act, _ = model.predict(obs, deterministic=True)
            for i, car in enumerate(city.cars[1:]):
                if car.is_rl and i < len(act):
                    car.rl_action = float(np.ravel(act[i])[0])
        city.run(dt)

        lead = city.cars[0]
        lead_max_decel = max(lead_max_decel, -lead.acceleration)
        acc_now = np.array([city.cars[i].acceleration for i in ev])
        if a_prev is not None:
            jerks.extend(np.abs(acc_now - a_prev) / dt)
        a_prev = acc_now
        v_hist[step] = [c.velocity for c in city.cars]
        collided = False
        for k, i in enumerate(ev):
            car = city.cars[i]
            fol_max_decel[k] = max(fol_max_decel[k], -car.acceleration)
            others = [c for c in city.cars if c is not car and not getattr(c, 'has_exited', False)]
            front = min(others, key=lambda o: ((car.pos - o.pos) % L) or float('inf'))
            g = city.ring_gap(car.pos, front.pos, front.length, L)
            g = min(g, getattr(car, '_raw_front_gap', float('inf')))
            gaps_all.append(g)
            min_gap = min(min_gap, g)
            closing = car.velocity - front.velocity
            if closing > 0.05 and g > 0:
                min_ttc = min(min_ttc, g / closing)
            if car.velocity > 1.0:
                tgaps.append(g / car.velocity)
            if getattr(car, 'just_collided_front', False):
                collided = True
        coll_steps += int(collided)

    w = int(WARMUP_S / dt)
    std_lead = float(np.std(v_hist[w:, 0]))
    std_f = np.std(v_hist[w:, ev], axis=0)
    energy = float(sum(city.cars[i].energy_used for i in ev))
    tg = np.array(tgaps) if tgaps else np.array([np.nan])
    return {
        'collision_steps': int(coll_steps),
        'min_gap_m': float(min_gap),
        'min_ttc_s': float(min_ttc),
        'timegap_below_1s_pct': float(np.mean(tg < 1.0) * 100),
        'timegap_below_0p5s_pct': float(np.mean(tg < 0.5) * 100),
        'mean_abs_jerk': float(np.mean(jerks)) if jerks else 0.0,
        'p95_abs_jerk': float(np.percentile(jerks, 95)) if jerks else 0.0,
        'energy_kwh': energy,
        'energy_kwh_per_car': energy / max(1, len(ev)),
        'mean_speed': float(np.mean(v_hist[:, ev])),
        'lead_mean_speed': float(np.mean(v_hist[:, 0])),
        # string stability: speed oscillation of the worst / last follower relative to the leader
        'speed_std_amp_max': float(np.max(std_f) / std_lead) if std_lead > 1e-3 else float('nan'),
        'speed_std_amp_last': float(std_f[-1] / std_lead) if std_lead > 1e-3 else float('nan'),
        'decel_amp': float(np.max(fol_max_decel) / max(lead_max_decel, 0.1)),
        'n_eval_cars': len(ev),
    }


def _job(args):
    sid, ctrl, model_path, sc = args
    t0 = time.time()
    res = run_one(ctrl, sc, model_path)
    res['runtime_s'] = round(time.time() - t0, 1)
    return sid, ctrl, res


def summarize(results, controllers, scenarios):
    """Aggregate over all held-out scenarios, per controller."""
    summ = {}
    for c in controllers:
        rows = [results[s['id']][c] for s in scenarios if c in results.get(s['id'], {})]
        if not rows:
            continue
        amp = [r['speed_std_amp_max'] for r in rows if not math.isnan(r['speed_std_amp_max'])]
        e_ratio = [results[s['id']][c]['energy_kwh'] / results[s['id']]['ACC+BCC']['energy_kwh']
                   for s in scenarios if c in results[s['id']] and 'ACC+BCC' in results[s['id']]
                   and results[s['id']]['ACC+BCC']['energy_kwh'] > 0]
        summ[c] = {
            'n_scenarios': len(rows),
            'scenarios_with_collision': int(sum(r['collision_steps'] > 0 for r in rows)),
            'total_collision_steps': int(sum(r['collision_steps'] for r in rows)),
            'worst_min_gap_m': float(min(r['min_gap_m'] for r in rows)),
            'scenarios_min_gap_below_2m': int(sum(r['min_gap_m'] < 2.0 for r in rows)),
            'worst_min_ttc_s': float(min(r['min_ttc_s'] for r in rows)),
            'mean_timegap_below_1s_pct': float(np.mean([r['timegap_below_1s_pct'] for r in rows])),
            'mean_abs_jerk': float(np.mean([r['mean_abs_jerk'] for r in rows])),
            'energy_vs_accbcc_geomean': float(np.exp(np.mean(np.log(e_ratio)))) if e_ratio else float('nan'),
            'median_speed_std_amp': float(np.median(amp)) if amp else float('nan'),
            'scenarios_amplifying': int(sum(a > 1.0 for a in amp)),
            'mean_speed_ratio_to_lead': float(np.mean([r['mean_speed'] / max(r['lead_mean_speed'], 1e-3) for r in rows])),
        }
    return summ


def _fmt(x, nd=2):
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return '-' if math.isnan(x) else 'inf'
    return f'{x:.{nd}f}' if isinstance(x, float) else str(x)


def write_markdown(data, path):
    ctrls, scen = data['controllers'], data['scenarios']
    res = data['results']
    L = ['# Held-out evaluation tables (generated)', '',
         f"Generated by `python -m evaluation.heldout_eval` on {data['generated']}. "
         f"Seed base {data['seed']}, {len(scen)} scenarios. Do not edit by hand.", '',
         'Models: ' + ', '.join(f'`{k}` = `{v}`' for k, v in data['models'].items()), '']
    for title, subset in [('All held-out scenarios', scen),
                          ('Deterministic OOD scenarios (H01-H10)', [s for s in scen if s['id'].startswith('H')]),
                          ('Random OU episodes (R00-R%02d)' % (sum(s['id'].startswith('R') for s in scen) - 1),
                           [s for s in scen if s['id'].startswith('R')])]:
        if not subset:
            continue
        S = summarize(res, ctrls, subset)
        L += [f'## Summary: {title}', '',
              '| Controller | Scen. w/ collision | Collision steps | Worst min gap (m) | Scen. min gap < 2 m | Worst min TTC (s) | Time gap < 1 s (%) | Mean abs jerk (m/s^3) | Energy vs ACC+BCC | Median speed-osc. amp. | Scen. amplifying (>1) |',
              '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for c in ctrls:
            if c not in S:
                continue
            s = S[c]
            L.append(f"| {c} | {s['scenarios_with_collision']}/{s['n_scenarios']} | {s['total_collision_steps']} | "
                     f"{_fmt(s['worst_min_gap_m'])} | {s['scenarios_min_gap_below_2m']} | {_fmt(s['worst_min_ttc_s'])} | "
                     f"{_fmt(s['mean_timegap_below_1s_pct'], 1)} | {_fmt(s['mean_abs_jerk'])} | "
                     f"{_fmt(s['energy_vs_accbcc_geomean'], 3)} | {_fmt(s['median_speed_std_amp'])} | "
                     f"{s['scenarios_amplifying']} |")
        L.append('')
    L += ['## Per-scenario results', '',
          'Cells: collision steps / min gap (m) / mean abs jerk (m/s^3) / energy (kWh) / speed-oscillation amplification (max follower std / lead std).', '']
    L.append('| Scenario | OOD axis | ' + ' | '.join(ctrls) + ' |')
    L.append('| :--- | :--- | ' + ' | '.join(['---'] * len(ctrls)) + ' |')
    for s in scen:
        r = res[s['id']]
        cells = []
        for c in ctrls:
            x = r.get(c)
            cells.append('n/a' if x is None else
                         f"{x['collision_steps']} / {_fmt(x['min_gap_m'])} / {_fmt(x['mean_abs_jerk'])} / "
                         f"{_fmt(x['energy_kwh'], 3)} / {_fmt(x['speed_std_amp_max'])}")
        L.append(f"| `{s['id']}` | {s['ood_axis']} | " + ' | '.join(cells) + ' |')
    L.append('')
    path.write_text('\n'.join(L), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='*', default=None, help='NAME=PATH pairs (default: both champions)')
    ap.add_argument('--random', type=int, default=N_RANDOM_EPISODES, help='number of random OU episodes')
    ap.add_argument('--only', nargs='*', default=None, help='scenario ids to run (default: all)')
    ap.add_argument('--no-baselines', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--out', default=str(OUT_DIR / 'heldout_results.json'))
    ap.add_argument('--md', default=str(REPORT_MD))
    a = ap.parse_args()

    models = DEFAULT_MODELS if a.models is None else dict(m.split('=', 1) for m in a.models)
    scenarios = get_heldout_scenarios(n_random=a.random)
    if a.only:
        scenarios = [s for s in scenarios if s['id'] in a.only]
    ctrls = list(models) + ([] if a.no_baselines else BASELINES)
    jobs = [(s['id'], c, models.get(c), s) for s in scenarios for c in ctrls]
    print(f'{len(scenarios)} scenarios x {len(ctrls)} controllers = {len(jobs)} rollouts on {a.workers} workers')

    results = {s['id']: {} for s in scenarios}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            sid, c, r = f.result()
            results[sid][c] = r
            print(f'[{n}/{len(jobs)} {time.time() - t0:6.0f}s] {sid:32s} {c:22s} coll={r["collision_steps"]:4d} '
                  f'minG={r["min_gap_m"]:6.2f} jerk={r["mean_abs_jerk"]:5.2f} E={r["energy_kwh"]:6.3f} '
                  f'amp={r["speed_std_amp_max"]:5.2f}', flush=True)

    data = {
        'generated': time.strftime('%Y-%m-%d %H:%M'),
        'seed': HELDOUT_SEED,
        'models': models,
        'controllers': ctrls,
        'scenarios': [{k: v for k, v in s.items() if k not in ('profile', 'human_assignments')} for s in scenarios],
        'results': results,
    }
    data['summary'] = summarize(results, ctrls, scenarios)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding='utf-8')
    write_markdown(data, Path(a.md))
    print(f'Wrote {out} and {a.md}')


if __name__ == '__main__':
    main()
