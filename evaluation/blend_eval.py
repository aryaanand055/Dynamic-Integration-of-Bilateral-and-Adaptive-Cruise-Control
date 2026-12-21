"""
Evaluation of the ACC/BCC-family controllers (BlendCity) and of TD3 policies on the BCC stress
suite (evaluation/bcc_stress_scenarios.py) and the held-out suite (evaluation/heldout_scenarios.py).

Controllers:
  ACC, BCC, SAE (hand-designed iF rule), FIXED:<x> (constant iF = x)
  IF:<path>       learned-iF TD3 policy (env/blend_env.py observation)
  RES:<path>      residual policy: iF = SAE rule + learned correction (env/blend_env.py, mode residual)
  ACCEL_SUP:<path> the earlier acceleration TD3 policy inside RLCity with its supervisory layer,
                  as deployed (the raw-policy ablation is scripts/ablation_supervisor.py on the laptop)

Usage:
  python -m evaluation.blend_eval --suite stress --ctrls ACC BCC SAE
  python -m evaluation.blend_eval --suite both --ctrls ACC BCC SAE IF:results/blend_v1/models/blend_v1_s0.zip
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.config import DEFAULT_SIM_PARAMS  # noqa: E402
from simulation.blend_city import BlendCity  # noqa: E402

MAX_V = 32.0
WARMUP_S = 5.0
EXPOSURE_MARGIN_M = 20.0   # front gap this far above the desired gap counts as a cut-in opportunity

_POLICY_CACHE = {}


def load_policy(path):
    if path not in _POLICY_CACHE:
        from stable_baselines3 import TD3
        try:
            from simulation.config import load_td3
            _POLICY_CACHE[path] = load_td3(path)
        except ImportError:
            _POLICY_CACHE[path] = TD3.load(path, device='cpu')
    return _POLICY_CACHE[path]


def _city_for(ctrl):
    kind = ctrl.split(':', 1)[0]
    if kind in ('ACC', 'BCC', 'SAE'):
        return BlendCity(kind), None, kind
    if kind == 'MPC':
        city = BlendCity('MPC')
        if ':' in ctrl:   # MPC:q_e=1,q_v=2,... (weights override simulation/mpc_follower.DEFAULT_MPC)
            city.mpc_params = {k: float(v) if k != 'N' else int(v)
                               for k, v in (kv.split('=') for kv in ctrl.split(':', 1)[1].split(','))}
        return city, None, kind
    if kind in ('MIF', 'MRES', 'ACL', 'MIF2', 'MRES2'):     # learned A / B / C / A2 / B2
        ctrl_name = {'MIF': 'MPC_IF', 'MRES': 'MPC_RES', 'ACL': 'ACCEL', 'MIF2': 'MPC_IF', 'MRES2': 'MPC_RES'}[kind]
        city = BlendCity(ctrl_name)
        if kind == 'MIF2':
            city.mpc_params = {'rear_constraint': True}
        return city, ctrl.split(':', 1)[1], kind
    if kind == 'MPCR':                       # fixed bilateral weight + rear constraint (A2's baseline)
        city = BlendCity('MPC_FIXED', fixed_if=float(ctrl.split(':', 1)[1]))
        city.mpc_params = {'rear_constraint': True}
        return city, None, kind
    if kind == 'MPCF':                       # MPC with fixed bilateral weight, e.g. MPCF:0.5 or MPCF:0.5:q_r=0
        parts = ctrl.split(':')
        city = BlendCity('MPC_FIXED', fixed_if=float(parts[1]))
        if len(parts) > 2:                   # bilateral-term weight overrides (q_b, q_r, ...)
            city.mpc_params = {k: float(v) for k, v in (kv.split('=') for kv in parts[2].split(','))}
        return city, None, kind
    if kind == 'FIXED':
        return BlendCity('FIXED', fixed_if=float(ctrl.split(':', 1)[1])), None, kind
    if kind == 'IF':
        return BlendCity('LEARNED'), ctrl.split(':', 1)[1], kind
    if kind == 'RES':
        return BlendCity('RESIDUAL'), ctrl.split(':', 1)[1], kind
    if kind == 'ACCEL_SUP':
        from simulation.rl_city import RLCity

        class SupCity(RLCity):
            rear_noise = 0.0
            rear_dropout = 0.0

            def init(self, *a, rear_noise=0.0, rear_dropout=0.0, rear_seed=0, **k):
                k['model'] = 'ACC'
                super().init(*a, **k)
                self.rear_noise, self.rear_dropout = rear_noise, rear_dropout
                self._rear_rng = np.random.default_rng(rear_seed)
                self.controller = 'ACCEL_SUP'
        return SupCity(), ctrl.split(':', 1)[1], kind
    raise ValueError(ctrl)


def build(ctrl, sc):
    params = dict(DEFAULT_SIM_PARAMS)
    params.update(sc.get('params', {}))
    params['v_des'] = sc['v_des']
    params['car_number'] = sc['car_number']
    params['max_v'] = MAX_V
    city, policy_path, kind = _city_for(ctrl)
    args = [params[k] for k in ['car_number', 'kd', 'kv', 'kc', 'v_des', 'max_v', 'min_v', 'min_dis',
                                'reaction_time', 'headway_time', 'max_a', 'min_a', 'min_gap']]
    city.init(*args, dt=params['dt'], sensor_delay=sc.get('sensor_delay', 0.0),
              sensor_noise=sc.get('sensor_noise', 0.0), noise_seed=sc.get('seed', 0) + 17,
              rear_noise=sc.get('rear_noise', 0.0), rear_dropout=sc.get('rear_dropout', 0.0),
              rear_seed=sc.get('seed', 0) + 29)
    for idx, spec in sc.get('human_assignments', {}).items():
        idx = int(idx)
        if idx < len(city.cars):
            from evaluation.heldout_eval import _human_profile
            car = city.cars[idx]
            car.is_human = True
            car.driver_type = 'HUMAN'
            car.human_profile = _human_profile(spec, sc['v_des'])
    city.lead_velocity_profile = list(sc['profile'])
    city.follower_velocity_profile = list(sc.get('follower_profile', []))
    for i, car in enumerate(city.cars):
        car.is_rl = (policy_path is not None and i > 0 and not getattr(car, 'is_human', False))
        car.rl_action = 0.0
        if kind in ('IF', 'RES', 'MIF', 'MIF2'):
            car.integration_factor = 0.5   # same start as in training (env/blend_env.py)
    return city, params, policy_path, kind


class Events:
    """Mid-run scenario events (tailgater, cut-ins, internal stop)."""

    def __init__(self, city, sc, params):
        self.city, self.sc, self.p = city, sc, params
        self.cut_ins = list(sc.get('cut_ins', []))
        self.stop = sc.get('stop_car')
        self.stop_done = False

    def before_step(self, t):
        c = self.city
        L = c.roads[0].length
        if 'tailgater_at' in self.sc and t >= self.sc['tailgater_at'] and len(c.cars) >= 3:
            last, front = c.cars[-1], c.cars[-2]
            last.is_rl = False
            last.is_reckless = True
            target_v = min(MAX_V, self.sc['v_des'] + self.sc.get('tailgater_dv', 6.0))
            gap = c.ring_gap(last.pos, front.pos, front.length, L)
            if gap < 3.5:
                acc = c.min_a
            elif gap < 9.5:
                v_cap = max(0.0, front.velocity + (gap - 3.5) / 0.8)
                acc = min(c.kc * (target_v - last.velocity), c.kc * (v_cap - last.velocity))
            else:
                acc = c.kc * (target_v - last.velocity)
            last._tailgate_acc = max(c.min_a, min(c.max_a, acc))
        while self.cut_ins and t >= self.cut_ins[0][0]:
            _, idx, gap, dv = self.cut_ins.pop(0)
            idx = min(idx, len(c.cars) - 1)
            ego = c.cars[idx]
            ahead = c.cars[idx - 1]
            cur_gap = c.ring_gap(ego.pos, ahead.pos, ahead.length, L)
            if cur_gap < gap + 4.0 + 3.0:
                continue   # no room: the cut-in does not happen
            from simulation.car import Car
            new = Car(length=4, color='#f59e0b', pos=(ego.pos - gap - 4) % L, min_dis=ego.min_dis,
                      velocity=max(0.0, ego.velocity + dv), acceleration=0.0, current_road=ego.current_road)
            new.is_human = True
            new.driver_type = 'HUMAN'
            new.human_profile = {'a_max': 1.5, 'b': 2.0, 'T': 1.2, 's0': 3.0, 'delta': 4.0, 'v0': self.sc['v_des']}
            new.is_rl = False
            new.rl_action = 0.0
            new.integration_factor = 0.0
            new._rear_hold = None
            new._filtered_cmd = 0.0
            new.collision_timer = 0
            new.gap_history = []
            new.just_collided = new.just_collided_front = new.just_collided_rear = False
            new._raw_front_gap = float('inf')
            new.is_cut_in = True
            c.cars.insert(idx, new)
            ego.current_road.enter_road(new) if hasattr(ego.current_road, 'enter_road') else None
            c._perceived_cache = None
            c._delay_buffer = [[(x.pos, x.velocity) for x in c.cars]]
        if self.stop and not self.stop_done and t >= self.stop[1]:
            idx = min(self.stop[0], len(c.cars) - 2)
            car = c.cars[idx]
            v = float(car.velocity)
            c.car_velocity_profiles[idx] = [(0.0, v), (t, v), (t + max(0.8, v / 4.5), 0.0), (1e6, 0.0)]
            car.is_rl = False
            car.is_scripted = True
            self.stop_done = True

    def after_decision(self):
        last = self.city.cars[-1]
        if getattr(last, '_tailgate_acc', None) is not None:
            last.acceleration = last._tailgate_acc


def _obs(city, kind, params, policy):
    if kind in ('MIF', 'MRES', 'ACL', 'MIF2', 'MRES2'):
        from env.blend_env import BlendTrafficEnv
        return BlendTrafficEnv.city_obs(city, params['v_des'], {'MIF': 'mpc_if', 'MRES': 'mpc_res', 'ACL': 'accel',
                                                                'MIF2': 'mpc_if2', 'MRES2': 'mpc_res2'}[kind])
    if kind in ('IF', 'RES'):
        from env.blend_env import BlendTrafficEnv
        mode = 'learned'
        if kind == 'RES':
            mode = 'residual3' if int(policy.observation_space.shape[0]) == 10 else 'residual'
        return BlendTrafficEnv.city_obs(city, params['v_des'], mode)
    from env.accel_traffic_env import AccelTrafficEnv
    obs_dim = int(policy.observation_space.shape[0])
    o = AccelTrafficEnv.get_city_obs(city, params['v_des'], obs_dim=obs_dim)
    rn = getattr(city, 'rear_noise', 0.0)
    if rn > 0:   # the earlier policy has rear features 3 (gap, sigma 10 m) and 4 (speed, sigma 4 m/s)
        rng = city._rear_rng
        o[:, 3] += rng.normal(0.0, rn, size=o.shape[0]) / 10.0
        o[:, 4] += rng.normal(0.0, 0.5 * rn, size=o.shape[0]) / 4.0
    return o


def run_one(ctrl, sc):
    city, params, policy_path, kind = build(ctrl, sc)
    dt = params['dt']
    policy = load_policy(policy_path) if policy_path else None
    ev_events = Events(city, sc, params)
    steps = int(round(sc['dur'] / dt))
    L = city.roads[0].length

    def controlled():
        return [i for i, c in enumerate(city.cars)
                if i > 0 and not getattr(c, 'is_human', False) and not getattr(c, 'is_reckless', False)
                and not getattr(c, 'is_scripted', False) and i < len(city.cars) - 1]

    n0 = len(city.cars)
    v_rec = {id(c): [] for c in city.cars}
    a_prev = {}
    jerks, coll_steps, rear_coll_steps = [], 0, 0
    min_gap, min_ttc = float('inf'), float('inf')
    excess, exposed, n_samples = [], 0, 0
    iF_vals = []
    energy0 = {id(c): c.energy_used for c in city.cars}
    lead_v = []
    for step in range(steps):
        t = round(step * dt, 3)
        ev_events.before_step(t)
        for c in city.cars:
            v_rec.setdefault(id(c), [])
        if policy is not None:
            obs = _obs(city, kind, params, policy)
            act, _ = policy.predict(obs, deterministic=True)
            act = np.ravel(act)
            for j, car in enumerate(city.cars[1:]):
                if getattr(car, 'is_rl', False) and j < len(act):
                    car.rl_action = float(act[j])
        if hasattr(city, '_tailgate_hook'):
            pass
        city.driver_decision_hook = ev_events.after_decision
        _run_step(city, dt, ev_events)
        lead_v.append(city.cars[0].velocity)
        ctl = controlled()
        for i in ctl:
            car = city.cars[i]
            a = car.acceleration
            if id(car) in a_prev:
                jerks.append(abs(a - a_prev[id(car)]) / dt)
            a_prev[id(car)] = a
            front = city.cars[i - 1]
            g = city.ring_gap(car.pos, front.pos, front.length, L)
            g = min(g, getattr(car, '_raw_front_gap', float('inf')))
            min_gap = min(min_gap, g)
            closing = car.velocity - front.velocity
            if closing > 0.05 and g > 0:
                min_ttc = min(min_ttc, g / closing)
            if car.velocity > 3.0:
                des = params['min_dis'] + car.velocity * params['reaction_time']
                excess.append(g - des)
                exposed += int(g > des + EXPOSURE_MARGIN_M)
                n_samples += 1
            if getattr(car, 'integration_factor', None) is not None and kind in ('IF', 'RES', 'SAE', 'MIF', 'MPCF', 'MIF2', 'MPCR'):
                iF_vals.append(car.integration_factor)
        if any(getattr(city.cars[i], 'just_collided_front', False) for i in ctl):
            coll_steps += 1
        if any(getattr(city.cars[i], 'just_collided_rear', False) for i in ctl):
            rear_coll_steps += 1
        for c in city.cars:
            v_rec[id(c)].append(c.velocity)

    w = int(WARMUP_S / dt)
    ctl_final = controlled()
    std_lead = float(np.std(lead_v[w:]))
    stds = [float(np.std(v_rec[id(city.cars[i])][w:])) for i in ctl_final if len(v_rec[id(city.cars[i])]) > w + 10]
    energy = float(sum(city.cars[i].energy_used - energy0.get(id(city.cars[i]), 0.0) for i in ctl_final))
    mean_v = float(np.mean([np.mean(v_rec[id(city.cars[i])]) for i in ctl_final])) if ctl_final else float('nan')
    return {
        'collision_steps': int(coll_steps),
        'rear_collision_steps': int(rear_coll_steps),
        'min_gap_m': float(min_gap),
        'min_ttc_s': float(min_ttc),
        'mean_abs_jerk': float(np.mean(jerks)) if jerks else 0.0,
        'energy_kwh_per_car': energy / max(1, len(ctl_final)),
        'mean_speed': mean_v,
        'lead_mean_speed': float(np.mean(lead_v)),
        'mean_excess_gap_m': float(np.mean(excess)) if excess else float('nan'),
        'cutin_exposure_pct': 100.0 * exposed / max(1, n_samples),
        'speed_std_amp_max': float(max(stds) / std_lead) if (stds and std_lead > 0.05) else float('nan'),
        'mean_iF': float(np.mean(iF_vals)) if iF_vals else float('nan'),
        'n_ctl': len(ctl_final),
        'n_cars_start': n0,
    }


def _run_step(city, dt, ev):
    """City.run with the tailgater override applied after the decision and before the move."""
    orig = city.driver_decision

    def dd():
        orig()
        ev.after_decision()
    city.driver_decision = dd
    try:
        city.run(dt)
    finally:
        city.driver_decision = orig


def _job(a):
    sid, ctrl, sc = a
    t0 = time.time()
    r = run_one(ctrl, sc)
    r['runtime_s'] = round(time.time() - t0, 1)
    return sid, ctrl, r


def get_suite(name, per_family=5, n_random=20):
    if name == 'stress':
        from evaluation.bcc_stress_scenarios import get_stress_scenarios
        return get_stress_scenarios(per_family)
    if name == 'heldout':
        from evaluation.heldout_scenarios import get_heldout_scenarios
        return get_heldout_scenarios(n_random=n_random)
    return get_suite('stress', per_family) + get_suite('heldout', per_family, n_random)


def summarize(results, ctrls, scenarios, ref='BCC'):
    out = {}
    for c in ctrls:
        rows = [(s, results[s['id']][c]) for s in scenarios if c in results[s['id']]]
        if not rows:
            continue

        def ratio(key):
            vals = [r[key] / results[s['id']][ref][key] for s, r in rows
                    if ref in results[s['id']] and results[s['id']][ref][key] > 1e-9]
            return float(np.exp(np.mean(np.log(vals)))) if vals else float('nan')
        amps = [r['speed_std_amp_max'] for _, r in rows if not math.isnan(r['speed_std_amp_max'])]
        out[c] = {
            'n': len(rows),
            'scen_with_collision': int(sum(r['collision_steps'] > 0 or r['rear_collision_steps'] > 0 for _, r in rows)),
            'worst_min_gap_m': float(min(r['min_gap_m'] for _, r in rows)),
            'energy_vs_' + ref: ratio('energy_kwh_per_car'),
            'speed_vs_' + ref: ratio('mean_speed'),
            'mean_excess_gap_m': float(np.nanmean([r['mean_excess_gap_m'] for _, r in rows])),
            'cutin_exposure_pct': float(np.mean([r['cutin_exposure_pct'] for _, r in rows])),
            'median_speed_amp': float(np.median(amps)) if amps else float('nan'),
            'mean_abs_jerk': float(np.mean([r['mean_abs_jerk'] for _, r in rows])),
            'mean_iF': float(np.nanmean([r['mean_iF'] for _, r in rows])) if any(not math.isnan(r['mean_iF']) for _, r in rows) else float('nan'),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', default='stress', choices=['stress', 'heldout', 'both'])
    ap.add_argument('--ctrls', nargs='+', default=['ACC', 'BCC', 'SAE'])
    ap.add_argument('--per-family', type=int, default=5)
    ap.add_argument('--random', type=int, default=20)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument('--out', default='evaluation/blend_results/results.json')
    a = ap.parse_args()
    scen = get_suite(a.suite, a.per_family, a.random)
    res = {s['id']: {} for s in scen}
    # per-job cache (out + '.cache.jsonl'): an interrupted evaluation resumes where it stopped
    cache = Path(a.out + '.cache.jsonl')
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                sid, c, r = json.loads(line)
            except ValueError:
                continue
            if sid in res and c in a.ctrls:
                res[sid][c] = r
    jobs = [(s['id'], c, s) for s in scen for c in a.ctrls if c not in res[s['id']]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(cache, 'a') as cf:
        for n, f in enumerate(as_completed([ex.submit(_job, j) for j in jobs]), 1):
            sid, c, r = f.result()
            res[sid][c] = r
            cf.write(json.dumps([sid, c, r], default=float) + '\n')
            cf.flush()
            if n % 20 == 0 or n == len(jobs):  # noqa
                print(f'[{n}/{len(jobs)} {time.time() - t0:5.0f}s]', flush=True)
    fams = sorted({s['family'] for s in scen})
    summ = {'all': summarize(res, a.ctrls, scen)}
    for f in fams:
        summ[f] = summarize(res, a.ctrls, [s for s in scen if s['family'] == f])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'ctrls': a.ctrls, 'suite': a.suite, 'results': res, 'summary': summ,
                               'scenarios': [{k: v for k, v in s.items() if k not in ('profile', 'follower_profile', 'human_assignments')} for s in scen]},
                              indent=1, default=float))
    for f in ['all'] + fams:
        print(f'\n== {f}')
        print(f"{'ctrl':28s} coll minGap  E/BCC  v/BCC  excessGap  exposure%  amp   jerk  iF")
        for c, s in summ[f].items():
            print(f"{c[:28]:28s} {s['scen_with_collision']:4d} {s['worst_min_gap_m']:6.2f} {s['energy_vs_BCC']:6.3f} "
                  f"{s['speed_vs_BCC']:6.3f} {s['mean_excess_gap_m']:9.2f} {s['cutin_exposure_pct']:9.2f} "
                  f"{s['median_speed_amp']:5.2f} {s['mean_abs_jerk']:5.2f} {s['mean_iF']:5.2f}")


if __name__ == '__main__':
    main()
