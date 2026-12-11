"""
Zhu et al. (2020) NGSIM I-80 human-driver comparison, rerun on the current repo (commit 5fa0785,
18 Nov 2026) with TD3_67 + the Phase 31 hybrid layer, exactly as committed:
 - simulation.rl_city.RLCity of HEAD (alpha 0.40 actuator lag, 0.035 deadband, emergency-only 25 m/s^3)
 - AccelTrafficEnv.get_city_obs of HEAD (6D obs, velocity-gated rear decoupling)
 - td3_accel_agent.zip of HEAD (TD3_67), run with numpy (np_td3.py).
ACC / BCC / ACC+BCC are also rerun on HEAD City (which now gives every controller the same actuator lag).
Same protocol and metrics as dii/literature_indices/zhu_exact.py, zhu_humanlike.py, zhu_all.py.
Usage: python3 run_td3_67_ngsim.py REPO_DIR
"""
import os, sys, json
import numpy as np, scipy.io as sio
from scipy.stats import ks_2samp
REPO = sys.argv[1] if len(sys.argv) > 1 else '/home/user/repo'
LIT = '/mnt/project-files/dii/literature_indices'
D = '/mnt/project-files/dii/zhu2020_data/'
sys.path.insert(0, LIT); import np_td3            # installs the sb3 stub
sys.path.insert(0, REPO); os.chdir(REPO)
from simulation.city import City
from simulation.rl_city import RLCity
from simulation.config import DEFAULT_SIM_PARAMS
from env.accel_traffic_env import AccelTrafficEnv
DT = 0.1
CTRLS = ['ACC', 'BCC', 'ACC+BCC', 'TD3_67']
M = ('ttc', 'headway', 'jerk')


def metrics(gap, v, vl, a):
    rel = vl - v
    with np.errstate(divide='ignore', invalid='ignore'):
        ttc = -gap / rel; hw = gap / v
    j = np.abs(np.diff(a) / DT)
    pos = ttc[(ttc > 0) & np.isfinite(ttc)]
    return {'ttc': ttc[(ttc > 0) & (ttc <= 50)], 'headway': hw[np.isfinite(hw) & (v > 0.1)], 'jerk': j,
            'min_ttc': float(pos.min()) if len(pos) else np.inf}


def rmspe(sim, obs):
    return float(np.sqrt(np.sum((sim - obs) ** 2) / np.sum(obs ** 2)))


def _gaps(city, car):
    L = city.roads[0].length
    others = [c for c in city.cars if c is not car and not getattr(c, 'has_exited', False)]
    f = min(others, key=lambda o: ((car.pos - o.pos) % L) or float('inf'))
    b = min(others, key=lambda o: ((o.pos - car.pos) % L) or float('inf'))
    return ((car.pos - f.pos - f.length) % L, f.velocity, (b.pos - car.pos - car.length) % L)


def rollout(ctrl, e, model):
    gap0, v0, vl = e[:, 0], e[:, 1], e[:, 3]
    n = len(v0); p = dict(DEFAULT_SIM_PARAMS); p['max_v'] = 35.0; p['car_number'] = 3; p['dt'] = DT
    p['v_des'] = max(float(v0[0]), 1.0)
    args = [p[k] for k in ['car_number', 'kd', 'kv', 'kc', 'v_des', 'max_v', 'min_v', 'min_dis',
                           'reaction_time', 'headway_time', 'max_a', 'min_a', 'min_gap']]
    city = RLCity() if ctrl == 'TD3_67' else City()
    city.init(*args, dt=DT, model='ACC' if ctrl == 'TD3_67' else ctrl)
    city.v_des = min(p['max_v'], max(1.1 * float(vl.max()), 5.0))
    city.lead_velocity_profile = [(i * DT, float(x)) for i, x in enumerate(vl)] + [(999.0, float(vl[-1]))]
    c0, c1, c2 = city.cars
    c0.velocity, c1.velocity, c2.velocity = float(vl[0]), float(v0[0]), float(v0[0])
    c1.pos = (c0.pos + c0.length + max(float(gap0[0]), 1.0)) % 1000
    c2.pos = (c1.pos + c1.length + 6 + 0.8 * float(v0[0])) % 1000
    if ctrl == 'TD3_67':
        for i, c in enumerate(city.cars): c.is_rl = i > 0; c.rl_action = 0.0
    g, v, lv, a, bg = [], [], [], [], []
    for _ in range(n):
        if ctrl == 'TD3_67':
            obs = AccelTrafficEnv.get_city_obs(city, city.v_des, obs_dim=model.observation_space.shape[0])
            act, _ = model.predict(obs, deterministic=True)
            for i, c in enumerate(city.cars[1:]):
                if getattr(c, 'is_rl', False): c.rl_action = float(np.ravel(act[i])[0])
        city.run(DT)
        x, y, z = _gaps(city, c1)
        g.append(x); lv.append(y); bg.append(z); v.append(c1.velocity); a.append(c1.acceleration)
    g, v, lv, a, bg = map(np.array, (g, v, lv, a, bg))
    near = bool(g[5:].min() < 0.5 or bg[5:].min() < 0.5)
    return g, v, lv, a, near


def evaluate(ev, model):
    per = {'Human (NGSIM)': [metrics(e[:, 0], e[:, 1], e[:, 3], np.diff(e[:, 1]) / DT) for e in ev]}
    ex = {'Human (NGSIM)': {'collisions': 0, 'near_crash_0.5m': int(sum(e[:, 0].min() < 0.5 for e in ev))}}
    for c in CTRLS:
        out, rs, rv, nc, nn = [], [], [], 0, 0
        for e in ev:
            g, v, vl, a, near = rollout(c, e, model)
            out.append(metrics(g, v, vl, a))
            n = min(len(g), len(e) - 1)
            rs.append(rmspe(g[:n], e[1:n + 1, 0])); rv.append(rmspe(v[:n], e[1:n + 1, 1]))
            nc += int(g.min() < 0); nn += int(near)
        per[c] = out
        ex[c] = {'collisions': nc, 'near_crash_0.5m': nn, 'rmspe_spacing_mean': float(np.mean(rs)),
                 'rmspe_speed_mean': float(np.mean(rv))}
    P = {k: {m: np.concatenate([x[m] for x in L]) for m in M} for k, L in per.items()}
    H = P['Human (NGSIM)']; res = {'n_events': len(ev), 'controllers': {}}
    for k, d in P.items():
        r = {'events_min_ttc_below_5s': float(np.mean([x['min_ttc'] < 5 for x in per[k]])),
             'headway_mean': float(np.mean(d['headway'])), 'jerk_mean_abs': float(np.mean(d['jerk'])), **ex[k]}
        if k != 'Human (NGSIM)':
            for m in M: r[f'ks_{m}'] = float(ks_2samp(d[m], H[m]).statistic)
            r['ks_mean'] = float(np.mean([r[f'ks_{m}'] for m in M]))
        res['controllers'][k] = r
        print(f"{k:14s}", {a_: round(b, 3) for a_, b in r.items()}, flush=True)
    return res, P


if __name__ == '__main__':
    model = np_td3.NumpyTD3(os.path.join(REPO, 'td3_accel_agent.zip'))
    print('obs dim', model.observation_space.shape, flush=True)
    test = list(sio.loadmat(D + 'testSet.mat')['validationData'][:, 0])
    train = list(sio.loadmat(D + 'trainSet.mat')['calibrationData'][:, 0])
    out = {}
    print('== 403 test events', flush=True)
    out['test_403'], P = evaluate(test, model)
    print('== all 1,341 events', flush=True)
    out['all_1341'], _ = evaluate(test + train, model)
    HERE = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(HERE, 'td3_67_ngsim_results.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(HERE, 'td3_67_test_dists.npz'),
                        **{f'{k}|{m}': P[k][m] for k in P for m in M})
