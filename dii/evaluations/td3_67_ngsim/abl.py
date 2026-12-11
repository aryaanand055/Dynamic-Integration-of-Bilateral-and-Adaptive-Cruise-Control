"""Ablations: why TD3_67 differs from TD3_56 on the Zhu 2020 NGSIM replay (403 test events).
usage: abl.py REPO MODEL_ZIP VARIANT[,VARIANT...]   variants: base, filt56, nodead, nofilt, forcecf, norear, noemerg"""
import os, sys, json, types
import numpy as np, scipy.io as sio
REPO, ZIP, VAR = sys.argv[1], sys.argv[2], set(sys.argv[3].split(','))
sys.path.insert(0, '/mnt/project-files/dii/literature_indices'); import np_td3
sys.path.insert(0, REPO); os.chdir(REPO)
import simulation.rl_city as rc
src = open(os.path.join(REPO, 'simulation/rl_city.py')).read()
if 'nodead' in VAR: src = src.replace('if abs(raw_acc) < 0.035:', 'if False:')
if 'nofilt' in VAR: src = src.replace('target_acc = 0.40 * raw_acc + 0.60 * prev_cmd', 'target_acc = raw_acc')
if src != open(os.path.join(REPO, 'simulation/rl_city.py')).read():
    exec(compile(src, 'rl_city_patched', 'exec'), rc.__dict__)
RLCity = rc.RLCity
if 'forcecf' in VAR:
    import simulation.supervisor as sv
    sv.VehicleSupervisor.update = lambda self, fc, fg, dt: sv.FSMState.CAR_FOLLOWING
if 'filt56' in VAR:
    class F(RLCity):
        def driver_decision(self):
            for car in self.cars:
                if getattr(car, 'is_rl', False) and hasattr(car, 'rl_action'):
                    raw = float(car.rl_action); prev = getattr(car, '_f56', raw)
                    if car.velocity <= 1e-4 and raw > 0.0: prev = max(0.0, prev)
                    car.rl_action = 0.35 * raw + 0.65 * prev; car._f56 = car.rl_action
            super().driver_decision()
    RLCity = F
from simulation.config import DEFAULT_SIM_PARAMS
from env.accel_traffic_env import AccelTrafficEnv
DT = 0.1
model = np_td3.NumpyTD3(ZIP); OD = model.observation_space.shape[0]

def rollout(e):
    gap0, v0, vl = e[:, 0], e[:, 1], e[:, 3]
    n = len(v0); p = dict(DEFAULT_SIM_PARAMS); p['max_v'] = 35.0; p['dt'] = DT
    p['car_number'] = 2 if 'norear' in VAR else 3
    p['v_des'] = max(float(v0[0]), 1.0)
    args = [p[k] for k in ['car_number', 'kd', 'kv', 'kc', 'v_des', 'max_v', 'min_v', 'min_dis',
                           'reaction_time', 'headway_time', 'max_a', 'min_a', 'min_gap']]
    city = RLCity(); city.init(*args, dt=DT, model='ACC')
    city.v_des = min(p['max_v'], max(1.1 * float(vl.max()), 5.0))
    city.lead_velocity_profile = [(i * DT, float(x)) for i, x in enumerate(vl)] + [(999.0, float(vl[-1]))]
    cs = city.cars; c0, c1 = cs[0], cs[1]
    c0.velocity, c1.velocity = float(vl[0]), float(v0[0])
    c1.pos = (c0.pos + c0.length + max(float(gap0[0]), 1.0)) % 1000
    if len(cs) > 2:
        cs[2].velocity = float(v0[0]); cs[2].pos = (c1.pos + c1.length + 6 + 0.8 * float(v0[0])) % 1000
    for i, c in enumerate(cs): c.is_rl = i > 0; c.rl_action = 0.0
    L = city.roads[0].length
    g, v, lv, a, raw, fc = [], [], [], [], [], []
    for _ in range(n):
        obs = AccelTrafficEnv.get_city_obs(city, city.v_des, obs_dim=OD)
        act, _ = model.predict(obs, deterministic=True)
        for i, c in enumerate(cs[1:]): c.rl_action = float(np.ravel(act[i])[0])
        raw.append(c1.rl_action)
        city.run(DT)
        g.append((c1.pos - c0.pos - c0.length) % L); lv.append(c0.velocity); v.append(c1.velocity)
        a.append(c1.acceleration); fc.append(getattr(c1, 'fsm_state', None))
    return [np.array(x) for x in (g, v, lv, a, raw)], fc

def flips(x, thr=0.05):
    s = np.sign(x[np.abs(x) > thr]); return int(np.sum(s[1:] != s[:-1]))

test = list(sio.loadmat('/mnt/project-files/dii/zhu2020_data/testSet.mat')['validationData'][:, 0])
J, HW, RS, FL, FLR, T, FCN, FCD, GAPS = [], [], [], [], [], 0, 0, 0, []
for e in test:
    (g, v, lv, a, raw), fc = rollout(e)
    J.append(np.abs(np.diff(a) / DT)); m = v > 0.1; HW.append(g[m] / v[m])
    n = min(len(g), len(e) - 1)
    RS.append(np.sqrt(np.sum((g[:n] - e[1:n+1, 0])**2) / np.sum(e[1:n+1, 0]**2)))
    FL.append(flips(a)); FLR.append(flips(raw)); T += len(a) * DT / 60
    FCN += sum(1 for s in fc if s is not None and 'FREE' in str(s).upper()); FCD += len(fc)
    GAPS.append(np.mean(g - e[1:len(g)+1, 0][:len(g)]) if len(e) > len(g) else np.mean(g[:-1] - e[1:, 0]))
r = {'variant': sorted(VAR), 'model': os.path.basename(os.path.dirname(ZIP)) + '/' + os.path.basename(ZIP), 'obs_dim': OD,
     'jerk_mean_abs': float(np.mean(np.concatenate(J))), 'headway_mean': float(np.mean(np.concatenate(HW))),
     'rmspe_spacing': float(np.mean(RS)), 'accel_flips_per_min': sum(FL) / T, 'raw_action_flips_per_min': sum(FLR) / T,
     'free_cruise_frac': FCN / FCD, 'mean_gap_minus_human_m': float(np.mean(GAPS))}
print(json.dumps(r), flush=True)
