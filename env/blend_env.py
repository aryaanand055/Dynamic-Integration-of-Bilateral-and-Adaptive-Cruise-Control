"""
blend_env.py: training environment in which a shared TD3 policy sets the ACC/BCC integration
factor iF of each automated car. The controller is the SAE dynamic-integration law
(simulation/blend_city.py, controller 'LEARNED'); the policy never commands acceleration directly
and there is no supervisory layer.

  action  u in [-1, 1] per car  ->  iF = (u + 1) / 2
  obs     8 features per car (see car_obs)
  reward  6 named terms per car (see _reward); weights in REWARD_WEIGHTS

Scenario mix: waves, stop-and-go, speed drops and hard braking of the lead, plus the six BCC
stress families of evaluation/bcc_stress_scenarios.py, all drawn from a training seed stream
(TRAIN_SEED + episode counter) that never overlaps the evaluation seeds. The random
Ornstein-Uhlenbeck lead generator of the held-out suite is NOT used in training.
"""
import math

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from simulation.blend_city import BlendCity
from evaluation.bcc_stress_scenarios import make_scenario, FAMILIES as STRESS_FAMILIES, TRAIN_SEED

OBS_DIM = 8
OBS_DIM_RESIDUAL = 9   # + the SAE rule's current iF
OBS_DIM_RESIDUAL3 = 10  # + rear inverse time-to-collision (closing speed / rear gap)
MODES = ('learned', 'residual', 'residual3', 'mpc_if', 'mpc_res', 'accel', 'mpc_if2', 'mpc_res2', 'mpc_res3')
OBS_DIMS = {'learned': 8, 'residual': 9, 'residual3': 10, 'mpc_if': 9, 'mpc_res': 10, 'accel': 9, 'mpc_if2': 9, 'mpc_res2': 10, 'mpc_res3': 10}
MODE_CONTROLLER = {'learned': 'LEARNED', 'residual': 'RESIDUAL', 'residual3': 'RESIDUAL',
                   'mpc_if': 'MPC_IF', 'mpc_res': 'MPC_RES', 'accel': 'ACCEL',
                   'mpc_if2': 'MPC_IF', 'mpc_res2': 'MPC_RES', 'mpc_res3': 'MPC_RES'}
# A2 (mpc_if2): bilateral MPC with the soft rear-gap constraint. B2 (mpc_res2): extra wave-damping
# weight and a small penalty on the size of the learned correction.
# B3 (mpc_res3): B2 plus the gated rear-gap constraint (same gate as A3)
MODE_MPC_PARAMS = {'mpc_if2': {'rear_constraint': True}, 'mpc_res3': {'rear_constraint': True}}
B2_REWARD = {'wave_extra': 2.0, 'correction': 0.1}
REAR_SHAPED = ('residual3', 'mpc_if', 'mpc_res', 'accel', 'mpc_if2', 'mpc_res2', 'mpc_res3')   # v3 rear-threat shaping + extra tailgaters
# Lagrangian safety constraint (mode accel): reward -= lam * safety_cost, lam updated per episode by
# dual ascent so that the mean per-step safety cost stays below LAG['target'].
# v2 of the dual update (the first, lr 0.05/target 0.002 relative, drove lam to its cap within 100k
# steps and the policy learned to stand still): absolute step, warm-up, lower cap.
LAG = {'lr': 20.0, 'target': 0.01, 'lam0': 1.0, 'lam_max': 10.0, 'warmup_episodes': 30}
# v3 (mode residual3): rear-threat shaping, applied only in that mode
V3_REAR = {'ttc_thresh': 4.0, 'contact': 20.0, 'weight': 4.0, 'tailgater_extra_p': 0.10}
N_CARS = 12
N_AGENTS = N_CARS - 2          # cars 1..10; car 11 is the trailing car (plain ACC or scripted)
DT = 0.1
EP_SECONDS = 70.0

REWARD_WEIGHTS = {
    'energy': 0.5,      # positive traction power
    'comfort': 0.2,     # jerk
    'balloon': 1.0,     # front gap far above the desired gap (lost throughput, cut-in exposure)
    'front_safety': 3.0,  # short time gap / TTC to the car ahead, collisions
    'rear_safety': 2.0,   # short TTC from the car behind, rear collisions
    'wave': 1.0,        # amplifying the acceleration of the car ahead (local string stability)
}
BASE_FAMILIES = ('wave', 'stop_go', 'speed_changes', 'hard_brake')


def _wave(rng, dur):
    base, amp, per = rng.uniform(12, 22), rng.uniform(2.0, 5.0), rng.uniform(10, 25)
    return [(float(t), float(base + amp * math.sin(2 * math.pi * t / per))) for t in np.arange(0, dur + 0.5, 0.5)], base + amp


def _stop_go(rng, dur):
    v = rng.uniform(10, 22)
    t, prof = 0.0, [(0.0, v)]
    while t < dur:
        t += rng.uniform(6, 14); prof.append((t, v))
        t += rng.uniform(3, 5); prof.append((t, 0.0))
        t += rng.uniform(3, 12); prof.append((t, 0.0))
        t += rng.uniform(5, 8); prof.append((t, v))
    return prof, v


def _speed_changes(rng, dur):
    v = rng.uniform(10, 26)
    t, prof, vmax = 0.0, [(0.0, v)], v
    while t < dur:
        t += rng.uniform(5, 15); prof.append((t, v))
        v = float(np.clip(v + rng.uniform(-10, 8), 2.0, 28.0)); vmax = max(vmax, v)
        t += rng.uniform(2, 6); prof.append((t, v))
    return prof, vmax


def _hard_brake(rng, dur):
    v = rng.uniform(14, 26)
    t0 = rng.uniform(10, 30)
    v_low = v * rng.uniform(0.0, 0.5)
    t1 = t0 + (v - v_low) / rng.uniform(3.5, 5.0)
    return [(0.0, v), (t0, v), (t1, v_low), (t1 + rng.uniform(3, 10), v_low), (t1 + 20, v), (dur + 5, v)], v


def training_scenario(rng, k, extra_tailgater_p=0.0):
    """One training episode. 45 % base lead families, 55 % BCC stress families.
    extra_tailgater_p (v3): probability of forcing a tailgater episode first."""
    if extra_tailgater_p > 0 and rng.random() < extra_tailgater_p:
        sc = make_scenario('tailgater', rng, k)
        sc['car_number'] = N_CARS
        sc['id'] = f'train_{k}'
    elif rng.random() < 0.45:
        fam = str(rng.choice(BASE_FAMILIES))
        prof, vmax = {'wave': _wave, 'stop_go': _stop_go, 'speed_changes': _speed_changes,
                      'hard_brake': _hard_brake}[fam](rng, EP_SECONDS)
        sc = dict(id=f'train_{k}', family=fam, car_number=N_CARS, v_des=float(min(30.0, vmax + 2.0)),
                  profile=prof, dur=EP_SECONDS,
                  params={'min_dis': float(rng.uniform(5.0, 7.0)), 'reaction_time': float(rng.uniform(0.7, 1.0))})
    else:
        fam = str(rng.choice(STRESS_FAMILIES))
        sc = make_scenario(fam, rng, k)
        sc['car_number'] = N_CARS
        sc['id'] = f'train_{k}'
        if 'cut_ins' in sc:
            sc['cut_ins'] = [(t, min(i, N_CARS - 2), g, dv) for t, i, g, dv in sc['cut_ins']]
        if 'stop_car' in sc:
            sc['stop_car'] = (min(sc['stop_car'][0], N_CARS - 3), sc['stop_car'][1])
    # extra randomisation on top of every family
    sc['params'].update({'kd': float(rng.uniform(0.7, 1.1)), 'kv': float(rng.uniform(0.4, 0.7))})
    if rng.random() < 0.25 and 'rear_noise' not in sc:
        sc['rear_noise'] = float(rng.uniform(0.3, 2.5))
        sc['rear_dropout'] = float(rng.uniform(0.0, 0.2))
    if rng.random() < 0.2:
        sc['sensor_delay'] = float(rng.choice([0.1, 0.2, 0.3]))
        sc['sensor_noise'] = float(rng.uniform(0.0, 0.4))
    if rng.random() < 0.3:
        humans = rng.choice(np.arange(2, N_CARS - 1), size=int(rng.integers(1, 3)), replace=False)
        sc['human_assignments'] = {int(h): {'a_max': float(rng.uniform(1.0, 2.2)), 'b': float(rng.uniform(1.5, 2.5)),
                                            'T': float(rng.uniform(0.8, 1.8)), 's0': float(rng.uniform(2.5, 5.0)),
                                            'delta': 4.0} for h in humans}
    sc['seed'] = int(rng.integers(0, 2**31 - 1))
    return sc


class BlendTrafficEnv(VecEnv):
    def __init__(self, seed=0, mode='learned'):
        assert mode in MODES
        self.mode = mode
        self.num_rl_cars = N_AGENTS
        dim = OBS_DIMS[mode]
        super().__init__(N_AGENTS, spaces.Box(-np.inf, np.inf, (dim,), np.float32),
                         spaces.Box(-1.0, 1.0, (1,), np.float32))
        self.rng = np.random.default_rng(TRAIN_SEED + 7919 * int(seed))
        self.episode = 0
        self.actions = None
        self.last_breakdown = {}
        self.lam = LAG['lam0']
        self._ep_safety, self._ep_n = 0.0, 0

    # ---------------- observation ----------------
    @staticmethod
    def car_obs(city, car, v_des, mode='learned'):
        L = city.roads[0].length
        states = city.get_perceived_car_states()
        idx = city.cars.index(car)
        front, back = city.neighbours(car)
        pos, v = states[idx]
        fpos, fv = states[city.cars.index(front)]
        g_f = city.ring_gap(pos, fpos, front.length, L)
        des = city.min_dis + v * city.reaction_time
        has_rear = back is not None and idx != len(city.cars) - 1
        if has_rear:
            # a separate sample from the same rear sensor (does not touch the controller's reading)
            bpos, bv = states[city.cars.index(back)]
            g_r = city.ring_gap(bpos, pos, car.length, L)
            rn = getattr(city, 'rear_noise', 0.0)
            if rn > 0:
                rng = getattr(city, '_obs_rng', None)
                if rng is None:
                    rng = city._obs_rng = np.random.default_rng(12345)
                g_r += float(rng.normal(0.0, rn))
                bv = max(0.0, bv + float(rng.normal(0.0, 0.5 * rn)))
            prev = getattr(car, '_obs_rear_prev', None)
            innov = 0.0 if prev is None else abs((g_r - prev) / city.dt - (bv - v))
            car._obs_rear_prev = g_r
            car._obs_innov = 0.9 * getattr(car, '_obs_innov', 0.0) + 0.1 * innov
            rear_gap_err, rear_dv = (g_r - des) / 10.0, (bv - v) / 4.0
            rear_ittc = min(3.0, max(0.0, bv - v) / max(g_r, 0.5))
        else:
            rear_gap_err, rear_dv = 0.0, 0.0
            rear_ittc = 0.0
            car._obs_innov = 0.0
        o = np.array([np.clip((g_f - des) / 10.0, -3, 3), (fv - v) / 4.0,
                      np.clip(rear_gap_err, -3, 3), rear_dv,
                      v / 20.0, car.acceleration / 3.0,
                      min(3.0, getattr(car, '_obs_innov', 0.0) / 10.0),
                      2.0 * getattr(car, 'integration_factor', 0.5) - 1.0], dtype=np.float32)
        if mode == 'accel':
            o[7] = getattr(car, 'rl_action', 0.0)          # previous action instead of iF
        if mode in ('residual', 'residual3'):
            o = np.append(o, np.float32(2.0 * getattr(car, '_sae_if', 1.0) - 1.0))
        if mode in REAR_SHAPED:
            o = np.append(o, np.float32(rear_ittc))
        if mode in ('mpc_res', 'mpc_res2', 'mpc_res3'):
            o = np.append(o, np.float32(getattr(car, '_mpc_nominal', 0.0) / 3.0))
        return o

    @classmethod
    def city_obs(cls, city, v_des, mode='learned'):
        return np.stack([cls.car_obs(city, c, v_des, mode) for c in city.cars[1:]])

    def _get_obs(self):
        return np.stack([self.car_obs(self.city, c, self.sc['v_des'], self.mode) for c in self.agents])

    # ---------------- episode ----------------
    def reset(self):
        from evaluation.blend_eval import Events
        from simulation.config import DEFAULT_SIM_PARAMS
        self.sc = training_scenario(self.rng, self.episode,
                                    V3_REAR['tailgater_extra_p'] if self.mode in REAR_SHAPED else 0.0)
        self.episode += 1
        p = dict(DEFAULT_SIM_PARAMS)
        p.update(self.sc['params'])
        p.update(v_des=self.sc['v_des'], car_number=N_CARS, max_v=32.0)
        self.params = p
        city = BlendCity(MODE_CONTROLLER[self.mode])
        city.mpc_params = dict(MODE_MPC_PARAMS.get(self.mode, {}))
        args = [p[k] for k in ['car_number', 'kd', 'kv', 'kc', 'v_des', 'max_v', 'min_v', 'min_dis',
                               'reaction_time', 'headway_time', 'max_a', 'min_a', 'min_gap']]
        city.init(*args, dt=DT, sensor_delay=self.sc.get('sensor_delay', 0.0),
                  sensor_noise=self.sc.get('sensor_noise', 0.0), noise_seed=self.sc['seed'],
                  rear_noise=self.sc.get('rear_noise', 0.0), rear_dropout=self.sc.get('rear_dropout', 0.0),
                  rear_seed=self.sc['seed'] + 1)
        for idx, spec in self.sc.get('human_assignments', {}).items():
            c = city.cars[idx]
            c.is_human, c.driver_type = True, 'HUMAN'
            c.human_profile = dict(spec, v0=self.sc['v_des'])
        city.lead_velocity_profile = list(self.sc['profile'])
        city.follower_velocity_profile = list(self.sc.get('follower_profile', []))
        for i, c in enumerate(city.cars):
            c.is_rl = 1 <= i <= N_AGENTS and not getattr(c, 'is_human', False)
            c.rl_action = 0.0
            c.integration_factor = 0.5
            c._sae_if = 1.0
        self.city = city
        self.agents = city.cars[1:1 + N_AGENTS]
        self.events = Events(city, self.sc, p)
        self.step_i = 0
        self.max_steps = int(EP_SECONDS / DT)
        return self._get_obs()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        from evaluation.blend_eval import _run_step
        acts = np.clip(np.ravel(self.actions), -1, 1)
        t = round(self.step_i * DT, 3)
        self.events.before_step(t)
        prev_if = np.array([c.integration_factor for c in self.agents])
        prev_acc = {id(c): c.acceleration for c in self.city.cars}
        for j, c in enumerate(self.agents):
            c.rl_action = float(acts[j])
        _run_step(self.city, DT, self.events)
        self.step_i += 1
        rew = self._reward(prev_acc, prev_if)
        obs = self._get_obs()
        done = self.step_i >= self.max_steps
        dones = np.full(N_AGENTS, done)
        infos = [{} for _ in range(N_AGENTS)]
        if done:
            if self.mode == 'accel' and self._ep_n:
                viol = self._ep_safety / self._ep_n
                if self.episode > LAG['warmup_episodes']:
                    self.lam = float(np.clip(self.lam + LAG['lr'] * (viol - LAG['target']), 0.0, LAG['lam_max']))
            self._ep_safety, self._ep_n = 0.0, 0
            for j in range(N_AGENTS):
                infos[j]['terminal_observation'] = obs[j]
            obs = self.reset()
        return obs, rew.astype(np.float32), dones, infos

    # ---------------- reward ----------------
    def _reward(self, prev_acc, prev_if):
        city, W = self.city, REWARD_WEIGHTS
        L = city.roads[0].length
        r = np.zeros(N_AGENTS)
        terms = {k: 0.0 for k in W}
        for j, car in enumerate(self.agents):
            idx = city.cars.index(car)
            controlled = city._controlled(idx, car) and idx != len(city.cars) - 1 and car.is_rl
            if not controlled:
                continue
            front, back = city.neighbours(car)
            v, a = car.velocity, car.acceleration
            # energy: positive traction power, kW / 40
            F = car.mass * a + car.Cr * car.mass * 9.8 + 0.5 * car.Cd * 1.225 * car.frontal_area * v * v
            e = max(0.0, F * v) / 1000.0 / 40.0
            # comfort
            jerk = (a - prev_acc.get(id(car), a)) / DT
            c = (jerk / 5.0) ** 2 + 0.5 * (car.integration_factor - prev_if[j]) ** 2 / DT
            # front gap
            g = min(city.ring_gap(car.pos, front.pos, front.length, L), getattr(car, '_raw_front_gap', 1e9))
            des = city.min_dis + v * city.reaction_time
            balloon = max(0.0, (g - des - 10.0) / 20.0) ** 2 if v > 3.0 else 0.0
            if self.mode == 'accel' and v <= 3.0 and front.velocity > v + 2.0:
                # pure-acceleration policy only: standing still while the car ahead drives away
                balloon += max(0.0, (g - des) / 20.0) ** 2
            fs = 0.0
            if car.just_collided_front:
                fs += 10.0
            if v > 1.0:
                tg = g / v
                fs += max(0.0, (0.8 - tg) / 0.8) ** 2 * 3.0
            closing = v - front.velocity
            if closing > 0.1 and g > 0:
                fs += max(0.0, (3.0 - g / closing) / 3.0) ** 2
            # rear
            rs = 0.0
            if back is not None and idx < len(city.cars) - 1:
                gr = city.ring_gap(back.pos, car.pos, car.length, L)
                cr = back.velocity - v
                v3 = self.mode in REAR_SHAPED
                if car.just_collided_rear:
                    rs += V3_REAR['contact'] if v3 else 5.0
                th = V3_REAR['ttc_thresh'] if v3 else 2.5
                if cr > 0.1 and gr > 0:
                    rs += max(0.0, (th - gr / cr) / th) ** 2
                if v3:
                    rs *= V3_REAR['weight'] / W['rear_safety']
            # wave: amplifying the leader's acceleration
            wv = max(0.0, a * a - front.acceleration ** 2) / 9.0
            parts = {'energy': e, 'comfort': c, 'balloon': balloon, 'front_safety': fs, 'rear_safety': rs, 'wave': wv}
            r[j] = -sum(W[k] * parts[k] for k in W)
            if self.mode in ('mpc_res2', 'mpc_res3'):
                r[j] -= B2_REWARD['wave_extra'] * W['wave'] * wv + B2_REWARD['correction'] * getattr(car, 'rl_action', 0.0) ** 2
            if self.mode == 'accel':
                safety = W['front_safety'] * fs + W['rear_safety'] * rs
                r[j] -= (self.lam - 1.0) * safety       # weight 1 already in r; lam scales the rest
                self._ep_safety += float(car.just_collided_front or car.just_collided_rear) + 0.1 * safety
                self._ep_n += 1
            for k in W:
                terms[k] += W[k] * parts[k]
        self.last_breakdown = terms
        return r

    # ---------------- VecEnv boilerplate ----------------
    def close(self): pass
    def seed(self, seed=None):
        self.rng = np.random.default_rng(TRAIN_SEED + 7919 * int(seed or 0)); return [seed]
    def get_attr(self, attr_name, indices=None): return [getattr(self, attr_name, None)] * N_AGENTS
    def set_attr(self, attr_name, value, indices=None): setattr(self, attr_name, value)
    def env_method(self, method_name, *a, indices=None, **k): return [None] * N_AGENTS
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * N_AGENTS
