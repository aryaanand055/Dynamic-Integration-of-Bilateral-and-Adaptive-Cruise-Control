"""
Held-out test scenarios for the TD3 platoon controllers.

None of these scenarios is used in training (env/accel_traffic_env.py) or in the model selection
that picked the champions (the 11 scenarios in evaluation/evaluate_all_scenarios.py and the
403 Zhu/NGSIM test events). Every scenario moves at least one axis OUTSIDE the training
distribution, and the axis is named in `ood_axis`.

Training distribution, for reference (env/accel_traffic_env.py, SCDR archetypes):
  * platoon size: always 15 cars
  * v_des ~ U(12, 28) m/s, min_dis ~ U(5, 7) m, reaction_time ~ U(0.7, 1.0) s
  * sensor delay <= 0.3 s, position noise <= 0.5 m
  * sinusoidal waves: base U(12, 22), amplitude U(2.5, 4.5) m/s, period U(12, 22) s
  * full stops: 3-4.5 s braking, 10-20 s standstill holds
  * lead speed profiles: data.csv, data1.csv, data2.csv, highway_traffic.csv, Zhu trainSet.mat
    (938 NGSIM events) and a piecewise hold/ramp generator
  * mixed traffic: 1-2 human IDM cars with T ~ U(0.8, 1.6) s, a_max ~ U(1.2, 2.2)

Random families use their own generator (an Ornstein-Uhlenbeck speed process with sparse
hard-braking events), which is not used in training, and a fixed seed base, HELDOUT_SEED.
"""
import numpy as np

HELDOUT_SEED = 20261215
N_RANDOM_EPISODES = 20


def _stop_and_go(v_hi, holds, brake_s, launch_s, cruise_s, t0=0.0):
    """Lead profile with len(holds) full stops. Each stop: cruise, brake in brake_s, hold, relaunch."""
    t, prof = t0, [(t0, v_hi)]
    for h in holds:
        t += cruise_s; prof.append((t, v_hi))
        t += brake_s; prof.append((t, 0.0))
        t += h; prof.append((t, 0.0))
        t += launch_s; prof.append((t, v_hi))
    t += cruise_s; prof.append((t, v_hi))
    return prof, t


def _wave(base, amp, period, dur):
    return [(float(t), float(base + amp * np.sin(2 * np.pi * t / period))) for t in np.arange(0.0, dur + 0.5, 0.5)]


def ou_lead_profile(rng, v_mean, dur, v_max=30.0, theta=0.12, sigma=1.1, p_brake=0.012):
    """Ornstein-Uhlenbeck lead speed (0.5 s samples) with sparse hard-braking events.
    A braking event drops speed by 40-100 % at the simulator's -5 m/s^2 limit (handled by the
    leader's profile tracker), then the OU process recovers towards v_mean."""
    dt = 0.5
    v = v_mean
    prof = []
    t = 0.0
    while t <= dur + 1e-9:
        prof.append((round(t, 3), float(v)))
        if rng.random() < p_brake and t > 5.0:
            v = float(v * rng.uniform(0.0, 0.6))
        else:
            v = v + theta * (v_mean - v) * dt + sigma * np.sqrt(dt) * rng.standard_normal()
        v = float(np.clip(v, 0.0, v_max))
        t += dt
    return prof


def get_heldout_scenarios(n_random=N_RANDOM_EPISODES, seed=HELDOUT_SEED):
    sc = []

    p, d = _stop_and_go(15.0, holds=[6.0, 4.0], brake_s=3.5, launch_s=6.0, cruise_s=10.0)
    sc.append(dict(id='H01_long_platoon_30', family='platoon length', car_number=30, v_des=15.0,
                   type='synthetic', profile=p, dur=d,
                   ood_axis='30 cars (training: always 15)',
                   description='30-car platoon, two full stops with short holds.'))

    sc.append(dict(id='H02_short_platoon_5', family='platoon length', car_number=5, v_des=20.0,
                   type='synthetic', profile=[(0, 20), (10, 20), (14, 8), (24, 8), (30, 20), (50, 20)], dur=50.0,
                   ood_axis='5 cars (training: always 15)',
                   description='5-car platoon, 20 -> 8 -> 20 m/s speed drop.'))

    sc.append(dict(id='H03_fast_wave_7s', family='traffic wave', car_number=15, v_des=19.0,
                   type='synthetic', profile=_wave(16.0, 3.0, 7.0, 60.0), dur=60.0,
                   ood_axis='wave period 7 s (training: 12-22 s)',
                   description='Fast sinusoidal lead oscillation 16 +/- 3 m/s, period 7 s.'))

    sc.append(dict(id='H04_slow_large_wave', family='traffic wave', car_number=15, v_des=24.0,
                   type='synthetic', profile=_wave(18.0, 6.0, 32.0, 80.0), dur=80.0,
                   ood_axis='amplitude 6 m/s, period 32 s (training: 2.5-4.5 m/s, 12-22 s)',
                   description='Large slow wave 18 +/- 6 m/s, period 32 s.'))

    sc.append(dict(id='H05_high_speed_30', family='speed range', car_number=15, v_des=30.0,
                   type='synthetic', profile=[(0, 30), (10, 30), (14, 14), (24, 14), (31, 30), (50, 30)], dur=50.0,
                   ood_axis='v_des 30 m/s (training: 12-28 m/s)',
                   description='30 m/s cruise with a -4 m/s^2 drop to 14 m/s and recovery.'))

    sc.append(dict(id='H06_crawl_jam', family='speed range', car_number=15, v_des=7.0,
                   type='synthetic',
                   profile=[(0, 5), (5, 5), (7.5, 0), (10, 0), (13, 6), (18, 6), (20, 1), (24, 1), (27, 5),
                            (32, 5), (34.5, 0), (37, 0), (40, 4), (45, 4), (47, 2), (52, 6), (60, 6)],
                   dur=60.0,
                   ood_axis='v_des 7 m/s, crawl speeds 0-6 m/s (training: v_des 12-28 m/s)',
                   description='Congested crawl: repeated short stops and 1-6 m/s creeping.'))

    p, d = _stop_and_go(18.0, holds=[2.0, 2.0, 2.0], brake_s=3.6, launch_s=7.2, cruise_s=6.0)
    sc.append(dict(id='H07_repeated_short_stops', family='stops', car_number=15, v_des=18.0,
                   type='synthetic', profile=p, dur=d,
                   ood_axis='three back-to-back stops with 2 s holds (training: single stops, 10-20 s holds)',
                   description='Three -5 m/s^2 stops from 18 m/s with 2 s holds and quick relaunches.'))

    p, d = _stop_and_go(16.0, holds=[8.0], brake_s=4.0, launch_s=6.0, cruise_s=12.0)
    sc.append(dict(id='H08_param_shift', family='parameters', car_number=15, v_des=16.0,
                   type='synthetic', profile=p, dur=d, params={'min_dis': 8.0, 'reaction_time': 1.2},
                   ood_axis='min_dis 8 m, reaction_time 1.2 s (training: 5-7 m, 0.7-1.0 s)',
                   description='Stop-and-go with a longer standstill gap and time gap than in training.'))

    rng_m = np.random.default_rng(seed + 900)
    sc.append(dict(id='H09_mixed_sluggish_humans', family='mixed traffic', car_number=20, v_des=20.0,
                   type='synthetic', profile=ou_lead_profile(rng_m, 15.0, 70.0, v_max=20.0), dur=70.0,
                   human_assignments={i: {'a_max': 0.8, 'b': 1.5, 'T': 2.0, 's0': 4.0, 'delta': 4.0} for i in (3, 7, 11, 15)},
                   ood_axis='20 cars, 4 sluggish IDM humans with T = 2.0 s, a_max 0.8 (training: 15 cars, 1-2 humans, T <= 1.6 s, a_max >= 1.2)',
                   description='20-car mixed platoon, 4 sluggish human drivers, random OU lead.'))

    p, d = _stop_and_go(15.0, holds=[6.0], brake_s=3.5, launch_s=6.0, cruise_s=12.0)
    sc.append(dict(id='H10_heavy_sensor_degradation', family='sensing', car_number=15, v_des=15.0,
                   type='synthetic', profile=p, dur=d, sensor_delay=0.4, sensor_noise=0.6,
                   ood_axis='sensor delay 0.4 s, noise 0.6 m (training: <= 0.3 s, <= 0.5 m)',
                   description='Stop-and-go with sensing worse than anything seen in training. All controllers get the same sensors.'))

    # Random families: OU lead, varied platoon length and speed, fixed seeds.
    car_counts = [10, 20, 25]
    for k in range(n_random):
        rng = np.random.default_rng(seed + k)
        n = car_counts[k % len(car_counts)]
        v_mean = float(rng.uniform(8.0, 24.0))
        prof = ou_lead_profile(rng, v_mean, 90.0, v_max=28.0)
        v_des = float(min(30.0, max(v for _, v in prof) + 1.0))
        # keep the initial platoon inside the 1000 m ring
        while (n - 1) * (4 + 6.0 + 0.8 * v_des) > 900 and n > 5:
            n -= 1
        sc.append(dict(id=f'R{k:02d}_ou_{n}cars', family='random OU', car_number=n, v_des=v_des,
                       type='synthetic', profile=prof, dur=90.0, seed=seed + k,
                       ood_axis=f'{n} cars; OU lead generator (not in training)',
                       description=f'Random OU lead, mean {v_mean:.1f} m/s, {n} cars, seed {seed + k}.'))
    return sc
