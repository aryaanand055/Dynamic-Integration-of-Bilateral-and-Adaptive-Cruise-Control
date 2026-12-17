"""
BCC stress scenarios: situations in which the SAE paper argues plain bilateral control is weak,
because a BCC car also reacts to the car BEHIND it.

  rear_slowdown     the trailing car slows down; BCC cars are pulled back, so front gaps balloon
                    (lost throughput and space for other drivers to cut in)
  rear_stop         the trailing car brakes to a stop (e.g. turns off); BCC cars are dragged down
  tailgater         an aggressive car closes in from behind; BCC cars are pushed into their leader
  rear_sensor       the rear sensor is noisy or drops out; only rear-dependent controllers suffer
  cut_in            a car cuts in right in front of a platoon car mid-run
  internal_stop     a car in the middle of the platoon brakes to a stop

Scenario dicts use the same keys as evaluation/heldout_scenarios.py plus:
  follower_profile  [(t, v)] speed profile of the trailing car (City.follower_velocity_profile)
  tailgater_at      time (s) from which the trailing car becomes an aggressive tailgater
  rear_noise, rear_dropout   rear-sensor degradation (BlendCity)
  cut_ins           [(t, car_idx, gap_m, dv_mps)] cut-in events (a car is inserted ahead of car_idx)
  stop_car          (car_idx, t_start)  that car brakes to a standstill from t_start

Two disjoint seed ranges are used: TRAIN_SEED for the training generator and TEST_SEED for the
evaluation suite, so no evaluated episode is ever seen in training.
"""
import numpy as np

TRAIN_SEED = 7_000_000
TEST_SEED = 20261217
FAMILIES = ('rear_slowdown', 'rear_stop', 'tailgater', 'rear_sensor', 'cut_in', 'internal_stop')


def _flat(v, dur):
    return [(0.0, float(v)), (float(dur), float(v))]


def make_scenario(family, rng, idx=0):
    """Draw one scenario of a family. All randomness comes from rng."""
    n = int(rng.choice([8, 10, 12, 15]))
    v = float(rng.uniform(12.0, 26.0))
    dur = 70.0
    sc = dict(id=f'{family}_{idx:02d}', family=family, car_number=n, v_des=min(30.0, v + 2.0),
              type='synthetic', profile=_flat(v, dur), dur=dur,
              params={'min_dis': float(rng.uniform(5.0, 7.0)), 'reaction_time': float(rng.uniform(0.7, 1.0))})
    if family == 'rear_slowdown':
        t0 = float(rng.uniform(8.0, 20.0))
        v_low = v * float(rng.uniform(0.35, 0.7))
        t1 = t0 + (v - v_low) / float(rng.uniform(1.0, 2.5))
        hold = float(rng.uniform(15.0, 30.0))
        sc['follower_profile'] = [(0.0, v), (t0, v), (t1, v_low), (t1 + hold, v_low),
                                  (t1 + hold + 10.0, v), (dur + 5, v)]
        sc['description'] = f'Trailing car slows {v:.0f} -> {v_low:.0f} m/s for {hold:.0f} s while the lead cruises.'
    elif family == 'rear_stop':
        t0 = float(rng.uniform(8.0, 20.0))
        t1 = t0 + v / float(rng.uniform(2.0, 4.0))
        sc['follower_profile'] = [(0.0, v), (t0, v), (t1, 0.0), (dur + 5, 0.0)]
        sc['description'] = f'Trailing car brakes to a stop from {v:.0f} m/s and stays stopped.'
    elif family == 'tailgater':
        sc['tailgater_at'] = float(rng.uniform(5.0, 20.0))
        sc['tailgater_dv'] = float(rng.uniform(4.0, 8.0))
        sc['description'] = 'Trailing car turns into an aggressive tailgater.'
        # the lead also varies so the squeeze is not only at steady state
        sc['profile'] = [(0.0, v), (25.0, v), (30.0, v * 0.6), (40.0, v * 0.6), (46.0, v), (dur, v)]
    elif family == 'rear_sensor':
        sc['rear_noise'] = float(rng.uniform(1.0, 3.0))
        sc['rear_dropout'] = float(rng.uniform(0.0, 0.3))
        a = float(rng.uniform(2.0, 4.0))
        p = float(rng.uniform(12.0, 22.0))
        sc['profile'] = [(float(t), float(v + a * np.sin(2 * np.pi * t / p))) for t in np.arange(0.0, dur + 0.5, 0.5)]
        sc['description'] = f"Rear sensor noise {sc['rear_noise']:.1f} m, dropout {sc['rear_dropout']:.2f}; wavy lead."
    elif family == 'cut_in':
        k = int(rng.integers(1, 3))
        evs = []
        for j in range(k):
            t = float(rng.uniform(10.0, 55.0))
            car_idx = int(rng.integers(1, n - 1))
            evs.append((t, car_idx, float(rng.uniform(3.0, 8.0)), float(rng.uniform(-3.0, 1.0))))
        sc['cut_ins'] = sorted(evs)
        sc['description'] = f'{k} cut-in(s) into the platoon.'
    elif family == 'internal_stop':
        sc['stop_car'] = (int(rng.integers(2, max(3, n - 2))), float(rng.uniform(10.0, 30.0)))
        sc['description'] = 'A car inside the platoon brakes to a full stop and stays stopped.'
    else:
        raise ValueError(family)
    return sc


def get_stress_scenarios(per_family=5, seed=TEST_SEED):
    out = []
    for f_i, fam in enumerate(FAMILIES):
        for k in range(per_family):
            rng = np.random.default_rng(seed + 1000 * f_i + k)
            out.append(make_scenario(fam, rng, k))
    return out
