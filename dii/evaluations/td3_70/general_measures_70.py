"""Wider safety / efficiency / comfort measures (not tied to one paper) for ACC, BCC, ACC+BCC and TD3_57/68/70 (copy of ../td3_68/general_measures.py for HEAD 839c05e),
on (a) the 11 repo scenarios (evaluation/driver_intuitiveness.simulate_benchmark_scenario, every evaluated follower)
and (b) all 1,341 Zhu 2020 NGSIM I-80 events (same replay as run_zhu_all_td3_68.py).
Safety: collisions (front gap < 0 / rear gap < 0), min gap, TET and TIT with TTC* = 3 s (Minderhoud & Bovy 2001),
  DRAC > 3.35 m/s^2 share (Archer 2005 / FHWA SSAM), hard braking a < -3 m/s^2, rear-TTC < 3 s exposure.
Efficiency: mean speed relative to the leader, mean time gap, energy Wh/km (point-mass longitudinal model,
  1500 kg, Cr 0.01, CdA 0.6 m^2, no regeneration), string stability (follower/leader speed std; >1 = amplifies).
Comfort: RMS accel, RMS jerk, p95 |jerk|, share of time outside ISO 15622 limits (a > 2 or a < -3.5 m/s^2),
  accel/brake reversals per minute (|a| > 0.1 on both sides).
Usage: python3 general_measures.py REPO_DIR ZIP_DIR OUT_JSON"""
import os, sys, json, numpy as np, scipy.io as sio
REPO, ZD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], REPO]
sys.path.insert(0, '/mnt/project-files/dii/td3_67_ngsim'); import run_td3_67_ngsim as R
import evaluation.driver_intuitiveness as di
from evaluation.evaluate_all_scenarios import get_scenarios
DT = 0.1; M_, CR, CDA, RHO, G = 1500.0, 0.01, 0.6, 1.2, 9.81

def acc_traces(v, vl, g, a, bg=None, vb=None):
    v, vl, g, a = (np.asarray(x, float) for x in (v, vl, g, a))
    rel = v - vl                                     # closing speed > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        ttc = np.where((rel > 0) & (g > 0), g / rel, np.inf)
        drac = np.where((rel > 0) & (g > 0), rel ** 2 / (2 * g), 0.0)
        hw = np.where(v > 1.0, g / v, np.nan)
    j = np.diff(a) / DT
    P = np.maximum(0.0, M_ * a * v + M_ * G * CR * v + 0.5 * RHO * CDA * v ** 3)
    d = {'n': len(v), 'coll_front': int(np.any(g[5:] < 0)), 'min_gap': float(np.min(g[5:])),
         'tet_s': float(np.sum(ttc < 3) * DT), 'tit': float(np.sum(np.clip(3 - ttc, 0, None)) * DT),
         'drac_hi_s': float(np.sum(drac > 3.35) * DT), 'hard_brake_s': float(np.sum(a < -3) * DT),
         'speed_sum': float(v.sum()), 'lead_speed_sum': float(vl.sum()), 'hw': hw[np.isfinite(hw)],
         'energy_J': float(P.sum() * DT), 'dist_m': float(v.sum() * DT), 'sd_v': float(np.std(v)), 'sd_vl': float(np.std(vl)),
         'a': a, 'j': j, 'iso_out_s': float(np.sum((a > 2) | (a < -3.5)) * DT),
         'rev': int(np.sum((a[1:] * a[:-1] < 0) & (np.abs(a[1:]) > 0.1) & (np.abs(a[:-1]) > 0.1)))}
    if bg is not None:
        bg, vb = np.asarray(bg, float), np.asarray(vb, float)
        rr = vb - v
        with np.errstate(divide='ignore', invalid='ignore'):
            rttc = np.where((rr > 0) & (bg > 0) & (bg < 500), bg / rr, np.inf)
        d['coll_rear'] = int(np.any(bg[5:] < 0)); d['rear_tet_s'] = float(np.sum(rttc < 3) * DT)
    return d

def summarise(L):
    T = sum(x['n'] for x in L) * DT; hours = T / 3600
    A = np.concatenate([x['a'] for x in L]); J = np.concatenate([x['j'] for x in L]); HW = np.concatenate([x['hw'] for x in L])
    r = {'events': len(L), 'collisions_front': sum(x['coll_front'] for x in L), 'min_gap_m': min(x['min_gap'] for x in L),
         'TET_pct_time': 100 * sum(x['tet_s'] for x in L) / T, 'TIT_s2_per_veh_h': sum(x['tit'] for x in L) / hours,
         'DRAC_gt_3.35_pct_time': 100 * sum(x['drac_hi_s'] for x in L) / T, 'hard_brake_pct_time': 100 * sum(x['hard_brake_s'] for x in L) / T,
         'speed_vs_leader_pct': 100 * sum(x['speed_sum'] for x in L) / max(sum(x['lead_speed_sum'] for x in L), 1e-9),
         'time_gap_mean_s': float(np.mean(HW)), 'energy_Wh_per_km': (sum(x['energy_J'] for x in L) / 3600) / max(sum(x['dist_m'] for x in L) / 1000, 1e-9),
         'string_ratio_median': float(np.median([x['sd_v'] / x['sd_vl'] for x in L if x['sd_vl'] > 0.05])),
         'rms_accel': float(np.sqrt(np.mean(A ** 2))), 'rms_jerk': float(np.sqrt(np.mean(J ** 2))), 'p95_abs_jerk': float(np.percentile(np.abs(J), 95)),
         'iso15622_out_pct_time': 100 * sum(x['iso_out_s'] for x in L) / T, 'reversals_per_min': sum(x['rev'] for x in L) / (T / 60)}
    if 'coll_rear' in L[0]:
        r['collisions_rear'] = sum(x['coll_rear'] for x in L); r['rear_TET_pct_time'] = 100 * sum(x['rear_tet_s'] for x in L) / T
    return r

models = {n: R.np_td3.NumpyTD3(os.path.join(ZD, n + '.zip')) for n in ('TD3_70', 'TD3_68', 'TD3_57')}
out = {'scenarios': {}, 'ngsim_1341': {}}
# (a) repo scenarios
CAP = []; orig = di.compute_dii_metrics
def grab(followers, leader, **kw): CAP.append((followers, leader)); return orig(followers, leader, **kw)
di.compute_dii_metrics = grab
ORDER = ['ACC', 'BCC', 'ACC+BCC', 'RL', 'IDM_gap_matched', 'IDM_default']
S = {}
for mn, m in models.items():
    for sc in get_scenarios():
        CAP.clear(); di.simulate_benchmark_scenario(sc, m)
        for name, (fl, ld) in zip(ORDER, CAP[:6]):
            if name.startswith('IDM') or (name != 'RL' and mn != 'TD3_70'): continue
            key = mn if name == 'RL' else name
            for f in fl:
                S.setdefault(key, []).append(acc_traces(f['v'], f['vf'], f['gap'], f['a'], f['bg'], f['vb']))
            # platoon string stability: last follower vs leader
    print('scen', mn, flush=True)
out['scenarios'] = {k: summarise(v) for k, v in S.items()}
# (b) NGSIM
test = list(sio.loadmat(R.D + 'testSet.mat')['validationData'][:, 0]); train = list(sio.loadmat(R.D + 'trainSet.mat')['calibrationData'][:, 0])
ev = test + train
N = {'Human (NGSIM)': [acc_traces(e[1:, 1], e[1:, 3], e[1:, 0], np.diff(e[:, 1]) / DT) for e in ev]}
for c in ['ACC', 'BCC', 'ACC+BCC'] + list(models):
    L = []
    for e in ev:
        if c in models: g, v, vl, a, _ = R.rollout('TD3_67', e, models[c])
        else: g, v, vl, a, _ = R.rollout(c, e, None)
        L.append(acc_traces(v, vl, g, a))
    N[c] = L; print('ngsim', c, flush=True)
out['ngsim_1341'] = {k: summarise(v) for k, v in N.items()}
json.dump(out, open(OUT, 'w'), indent=1, default=float)
for part in out:
    print('==', part)
    for k, r in out[part].items(): print(k, {a: round(b, 3) for a, b in r.items()})
