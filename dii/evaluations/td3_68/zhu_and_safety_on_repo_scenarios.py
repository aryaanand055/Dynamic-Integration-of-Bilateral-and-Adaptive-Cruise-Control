"""Slide-11 (Zhu et al. 2020 / Zhu 2018 / Rock 2023) measures computed on the repo's 11 benchmark scenarios
(TD3_68 rerun on HEAD fc67ba2, 22 Nov; plus extra safety/comfort measures)
(evaluation/evaluate_all_scenarios.get_scenarios, run exactly via evaluation/driver_intuitiveness.simulate_benchmark_scenario
on the current repo code). Each evaluated follower car in each scenario counts as one "event".
Human reference (no recorded driver exists in these scenarios): the repo's default IDM human-driver model
(Treiber, s0 = 2 m, T = 1.5 s) driven on the same scenario. KS is reported against (a) that IDM human and
(b) the real NGSIM human distributions from slide 11.
Usage: python3 zhu_measures_on_repo_scenarios.py REPO_DIR"""
import os, sys, json, numpy as np
from scipy.stats import ks_2samp
REPO = sys.argv[1] if len(sys.argv) > 1 else '/home/user/repo'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '/mnt/project-files/dii/literature_indices'); import np_td3
sys.path.insert(0, REPO); os.chdir(REPO)
import evaluation.driver_intuitiveness as di
from evaluation.evaluate_all_scenarios import get_scenarios
DT = 0.1; M = ('ttc', 'headway', 'jerk')
CAP = {}
orig = di.compute_dii_metrics
def grab(followers, leader, **kw):
    CAP.setdefault('cur', []).append(followers); return orig(followers, leader, **kw)
di.compute_dii_metrics = grab
ORDER = ['ACC', 'BCC', 'ACC+BCC', 'RL', 'IDM_gap_matched', 'IDM_default']   # order of traces dict in the repo function

def per_trace(f):
    g, v, vf, a = (np.array(f[k], float) for k in ('gap', 'v', 'vf', 'a'))
    rel = vf - v
    with np.errstate(divide='ignore', invalid='ignore'):
        ttc = -g / rel; hw = g / v
    pos = ttc[(ttc > 0) & np.isfinite(ttc)]
    return {'ttc': ttc[(ttc > 0) & (ttc <= 50)], 'headway': hw[np.isfinite(hw) & (v > 0.1)], 'jerk': np.abs(np.diff(a) / DT),
            'min_ttc': float(pos.min()) if len(pos) else np.inf, 'min_gap': float(g[5:].min()), 'g': g, 'v': v, 'a': a,
            'tet3': float(np.mean((ttc > 0) & (ttc < 3))) , 'hw1': float(np.mean((hw < 1.0) & (v > 1.0)))}

def rmspe(s, o): return float(np.sqrt(np.sum((s - o) ** 2) / np.sum(o ** 2)))

ZD = sys.argv[2]
models = {n: os.path.join(ZD, n + '.zip') for n in ('TD3_68', 'TD3_67', 'TD3_57')}
scen = get_scenarios()
traces = {}          # name -> list over scenarios of list of follower dicts
for mname, z in models.items():
    model = np_td3.NumpyTD3(z)
    for sc in scen:
        CAP['cur'] = []
        di.simulate_benchmark_scenario(sc, model)
        runs = dict(zip(ORDER, CAP['cur'][:6]))
        for k, fl in runs.items():
            key = mname if k == 'RL' else k
            if k != 'RL' and mname != 'TD3_68': continue          # classical/IDM identical in both passes
            traces.setdefault(key, []).append((sc['id'], [per_trace(f) for f in fl]))
        print(mname, sc['id'], 'done', flush=True)

ngs = np.load('/mnt/project-files/dii/td3_67_ngsim/td3_67_test_dists.npz')
NG = {m: ngs[f'Human (NGSIM)|{m}'] for m in M}
REF = 'IDM_default'
def summarise(names, sc_filter=None):
    out = {}
    pool = {n: {m: np.concatenate([t[m] for sid, L in traces[n] if (sc_filter is None or sid in sc_filter) for t in L]) for m in M} for n in names}
    for n in names:
        ev = [t for sid, L in traces[n] if (sc_filter is None or sid in sc_filter) for t in L]
        r = {'events': len(ev), 'events_min_ttc_below_5s': float(np.mean([t['min_ttc'] < 5 for t in ev])),
             'headway_mean': float(np.mean(pool[n]['headway'])), 'jerk_mean_abs': float(np.mean(pool[n]['jerk'])),
             'collisions': int(sum(t['min_gap'] < 0 for t in ev)), 'min_ttc_s': float(min(t['min_ttc'] for t in ev)), 'min_gap_m': float(min(t['min_gap'] for t in ev)),
             'time_ttc_below_3s_pct': 100 * float(np.mean([t['tet3'] for t in ev])), 'time_headway_below_1s_pct': 100 * float(np.mean([t['hw1'] for t in ev])),
             'max_decel': float(-min(t['a'].min() for t in ev)), 'jerk_p95': float(np.percentile(pool[n]['jerk'], 95)),
             'time_abs_accel_above_2_pct': 100 * float(np.mean(np.concatenate([np.abs(t['a']) > 2 for t in ev]))), 'near_crash_0.5m': int(sum(t['min_gap'] < 0.5 for t in ev))}
        if n != REF:
            sp, spd = [], []
            for (sid, L), (sid2, H) in zip(traces[n], traces[REF]):
                if sc_filter is not None and sid not in sc_filter: continue
                for t, h in zip(L, H):
                    sp.append(rmspe(t['g'], h['g'])); spd.append(rmspe(t['v'], h['v']))
            r['rmspe_spacing_vs_idm_human'] = float(np.mean(sp)); r['rmspe_speed_vs_idm_human'] = float(np.mean(spd))
            for m in M: r[f'ks_{m}_vs_idm_human'] = float(ks_2samp(pool[n][m], pool[REF][m]).statistic)
            r['ks_mean_vs_idm_human'] = float(np.mean([r[f'ks_{m}_vs_idm_human'] for m in M]))
        for m in M: r[f'ks_{m}_vs_ngsim_human'] = float(ks_2samp(pool[n][m], NG[m]).statistic)
        r['ks_mean_vs_ngsim_human'] = float(np.mean([r[f'ks_{m}_vs_ngsim_human'] for m in M]))
        out[n] = r
    return out
NAMES = ['IDM_default', 'ACC', 'BCC', 'ACC+BCC', 'TD3_57', 'TD3_67', 'TD3_68']
res = {'scenarios': [s['id'] for s in scen], 'all': summarise(NAMES),
       'per_scenario': {s['id']: summarise(NAMES, {s['id']}) for s in scen}}
json.dump(res, open(os.path.join(HERE, 'zhu_and_safety_on_repo_scenarios_fc67ba2.json'), 'w'), indent=1)
for n, r in res['all'].items(): print(n, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
