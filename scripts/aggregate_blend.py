"""Aggregate blend_eval result files per suite: stress (without internal_stop) and held-out.
Usage: python scripts/aggregate_blend.py file1.json [file2.json ...]
Learned seeds (any ctrl with ':' and '.zip') are grouped by their results folder; mean +- std over seeds."""
import json, re, sys, numpy as np
sys.path.insert(0, '.')
from evaluation.blend_eval import summarize
STRESS = {'rear_slowdown', 'rear_stop', 'tailgater', 'rear_sensor', 'cut_in'}
KEYS = ['scen_with_collision', 'energy_vs_BCC', 'speed_vs_BCC', 'cutin_exposure_pct', 'median_speed_amp', 'mean_abs_jerk', 'mean_iF']

def group(c):
    m = re.match(r'(\w+):(?:.*/)?(blend_\w+?)_s\d+\.zip', c)
    return f'{m.group(1)}:{m.group(2)}' if m else c

def aggregate(files):
    out = {}
    for f in files:
        d = json.load(open(f))
        sc = d['scenarios']
        suites = {'stress': [s for s in sc if s['family'] in STRESS],
                  'heldout': [s for s in sc if s['family'] not in STRESS | {'internal_stop'}]}
        for sn, ss in suites.items():
            S = summarize(d['results'], d['ctrls'], ss)
            for c, v in S.items():
                g = group(c)
                out.setdefault(sn, {}).setdefault(g, {}).setdefault('runs', {})[c] = v
    for sn in out:
        for g, e in out[sn].items():
            runs = list(e['runs'].values())
            e['mean'] = {k: float(np.nanmean([r[k] for r in runs])) for k in KEYS}
            e['std'] = {k: float(np.nanstd([r[k] for r in runs])) for k in KEYS}
            e['n_runs'] = len(runs)
            e['max_collisions'] = int(max(r['scen_with_collision'] for r in runs))
    return out

if __name__ == '__main__':
    agg = aggregate(sys.argv[1:])
    for sn, gs in agg.items():
        print(f'--- {sn}')
        print(f'{"controller":28s} ' + ' '.join(f'{k[:10]:>14s}' for k in KEYS) + '  maxColl')
        for g, e in gs.items():
            print(f'{g:28s} ' + ' '.join((f'{e["mean"][k]:7.3f}±{e["std"][k]:.3f}' if e['n_runs'] > 1 else f'{e["mean"][k]:14.3f}') for k in KEYS) + f'  {e["max_collisions"]}')
