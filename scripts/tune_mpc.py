"""Tune the MPC baseline's weights on TRAINING-distribution scenarios only (env/blend_env.training_scenario,
separate seed), never on the evaluation suites. Selection: fewest collision scenarios, then lowest energy."""
import json, sys, numpy as np
sys.path.insert(0, '.')
from evaluation import blend_eval as be
from env.blend_env import training_scenario

CANDIDATES = {
    'default': 'q_e=1,q_v=2,r_u=0.5,r_d=4',
    'smooth': 'q_e=0.5,q_v=1,r_u=1,r_d=10',
    'tight': 'q_e=2,q_v=3,r_u=0.2,r_d=2',
    'eco': 'q_e=0.3,q_v=1,r_u=2,r_d=8',
    'vel': 'q_e=0.5,q_v=4,r_u=0.5,r_d=4',
    'safe': 'q_e=1,q_v=2,r_u=0.5,r_d=4,s_min_extra=3',
}

def scenarios(n=24, seed=424242):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        sc = training_scenario(rng, k)
        sc.pop('human_assignments', None)   # env-format IDM specs; not needed for tuning
        out.append(sc)
    return out

if __name__ == '__main__':
    scs = scenarios()
    res = {}
    for name, w in CANDIDATES.items():
        ctrl = 'MPC:' + w
        rows = [be.run_one(ctrl, s) for s in scs]
        bcc = [be.run_one('BCC', s) for s in scs] if 'BCC' not in res else None
        if bcc: res['BCC'] = bcc
        coll = sum(r['collision_steps'] > 0 or r['rear_collision_steps'] > 0 for r in rows)
        e = float(np.exp(np.mean([np.log(r['energy_kwh_per_car'] / b['energy_kwh_per_car']) for r, b in zip(rows, res['BCC'])])))
        jerk = float(np.mean([r['mean_abs_jerk'] for r in rows]))
        res[name] = dict(weights=w, collisions=int(coll), energy_vs_BCC=e, jerk=jerk)
        print(name, res[name], flush=True)
    res.pop('BCC')
    best = min(res, key=lambda k: (res[k]['collisions'], res[k]['energy_vs_BCC']))
    print('BEST', best, res[best])
    json.dump({'candidates': res, 'best': best}, open('evaluation/blend_results/mpc_tuning.json', 'w'), indent=1)
