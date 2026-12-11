"""Zhu 2020 NGSIM replay (403 test events) on repo HEAD fc67ba2 (TD3_68 commit, 22 Nov 2026) for
TD3_68, TD3_67 and TD3_57 weights plus ACC/BCC/ACC+BCC, same protocol as ../td3_67_ngsim/run_td3_67_ngsim.py.
Also reports raw action change per step and share of steps at the 5 m/s^3 jerk cap.
Usage: python3 run_ngsim_td3_68.py REPO_DIR ZIP_DIR"""
import os, sys, json, numpy as np, scipy.io as sio
sys.path.insert(0, '/mnt/project-files/dii/td3_67_ngsim')
import run_td3_67_ngsim as R
ZD = sys.argv[2]
test = list(sio.loadmat(R.D + 'testSet.mat')['validationData'][:, 0])
out = {}
R.CTRLS = ['ACC', 'BCC', 'ACC+BCC']
r, _ = R.evaluate(test, None); out.update(r['controllers'])
for name in ['TD3_68', 'TD3_67', 'TD3_57']:
    m = R.np_td3.NumpyTD3(os.path.join(ZD, name + '.zip'))
    acts, caps = [], []
    orig = m.predict
    def pred(o, deterministic=True, _o=orig):
        a, s = _o(o, deterministic); acts.append(np.ravel(a)[0]); return a, s
    m.predict = pred
    R.CTRLS = ['TD3_67']
    r, P = R.evaluate(test, m)
    j = P['TD3_67']['jerk']
    res = r['controllers']['TD3_67']; res['share_jerk_at_cap_5'] = float(np.mean(j >= 4.99))
    A = np.array(acts); res['mean_abs_action_change'] = float(np.mean(np.abs(np.diff(A))))
    out[name] = res
    print(name, res, flush=True)
json.dump(out, open('/mnt/project-files/dii/td3_68/ngsim_head_fc67ba2.json', 'w'), indent=1)
