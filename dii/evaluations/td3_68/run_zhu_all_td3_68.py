"""Zhu 2020 (TTC/headway/jerk) + Zhu 2018 (RMSPE) protocol on ALL 1,341 NGSIM I-80 events and the 403 test events,
repo code given as REPO_DIR, for ACC/BCC/ACC+BCC and TD3_57/67/68 weights (IDM excluded, per user).
Usage: python3 run_zhu_all_td3_68.py REPO_DIR ZIP_DIR OUT_JSON [models comma list]"""
import os, sys, json, numpy as np, scipy.io as sio
sys.argv_ = list(sys.argv)
REPO, ZD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
names = sys.argv[4].split(',') if len(sys.argv) > 4 else ['TD3_68', 'TD3_67', 'TD3_57']
classical = len(sys.argv) <= 5
sys.argv = [sys.argv[0], REPO]
sys.path.insert(0, '/mnt/project-files/dii/td3_67_ngsim'); import run_td3_67_ngsim as R
test = list(sio.loadmat(R.D + 'testSet.mat')['validationData'][:, 0])
train = list(sio.loadmat(R.D + 'trainSet.mat')['calibrationData'][:, 0])
out = {}
for label, ev in [('test_403', test), ('all_1341', test + train)]:
    out[label] = {}
    if classical:
        R.CTRLS = ['ACC', 'BCC', 'ACC+BCC']; r, _ = R.evaluate(ev, None); out[label].update(r['controllers'])
    for n in names:
        m = R.np_td3.NumpyTD3(os.path.join(ZD, n + '.zip')); R.CTRLS = ['TD3_67']
        r, P = R.evaluate(ev, m); res = r['controllers']['TD3_67']
        res['share_jerk_at_cap_5'] = float(np.mean(P['TD3_67']['jerk'] >= 4.99)); out[label][n] = res
json.dump(out, open(OUT, 'w'), indent=1)
