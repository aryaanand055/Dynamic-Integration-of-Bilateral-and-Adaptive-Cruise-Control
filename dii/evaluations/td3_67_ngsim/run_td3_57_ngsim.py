"""TD3_57 (checkpoint committed in be303cf, 10 Nov; 6D obs) on the Zhu 2020 NGSIM replay, run on the
CURRENT repo code (5fa0785: alpha 0.40 actuator lag, 0.035 deadband, FSM supervisor) with the same protocol
as run_td3_67_ngsim.py.  Usage: python3 run_td3_57_ngsim.py REPO_DIR"""
import os, sys, json, numpy as np, scipy.io as sio
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_td3_67_ngsim as R
R.CTRLS = ['TD3_67']           # rollout() uses this name for "the RL car"; the weights below are TD3_57
m = R.np_td3.NumpyTD3(os.path.join(HERE, 'TD3_57_be303cf.zip'))
test = list(sio.loadmat(R.D + 'testSet.mat')['validationData'][:, 0])
train = list(sio.loadmat(R.D + 'trainSet.mat')['calibrationData'][:, 0])
out = {}
r, P = R.evaluate(test, m); out['test_403'] = r['controllers']['TD3_67']
r2, _ = R.evaluate(test + train, m); out['all_1341'] = r2['controllers']['TD3_67']
json.dump(out, open(os.path.join(HERE, 'td3_57_ngsim_results.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(HERE, 'td3_57_test_dists.npz'), **{m_: P['TD3_67'][m_] for m_ in R.M})
print(json.dumps(out))
