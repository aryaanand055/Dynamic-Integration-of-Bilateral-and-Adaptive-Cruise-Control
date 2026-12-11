import sys, json, scipy.io as sio
REPO, ZIP = sys.argv[1], sys.argv[2]
sys.argv = ['x', REPO]
sys.path.insert(0, '/mnt/project-files/dii/td3_67_ngsim')
import run_td3_67_ngsim as R
R.CTRLS = ['TD3_67']
m = R.np_td3.NumpyTD3(ZIP)
test = list(sio.loadmat(R.D + 'testSet.mat')['validationData'][:, 0])
res, _ = R.evaluate(test, m)
print('JSON', json.dumps(res['controllers']['TD3_67']))
