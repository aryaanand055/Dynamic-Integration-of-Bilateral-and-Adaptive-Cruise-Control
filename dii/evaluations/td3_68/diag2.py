import sys, numpy as np, scipy.io as sio
sys.path.insert(0, '/mnt/project-files/dii/td3_67_ngsim'); import run_td3_67_ngsim as R
from env.accel_traffic_env import AccelTrafficEnv
test = list(sio.loadmat(R.D + 'testSet.mat')['validationData'][:, 0])
m = R.np_td3.NumpyTD3('/tmp/claude-0/w/TD3_68.zip')
e = test[5]; OB=[]; AC=[]
op = m.predict
def p(o, deterministic=True):
    a,s = op(o); OB.append(np.array(o[0] if np.ndim(o)>1 else o)); AC.append(np.ravel(a)); return a,s
m.predict=p
g,v,vl,a,_=R.rollout('TD3_67', e, m)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for t in range(0,200,5): print(t, 'gap %.1f hum %.1f v %.1f vl %.1f a %.2f act'%(g[t], e[t+1,0], v[t], vl[t], a[t]), AC[t], 'obs', OB[t])
