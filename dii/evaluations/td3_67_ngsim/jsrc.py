import sys, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:4]; N = 403
exec(open('abl.py').read().split("test = list")[0])
test = list(sio.loadmat('/mnt/project-files/dii/zhu2020_data/testSet.mat')['validationData'][:, 0])[:N]
dr, cap, j, jh, std = [], [], [], [], []
for e in test:
    (g, v, lv, a, raw), fc = rollout(e)
    dr.append(np.abs(np.diff(raw))); jj = np.abs(np.diff(a)) / DT; j.append(jj); cap.append(jj > 4.9)
    std.append(np.std(raw))
print(sys.argv[2].split('/')[-1], sys.argv[1].split('/')[-1], 'mean|d raw|/step', round(float(np.mean(np.concatenate(dr))),3),
      'share steps at 5 m/s3 cap', round(float(np.mean(np.concatenate(cap))),3), 'share jerk>2', round(float(np.mean(np.concatenate(j)>2)),3),
      'raw std', round(float(np.mean(std)),3))
