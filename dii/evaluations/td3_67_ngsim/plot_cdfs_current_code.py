"""CDF figure (Zhu 2020 Figs 4-6 style) with every controller run on the current repo code (5fa0785)."""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
A = np.load(os.path.join(H, 'td3_67_test_dists.npz')); B = np.load(os.path.join(H, 'td3_57_test_dists.npz'))
P = {k: {m: A[f'{k}|{m}'] for m in ('ttc', 'headway', 'jerk')} for k in ['Human (NGSIM)', 'ACC', 'BCC', 'ACC+BCC']}
P['TD3_57'] = {m: B[m] for m in ('ttc', 'headway', 'jerk')}
P['TD3_67'] = {m: A[f'TD3_67|{m}'] for m in ('ttc', 'headway', 'jerk')}
col = {'Human (NGSIM)': '#111111', 'ACC': '#2563eb', 'BCC': '#16a34a', 'ACC+BCC': '#9333ea', 'TD3_57': '#dc2626', 'TD3_67': '#f59e0b'}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for k, d in P.items():
    lw = 2.8 if k.startswith('Human') else 1.6; ls = '--' if k == 'ACC+BCC' else '-'
    for i, (m, lim) in enumerate([('ttc', (0, 50)), ('headway', (0, 6)), ('jerk', (0, 6))]):
        x = np.sort(d[m]); y = np.arange(1, len(x) + 1) / len(x)
        ax[i].plot(x, y, color=col[k], lw=lw, ls=ls, label=k); ax[i].set_xlim(*lim)
ax[0].set_xlabel('TTC (s)'); ax[1].set_xlabel('Time headway (s)'); ax[2].set_xlabel('|Jerk| (m/s$^3$)')
ax[0].set_ylabel('Cumulative probability')
for a_, t in zip(ax, ['(a) Safety: TTC (0-50 s)', '(b) Efficiency: time headway', '(c) Comfort: jerk']):
    a_.set_title(t, fontsize=11); a_.grid(alpha=.3)
ax[2].legend(loc='lower right', fontsize=9)
fig.suptitle('Zhu et al. (2020) evaluation, their NGSIM I-80 test set (403 events), all controllers on the current code', fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(H, 'ngsim_cdfs_current_code.png'), dpi=160)
