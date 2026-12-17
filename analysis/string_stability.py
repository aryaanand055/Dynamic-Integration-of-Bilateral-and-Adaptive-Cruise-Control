"""
Linear string-stability analysis of the blended ACC/BCC law for a FIXED integration factor
beta = iF in [0, 1].

Linearised around uniform cruise, car i (i = 1..N-1, car 0 = lead, car N-1 = trailing car in ACC):

    a_i = kd (s_i - Tr v_i) + kv (v_{i-1} - v_i) + beta [ kd (Tr v_i - s_{i+1}) + kv (v_{i+1} - v_i) ]
    s_i  = x_{i-1} - x_i  (perturbation of the gap; constants cancel)
    actuator: a_i -> first-order lag 1/(tau s + 1), tau = 0.15 s (City's 0.40/0.60 filter at dt = 0.1 s)

For beta = 0 (ACC) the predecessor transfer function is G(s) = (kv s + kd) / (tau s^3 + s^2 + (kv + kd Tr) s + kd).
With tau = 0, |G(jw)| <= 1 for all w  <=>  (kv + kd Tr)^2 - kv^2 - 2 kd >= 0.

For beta > 0 the coupling is bidirectional, so there is no single predecessor transfer function.
We compute, for a finite platoon, the transfer from the lead speed V_0 to every follower speed V_i,
and report the L2 (H-infinity) amplification  max_i sup_w |V_i(jw) / V_0(jw)|.  A value <= 1 means
no follower's speed oscillation exceeds the leader's at any frequency (L2 string stability for
that platoon length, in the sense of Ploeg et al. 2014).

    python analysis/string_stability.py            # tables to stdout, JSON + PNG to analysis/
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
KD, KV, TR, TAU = 0.9, 0.5, 0.8, 0.15
W = np.logspace(-3, 1.3, 1500)


def acc_condition(kd=KD, kv=KV, tr=TR):
    return (kv + kd * tr) ** 2 - kv ** 2 - 2 * kd


def amplification(beta, n=15, kd=KD, kv=KV, tr=TR, tau=TAU, w=W):
    """max over followers and frequencies of |V_i / V_0| for a platoon of n cars (1 lead + n-1 followers)."""
    m = n - 1   # followers 1..m; follower m is the trailing car (ACC, beta = 0)
    worst, per_car = 0.0, np.zeros(m)
    for wk in w:
        s = 1j * wk
        lag = 1.0 / (tau * s + 1.0)
        # unknowns X_1..X_m (positions); V = s X.  Equation per follower i:
        # s^2 X_i = lag * [ kd (X_{i-1} - X_i - Tr s X_i) + kv s (X_{i-1} - X_i)
        #                   + b_i ( kd (Tr s X_i - (X_i - X_{i+1})) + kv s (X_{i+1} - X_i) ) ]
        A = np.zeros((m, m), dtype=complex)
        rhs = np.zeros(m, dtype=complex)
        for i in range(m):
            b = beta if i < m - 1 else 0.0
            A[i, i] = s ** 2 - lag * (-kd - kd * tr * s - kv * s + b * (kd * tr * s - kd - kv * s))
            if i > 0:
                A[i, i - 1] = -lag * (kd + kv * s)
            else:
                rhs[i] = lag * (kd + kv * s)          # X_0 = 1 (lead input)
            if i < m - 1:
                A[i, i + 1] = -lag * b * (kd + kv * s)
        X = np.linalg.solve(A, rhs)
        mag = np.abs(X)        # |V_i/V_0| = |s X_i / s X_0| = |X_i|
        per_car = np.maximum(per_car, mag)
        worst = max(worst, float(mag.max()))
    return worst, per_car


def main():
    betas = np.round(np.linspace(0, 1, 11), 2)
    res = {'params': dict(kd=KD, kv=KV, Tr=TR, tau=TAU),
           'acc_condition_tau0': acc_condition(), 'grid': {}}
    print(f'ACC (beta=0) analytic condition (tau=0): (kv+kd Tr)^2 - kv^2 - 2kd = {acc_condition():.3f}'
          f" -> {'string stable' if acc_condition() >= 0 else 'NOT string stable'}")
    for n in (5, 10, 15, 30):
        row = {}
        for b in betas:
            amp, _ = amplification(float(b), n=n)
            row[str(b)] = amp
        res['grid'][str(n)] = row
        print(f'n={n:2d} ' + ' '.join(f'b={b:.1f}:{row[str(b)]:.2f}' for b in betas))
    # sensitivity: reaction time
    res['tr_sweep'] = {}
    for tr in (0.6, 0.8, 1.0, 1.2, 1.5):
        res['tr_sweep'][str(tr)] = {str(b): amplification(float(b), n=15, tr=tr)[0] for b in (0.0, 0.5, 1.0)}
        print(f'Tr={tr}: ' + ', '.join(f'b={b}: {v:.2f}' for b, v in res['tr_sweep'][str(tr)].items()))
    (OUT / 'string_stability.json').write_text(json.dumps(res, indent=1))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for n, row in res['grid'].items():
            ax.plot([float(b) for b in row], list(row.values()), marker='o', label=f'{n} cars')
        ax.axhline(1.0, color='k', lw=0.8, ls='--')
        ax.set_xlabel('integration factor iF (fixed)')
        ax.set_ylabel('max |V_i / V_0| over followers and frequency')
        ax.set_title(f'Linear L2 string stability, kd={KD}, kv={KV}, Tr={TR} s, tau={TAU} s')
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / 'string_stability.png', dpi=150)
    except Exception as e:  # plotting is optional
        print('plot skipped:', e, file=sys.stderr)


if __name__ == '__main__':
    main()
