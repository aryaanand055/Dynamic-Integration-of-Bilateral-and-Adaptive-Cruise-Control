"""
mpc_string_stability.py: linear string-stability analysis of the bilateral MPC with a FIXED weight iF
(simulation/mpc_follower.py, controller MPC_FIXED / eval tag MPCF:x).

When no constraint is active, the condensed QP of MPCFollower has the closed-form solution
u* = -H(iF)^{-1} q(x0, u_prev), and q is affine in the measured state. So the first input is a linear
state feedback

    u_k = K(iF) [e, dv, a, v, gr, dvr]_k + K_u(iF) u_prev,k + const

which we read off the controller's own matrices (no re-derivation, so the analysis follows the code).

The platoon is linearised exactly as the simulator steps it (simulation/blend_city.py, car.py,
dt = 0.1 s, all cars decide from the same step-k state):

    a_{k+1} = 0.4 u_k + 0.6 a_k                  (command filter; jerk limit inactive)
    v_{k+1} = v_k + a_{k+1} dt
    x_{k+1} = x_k + v_k dt + 0.5 a_{k+1} dt^2

Followers 1..n-2 run the MPC; the trailing car n-1 runs City's ACC law (kd, kv, Tr), as in the
simulator. The lead's acceleration is the input. We report the L2 gain from lead speed to follower speed,

    gamma(iF, n) = max_i sup_w |V_i(e^{jw dt}) / V_0(e^{jw dt})|,

for a finite platoon (Ploeg et al., IEEE T-ITS 2014, L2 string stability; bidirectional coupling has
no single predecessor transfer function, so the whole-platoon gain is the meaningful quantity).

    python analysis/mpc_string_stability.py      # JSON + PNG to analysis/
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.config import DEFAULT_SIM_PARAMS as P  # noqa: E402
from simulation.mpc_follower import MPCFollower  # noqa: E402

OUT = Path(__file__).resolve().parent
DT, D0, H = P['dt'], P['min_dis'], P['reaction_time']
KD, KV = P['kd'], P['kv']
W = np.linspace(1e-3, np.pi / DT * 0.999, 2000)   # rad/s, up to Nyquist


def feedback_gain(iF, **mpc_kw):
    """(K, K_u): first MPC input = K @ [e, dv, a, v, gr, dvr] + K_u * u_prev + const (unconstrained)."""
    m = MPCFollower(DT, D0, H, P['min_a'], P['max_a'], P['min_gap'], **mpc_kw)
    p, N = m.p, m.N
    Hm = (m.P0 + iF * m.P1)[:N, :N]
    Hinv0 = np.linalg.solve(Hm, np.eye(N))[0]          # first row of H^{-1}

    def qu(x0, u_prev):
        fe = m.Phi[:, 0, :] @ x0
        fv = m.Phi[:, 1, :] @ x0
        fs = fe + m.h * (m.Phi[:, 3, :] @ x0)            # d0 is a constant offset, dropped
        fb = fs - m.Phi[:, 4, :] @ x0
        fr = m.Phi[:, 5, :] @ x0
        dp = np.zeros(N); dp[0] = u_prev
        return 2 * (p['q_e'] * m.Ge.T @ fe + p['q_v'] * m.Gv.T @ fv - p['r_d'] * m.D.T @ dp
                    + iF * (p['q_b'] * m.Gb.T @ fb + p['q_r'] * m.Gr.T @ fr))

    K = np.array([-Hinv0 @ qu(np.eye(6)[j], 0.0) for j in range(6)])
    Ku = -Hinv0 @ qu(np.zeros(6), 1.0)
    return K, Ku


def platoon_matrices(iF, n, **mpc_kw):
    """Discrete state space of the linearised platoon. State: lead [x, v], each follower [x, v, a];
    input: lead acceleration. Returns A, B and the indices of the velocity states."""
    K, Ku = feedback_gain(iF, **mpc_kw)
    m = n - 1                       # followers
    ns = 2 + 3 * m
    ix = [0] + [2 + 3 * i for i in range(m)]
    iv = [1] + [3 + 3 * i for i in range(m)]
    ia = [None] + [4 + 3 * i for i in range(m)]
    # u_i as a row over the state vector
    U = np.zeros((m, ns))
    for f in range(1, n):
        r = U[f - 1]
        xs, vs, as_ = ix[f], iv[f], ia[f]
        if f < n - 1:   # MPC follower
            e = np.zeros(ns); e[ix[f - 1]] += 1; e[xs] -= 1; e[vs] -= H      # s - h v (deviation)
            dv = np.zeros(ns); dv[iv[f - 1]] += 1; dv[vs] -= 1
            a = np.zeros(ns); a[as_] = 1
            v = np.zeros(ns); v[vs] = 1
            gr = np.zeros(ns); gr[xs] += 1; gr[ix[f + 1]] -= 1
            dvr = np.zeros(ns); dvr[iv[f + 1]] += 1; dvr[vs] -= 1
            r[:] = K[0] * e + K[1] * dv + K[2] * a + K[3] * v + K[4] * gr + K[5] * dvr + Ku * a  # u_prev = a
        else:           # trailing car: City's ACC law
            r[ix[f - 1]] += KD; r[xs] -= KD; r[vs] -= KD * H
            r[iv[f - 1]] += KV; r[vs] -= KV
    A = np.zeros((ns, ns)); B = np.zeros(ns)
    A[0, 0] = 1; A[0, 1] = DT; B[0] = 0.5 * DT ** 2
    A[1, 1] = 1; B[1] = DT
    for f in range(1, n):
        xs, vs, as_ = ix[f], iv[f], ia[f]
        arow = 0.6 * np.eye(ns)[as_] + 0.4 * U[f - 1]     # a_{k+1}
        A[as_] = arow
        A[vs] = np.eye(ns)[vs] + DT * arow
        A[xs] = np.eye(ns)[xs] + DT * np.eye(ns)[vs] + 0.5 * DT ** 2 * arow
    return A, B, iv


def amplification(iF, n=15, w=W, **mpc_kw):
    A, B, iv = platoon_matrices(iF, n, **mpc_kw)
    I = np.eye(A.shape[0])
    per_car = np.zeros(n - 1)
    for wk in w:
        z = np.exp(1j * wk * DT)
        X = np.linalg.solve(z * I - A, B)
        g = np.abs(X[iv[1:]] / X[iv[0]])
        per_car = np.maximum(per_car, g)
    rho = float(np.max(np.abs(np.linalg.eigvals(A)[np.abs(np.linalg.eigvals(A) - 1) > 1e-6]))) \
        if A.size else 0.0
    return float(per_car.max()), per_car, rho


def main():
    ifs = [0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]
    res = {'params': dict(dt=DT, d0=D0, h=H, kd=KD, kv=KV), 'gain': {}, 'grid': {}, 'per_car_n15': {},
           'spectral_radius_n15': {}}
    for iF in ifs:
        K, Ku = feedback_gain(iF)
        res['gain'][str(iF)] = dict(zip(['e', 'dv', 'a', 'v', 'gr', 'dvr', 'u_prev'], [*map(float, K), float(Ku)]))
    print('feedback gains (e, dv, a, v, gr, dvr, u_prev):')
    for k, g in res['gain'].items():
        print(f'  iF={k:5s} ' + ' '.join(f'{x:+.3f}' for x in g.values()))
    for n in (5, 10, 15, 30):
        row = {}
        for iF in ifs:
            g, pc, rho = amplification(iF, n)
            row[str(iF)] = g
            if n == 15:
                res['per_car_n15'][str(iF)] = pc.tolist()
                res['spectral_radius_n15'][str(iF)] = rho
        res['grid'][str(n)] = row
        print(f'n={n:2d} ' + ' '.join(f'{k}:{v:.3f}' for k, v in row.items()))
    # same platoon with every follower (including the tail) on MPC is not the simulator's setup;
    # report MPC-only followers separately by making the tail an MPC car with iF = 0
    (OUT / 'mpc_string_stability.json').write_text(json.dumps(res, indent=1))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for n, row in res['grid'].items():
            ax.plot([float(b) for b in row], list(row.values()), marker='o', ms=3, label=f'{n} cars')
        ax.axhline(1.0, color='k', lw=0.8, ls='--')
        ax.set_xlabel(r'bilateral weight $\beta$')
        ax.set_ylabel(r'$\gamma = \max_i \|V_i/V_0\|_\infty$')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / 'mpc_string_stability.png', dpi=200)
    except Exception as e:  # pragma: no cover
        print('plot skipped:', e, file=sys.stderr)


if __name__ == '__main__':
    main()
