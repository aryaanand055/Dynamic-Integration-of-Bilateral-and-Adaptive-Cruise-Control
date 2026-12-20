"""
mpc_follower.py: linear model-predictive car-following controllers.

MPCFollower (baseline 'MPC') - decentralised ACC-MPC on the front car only, and its bilateral
extension (iF > 0) used by the learned controllers:

    state  x = [e, dv, a, v, gr, dvr]
           e  = s - (d0 + h v)    front gap error        dv  = v_front - v
           gr = rear gap           dvr = v_rear - v      a   = ego acceleration
    model  e'  = e + dv dt - h a dt     dv'  = dv - a dt    (front car at constant speed)
           a'  = (1 - alpha) a + alpha u                    (simulator's 0.40/0.60 command filter)
           v'  = v + a dt
           gr' = gr - dvr dt            dvr' = dvr - a dt   (rear car at constant speed)
    cost   sum_k  q_e e^2 + q_v dv^2 + r_u u^2 + r_d (du)^2 + rho slack^2
                  + iF [ q_b (s_k - gr_k)^2 + q_r dvr_k^2 ]     <- bilateral (BCC) term, weight iF
    s.t.   min_a <= u_k <= max_a,   s_k >= s_min - slack_k,  slack_k >= 0

iF = 0 is exactly the front-only ACC-MPC baseline. The bilateral term is the MPC analogue of the
BCC law: balance the front and rear gaps and match the rear car's speed.

Residual mode (correction delta, m/s^2): a second QP with the extra cost w_c (u_0 - (u_nom + delta))^2,
where u_nom is the first input of the nominal plan. The gap constraint stays in the QP, so the
learned correction cannot push the plan through the minimum-gap constraint (a predictive safety
filter, no hand-built supervisor). The command goes through the same actuator model as every
other controller.
Solved with OSQP in condensed form.
"""
import numpy as np
import scipy.sparse as sp

try:
    import osqp
except ImportError:  # pragma: no cover
    osqp = None

# front-only weights chosen by scripts/tune_mpc.py on training-distribution scenarios (candidate "vel")
DEFAULT_MPC = dict(N=30, q_e=0.5, q_v=4.0, r_u=0.5, r_d=4.0, rho=1e4, s_min_extra=1.0, alpha=0.4,
                   q_b=0.5, q_r=4.0, w_c=50.0,
                   rear_constraint=False, rho_r=1e3, sr_min_extra=1.0,
                   rear_gate_dv=0.5, rear_gate_ttc=4.0)
# rear_constraint (A2): soft constraint gr_k >= min_gap + sr_min_extra - slack_r on the predicted rear gap
# (rear car at constant speed), with a smaller penalty rho_r than the front constraint, so the front gap
# keeps priority. Off for the front-only MPC baseline, whose QP is then unchanged.
# Gate (A3): the rear constraint is active only while the rear car closes in (v_rear - v > rear_gate_dv)
# with rear TTC < rear_gate_ttc. Without it, the constraint pushed cars forward in standstill queues
# (rear gap = min gap) and caused front collisions.


class MPCFollower:
    def __init__(self, dt, d0, h, min_a, max_a, min_gap, **kw):
        if osqp is None:
            raise ImportError('pip install osqp')
        p = dict(DEFAULT_MPC)
        p.update(kw)
        self.p = p
        self.dt, self.d0, self.h = dt, d0, h
        self.min_a, self.max_a = min_a, max_a
        self.s_min = min_gap + p['s_min_extra']
        self.sr_min = min_gap + p['sr_min_extra']
        self.rc = bool(p['rear_constraint'])
        N, al = int(p['N']), p['alpha']
        self.N = N
        A = np.array([[1, dt, -h * dt, 0, 0, 0],
                      [0, 1, -dt, 0, 0, 0],
                      [0, 0, 1 - al, 0, 0, 0],
                      [0, 0, dt, 1, 0, 0],
                      [0, 0, 0, 0, 1, -dt],
                      [0, 0, -dt, 0, 0, 1]], dtype=float)
        B = np.array([0, 0, al, 0, 0, 0], dtype=float)
        nx = 6
        self.Phi = np.zeros((N, nx, nx))
        self.Gam = np.zeros((N, nx, N))
        Ak = np.eye(nx)
        Apow = [np.eye(nx)]
        for _ in range(N):
            Apow.append(A @ Apow[-1])
        for k in range(N):
            Ak = A @ Ak
            self.Phi[k] = Ak
            for j in range(k + 1):
                self.Gam[k, :, j] = Apow[k - j] @ B
        Ge, Gv = self.Gam[:, 0, :], self.Gam[:, 1, :]
        Gs = self.Gam[:, 0, :] + h * self.Gam[:, 3, :]          # front gap s_k
        Gb = Gs - self.Gam[:, 4, :]                              # balance s_k - gr_k
        Gr = self.Gam[:, 5, :]                                   # dvr_k
        self.Ge, self.Gv, self.Gs, self.Gb, self.Gr = Ge, Gv, Gs, Gb, Gr
        self.D = np.eye(N) - np.eye(N, k=-1)
        Pu0 = 2 * (p['q_e'] * Ge.T @ Ge + p['q_v'] * Gv.T @ Gv + p['r_u'] * np.eye(N) + p['r_d'] * self.D.T @ self.D)
        Pu1 = 2 * (p['q_b'] * Gb.T @ Gb + p['q_r'] * Gr.T @ Gr)
        nv = 3 * N if self.rc else 2 * N          # u, front slack[, rear slack]
        nc = 5 * N if self.rc else 3 * N
        self.nv, self.nc = nv, nc
        self.P0 = np.zeros((nv, nv)); self.P0[:N, :N] = Pu0; self.P0[N:2 * N, N:2 * N] = 2 * p['rho'] * np.eye(N)
        if self.rc:
            self.P0[2 * N:, 2 * N:] = 2 * p['rho_r'] * np.eye(N)
        self.P1 = np.zeros((nv, nv)); self.P1[:N, :N] = Pu1
        self.Pc = np.zeros((nv, nv)); self.Pc[0, 0] = 2 * p['w_c']
        mask = sp.csc_matrix(np.triu(np.ones((nv, nv))))
        mask.sort_indices()
        self._rows = mask.indices
        self._cols = np.repeat(np.arange(nv), np.diff(mask.indptr))
        self._mask = mask
        Acon = np.zeros((nc, nv))
        Acon[:N, :N] = np.eye(N)
        Acon[N:2 * N, :N] = Gs
        Acon[N:2 * N, N:2 * N] = np.eye(N)
        Acon[2 * N:3 * N, N:2 * N] = np.eye(N)
        if self.rc:
            self.Ggr = self.Gam[:, 4, :]
            Acon[3 * N:4 * N, :N] = self.Ggr
            Acon[3 * N:4 * N, 2 * N:] = np.eye(N)
            Acon[4 * N:, 2 * N:] = np.eye(N)
        self.solver = osqp.OSQP()
        P = mask.copy(); P.data = self.P0[self._rows, self._cols]
        self.solver.setup(P=P, q=np.zeros(nv), A=sp.csc_matrix(Acon), l=np.zeros(nc), u=np.zeros(nc),
                          verbose=False, warm_start=True, eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polish=False)
        self._Pkey = (0.0, False)

    def _set_P(self, iF, resid):
        key = (round(iF, 4), resid)
        if key != self._Pkey:
            M = self.P0 + iF * self.P1 + (self.Pc if resid else 0.0)
            self.solver.update(Px=M[self._rows, self._cols])
            self._Pkey = key

    def command(self, gap, v, v_front, a, u_prev, rear_gap=None, v_rear=None, iF=0.0, delta=None):
        """First optimal input. iF weights the bilateral term (needs rear_gap, v_rear).
        delta (m/s^2): learned correction applied through the second, constrained QP."""
        N, p = self.N, self.p
        has_rear = rear_gap is not None and v_rear is not None
        if not has_rear:
            iF, rear_gap, v_rear = 0.0, 50.0, v
        x0 = np.array([gap - (self.d0 + self.h * v), v_front - v, a, v, rear_gap, v_rear - v])
        fe = self.Phi[:, 0, :] @ x0
        fv = self.Phi[:, 1, :] @ x0
        fs = fe + self.h * (self.Phi[:, 3, :] @ x0) + self.d0
        fb = fs - self.Phi[:, 4, :] @ x0
        fr = self.Phi[:, 5, :] @ x0
        dp = np.zeros(N); dp[0] = u_prev
        qu = 2 * (p['q_e'] * self.Ge.T @ fe + p['q_v'] * self.Gv.T @ fv - p['r_d'] * self.D.T @ dp
                  + iF * (p['q_b'] * self.Gb.T @ fb + p['q_r'] * self.Gr.T @ fr))
        q = np.concatenate([qu, np.zeros(self.nv - N)])
        l = np.concatenate([np.full(N, self.min_a), self.s_min - fs, np.zeros(N)])
        u = np.concatenate([np.full(N, self.max_a), np.full(N, 1e9), np.full(N, 1e9)])
        if self.rc:
            fgr = self.Phi[:, 4, :] @ x0
            closing = v_rear - v
            active = has_rear and closing > p['rear_gate_dv'] and rear_gap / closing < p['rear_gate_ttc']
            lr = (self.sr_min - fgr) if active else np.full(N, -1e9)
            l = np.concatenate([l, lr, np.zeros(N)])
            u = np.concatenate([u, np.full(N, 1e9), np.full(N, 1e9)])
        self._set_P(iF, False)
        self.solver.update(q=q, l=l, u=u)
        res = self.solver.solve()
        if res.x is None or not np.isfinite(res.x[0]):
            return self.min_a if gap < self.s_min else 0.0
        u_nom = float(np.clip(res.x[0], self.min_a, self.max_a))
        self.last_nominal = u_nom
        if delta is None:
            return u_nom
        target = float(np.clip(u_nom + delta, self.min_a, self.max_a))
        q2 = q.copy(); q2[0] -= 2 * p['w_c'] * target
        self._set_P(iF, True)
        self.solver.update(q=q2)
        res2 = self.solver.solve()
        if res2.x is None or not np.isfinite(res2.x[0]):
            return u_nom
        return float(np.clip(res2.x[0], self.min_a, self.max_a))
