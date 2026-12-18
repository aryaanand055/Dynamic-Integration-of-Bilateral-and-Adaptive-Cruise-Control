"""
mpc_follower.py: a linear model-predictive car-following controller (ACC-MPC), used as a baseline.

Formulation (decentralised, one QP per car per step, front car only, as in standard ACC-MPC):

    state  x = [e, dv, a, v]   e = s - (d0 + h v) gap error, dv = v_front - v, a = ego acceleration
    model  e'  = e + dv dt - h a dt
           dv' = dv - a dt                (front car predicted at constant speed)
           a'  = (1 - alpha) a + alpha u  (the simulator's 0.40/0.60 command filter, alpha = 0.4)
           v'  = v + a dt
    cost   sum_k  q_e e_k^2 + q_v dv_k^2 + r_u u_k^2 + r_d (u_k - u_{k-1})^2 + rho * slack_k^2
    s.t.   min_a <= u_k <= max_a
           s_k = e_k + d0 + h v_k >= s_min - slack_k,  slack_k >= 0   (soft minimum gap)
           v_k >= 0 (soft through the same slack is not needed: handled by the velocity floor)

The first input u_0 is applied through the same actuator model as every other controller
(BlendCity._actuate), so MPC gets no extra filtering or supervisor.
Solved with OSQP in condensed form; P is constant, only q and the bounds change per step.
"""
import numpy as np
import scipy.sparse as sp

try:
    import osqp
except ImportError:  # pragma: no cover
    osqp = None

# weights chosen by scripts/tune_mpc.py on training-distribution scenarios (candidate "vel")
DEFAULT_MPC = dict(N=30, q_e=0.5, q_v=4.0, r_u=0.5, r_d=4.0, rho=1e4, s_min_extra=1.0, alpha=0.4)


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
        N, al = p['N'], p['alpha']
        A = np.array([[1, dt, -h * dt, 0],
                      [0, 1, -dt, 0],
                      [0, 0, 1 - al, 0],
                      [0, 0, dt, 1]], dtype=float)
        B = np.array([0, 0, al, 0], dtype=float)
        # prediction matrices: x_k = Phi_k x0 + Gam_k u   (k = 1..N)
        self.Phi = np.zeros((N, 4, 4))
        self.Gam = np.zeros((N, 4, N))
        Ak = np.eye(4)
        for k in range(N):
            Ak = A @ Ak
            self.Phi[k] = Ak
            for j in range(k + 1):
                self.Gam[k, :, j] = np.linalg.matrix_power(A, k - j) @ B
        Ge = self.Gam[:, 0, :]
        Gv = self.Gam[:, 1, :]
        D = np.eye(N) - np.eye(N, k=-1)                       # u_k - u_{k-1}
        Pu = 2 * (p['q_e'] * Ge.T @ Ge + p['q_v'] * Gv.T @ Gv + p['r_u'] * np.eye(N) + p['r_d'] * D.T @ D)
        P = np.zeros((2 * N, 2 * N))
        P[:N, :N] = Pu
        P[N:, N:] = 2 * p['rho'] * np.eye(N)
        self.Ge, self.Gv, self.D = Ge, Gv, D
        # gap s_k = e_k + d0 + h v_k  ->  row = Gam_e + h Gam_v(speed)
        self.Gs = self.Gam[:, 0, :] + h * self.Gam[:, 3, :]
        Acon = np.zeros((3 * N, 2 * N))
        Acon[:N, :N] = np.eye(N)                  # input bounds
        Acon[N:2 * N, :N] = self.Gs               # gap + slack >= s_min
        Acon[N:2 * N, N:] = np.eye(N)
        Acon[2 * N:, N:] = np.eye(N)              # slack >= 0
        self.N = N
        self.solver = osqp.OSQP()
        self.solver.setup(P=sp.csc_matrix(np.triu(P)), q=np.zeros(2 * N), A=sp.csc_matrix(Acon),
                          l=np.zeros(3 * N), u=np.zeros(3 * N), verbose=False, warm_start=True,
                          eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polish=False)

    def command(self, gap, v, v_front, a, u_prev):
        N, p = self.N, self.p
        x0 = np.array([gap - (self.d0 + self.h * v), v_front - v, a, v])
        fe = self.Phi[:, 0, :] @ x0
        fv = self.Phi[:, 1, :] @ x0
        fs = self.Phi[:, 0, :] @ x0 + self.h * (self.Phi[:, 3, :] @ x0) + self.d0
        d0vec = np.zeros(N)
        d0vec[0] = u_prev
        qu = 2 * (p['q_e'] * self.Ge.T @ fe + p['q_v'] * self.Gv.T @ fv - p['r_d'] * self.D.T @ d0vec)
        q = np.concatenate([qu, np.zeros(N)])
        inf = 1e9
        l = np.concatenate([np.full(N, self.min_a), self.s_min - fs, np.zeros(N)])
        u = np.concatenate([np.full(N, self.max_a), np.full(N, inf), np.full(N, inf)])
        self.solver.update(q=q, l=l, u=u)
        res = self.solver.solve()
        if res.x is None or not np.all(np.isfinite(res.x[:1])):
            return self.min_a if gap < self.s_min else 0.0
        return float(np.clip(res.x[0], self.min_a, self.max_a))
