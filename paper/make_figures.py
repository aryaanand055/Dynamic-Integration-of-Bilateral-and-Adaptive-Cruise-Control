"""
Figures and table numbers for the fixed-weight bilateral MPC paper (paper/main.tex).

Inputs (all in the repo):
  evaluation/blend_results/results_mpcf_sweep.json   fixed-weight sweep (BCC, MPC, MPCF:0.05 ... MPCF:2)
  evaluation/blend_results/results_mpc_fixed.json    ACC, SAE rule (same scenarios)
  evaluation/blend_results/results_{A3,B2,B3}.json       learned controllers, 5 seeds each
  evaluation/blend_results/results_mpcf_qr.json      bilateral term without rear-speed matching (q_r = 0, 1)
  analysis/mpc_string_stability.py                    linear platoon analysis

    python paper/make_figures.py      # writes paper/figs/*.pdf and paper/numbers.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.blend_eval import summarize  # noqa: E402
from analysis.mpc_string_stability import amplification, platoon_matrices, DT  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / 'paper' / 'figs'
FIG.mkdir(parents=True, exist_ok=True)
R = ROOT / 'evaluation' / 'blend_results'
STRESS = {'rear_slowdown', 'rear_stop', 'tailgater', 'rear_sensor', 'cut_in'}
C1, C2, C3, C4, GRAY, INK = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#8a8a8a', '#191919'
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': '#666666',
                     'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'legend.frameon': False, 'lines.linewidth': 1.5})
QR0 = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
BETAS = [0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]


def suites(d):
    sc = d['scenarios']
    return {'stress': [s for s in sc if s['family'] in STRESS],
            'heldout': [s for s in sc if s['family'] not in STRESS | {'internal_stop'}]}


def summ(path, ctrls=None):
    d = json.load(open(path))
    return {k: summarize(d['results'], ctrls or d['ctrls'], v) for k, v in suites(d).items()}, d


def learned(path):
    d = json.load(open(path))
    out = {}
    for k, ss in suites(d).items():
        S = summarize(d['results'], d['ctrls'], ss)
        runs = [v for c, v in S.items() if c.endswith('.zip')]
        out[k] = {m: (float(np.mean([r[m] for r in runs])), float(np.std([r[m] for r in runs])))
                  for m in ('energy_vs_BCC', 'median_speed_amp', 'mean_abs_jerk', 'speed_vs_BCC',
                            'cutin_exposure_pct', 'mean_excess_gap_m')}
        out[k]['coll_per_seed'] = [r['scen_with_collision'] for r in runs]
    return out


def main():
    sw, dsw = summ(R / 'results_mpcf_sweep.json')
    base, _ = summ(R / 'results_mpc_fixed.json', ['BCC', 'ACC', 'SAE', 'MPC'])
    numbers = {'sweep': sw, 'baselines': base}
    lrn = {t: learned(R / f'results_{t}.json') for t in ('A3', 'B2', 'B3')}
    numbers['learned'] = lrn
    qr = summ(R / 'results_mpcf_qr.json')[0] if (R / 'results_mpcf_qr.json').exists() else None
    numbers['qr'] = qr

    # ---- Fig. 2: energy vs amplification frontier, both suites
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6))
    for ax, k, title in zip(axs, ('stress', 'heldout'), ('Stress suite (25 scen.)', 'Held-out suite (30 scen.)')):
        xs = [sw[k]['MPC']['median_speed_amp']] + [sw[k][f'MPCF:{b:g}']['median_speed_amp'] for b in BETAS]
        ys = [sw[k]['MPC']['energy_vs_BCC']] + [sw[k][f'MPCF:{b:g}']['energy_vs_BCC'] for b in BETAS]
        ax.plot(xs, ys, color=C1, marker='o', ms=4, label=r'MPC, fixed $\beta$', zorder=3)
        for b, x, y in zip([0] + BETAS, xs, ys):
            if b in ((0, 0.5, 1.0, 2.0) if k == 'stress' else (0, 0.1, 0.25, 0.5, 1.0, 2.0)):
                ax.annotate(rf'$\beta$={b:g}', (x, y), textcoords='offset points', xytext=(4, 3), fontsize=6.5,
                            color='#444444')
        if qr is not None:
            bq = [b for b in QR0 if f'MPCF:{b:g}:q_r=0' in qr[k]]
            ax.plot([sw[k]['MPC']['median_speed_amp']] + [qr[k][f'MPCF:{b:g}:q_r=0']['median_speed_amp'] for b in bq],
                    [sw[k]['MPC']['energy_vs_BCC']] + [qr[k][f'MPCF:{b:g}:q_r=0']['energy_vs_BCC'] for b in bq],
                    color=C3, ls='--', marker='o', mfc='white', ms=4, label=r'MPC, fixed $\beta$, gap balance only ($q_r=0$)', zorder=3)
            for b in (1.0, 4.0):
                c = f'MPCF:{b:g}:q_r=0'
                ax.annotate(rf'$\beta$={b:g}', (qr[k][c]['median_speed_amp'], qr[k][c]['energy_vs_BCC']),
                            textcoords='offset points', xytext=((-8, -12) if k == 'stress' else (6, -3)), fontsize=6.5, color='#0b7a62')
        for t, col, mk, lab in (('A3', C2, 's', r'learned $\beta$ (A3)'), ('B2', C4, 'D', 'learned residual (B2)'), ('B3', '#d28e05', 'P', 'gated residual (B3)')):
            e, a = lrn[t][k]['energy_vs_BCC'], lrn[t][k]['median_speed_amp']
            ax.errorbar(a[0], e[0], xerr=a[1], yerr=e[1], color=col, marker=mk, ms=5, lw=1, capsize=2,
                        label=lab + ', 5 seeds', zorder=4)
        for c, mk in (('BCC', 'v'), ('SAE', '^')):
            s = base[k][c]
            if s['median_speed_amp'] < 2.0 and s['energy_vs_BCC'] < 1.4:
                ax.plot(s['median_speed_amp'], s['energy_vs_BCC'], marker=mk, color=GRAY, ms=5, ls='none')
                ax.annotate(c if c == 'BCC' else 'SAE rule', (s['median_speed_amp'], s['energy_vs_BCC']),
                            textcoords='offset points', xytext=(4, -8), fontsize=6.5, color='#444444')
        ax.axvline(1.0, color=INK, lw=0.6, ls='--')
        ax.set_xlabel('median speed-std amplification (lower = better)')
        ax.set_title(title, fontsize=8)
    axs[0].set_ylabel('energy / BCC (lower = better)')
    axs[0].legend(fontsize=6.5, loc='upper right')
    fig.tight_layout()
    fig.savefig(FIG / 'frontier.pdf')
    fig.savefig(FIG / 'frontier.png', dpi=200)
    plt.close(fig)

    # ---- Fig. 3: linear L2 gain vs beta for platoon lengths, and frequency response
    lin = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    bgrid = [0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]
    W = np.linspace(1e-3, np.pi / DT * 0.999, 800)
    for n, col in zip((5, 10, 15, 30), ('#9dc8f7', '#519ced', C1, '#0f4a96')):
        g = [amplification(b, n=n, w=W)[0] for b in bgrid]
        lin[str(n)] = dict(zip(map(str, bgrid), g))
        axs[0].plot(bgrid, g, color=col, marker='o', ms=3, label=f'n = {n}')
    axs[0].axhline(1.0, color=INK, lw=0.6, ls='--')
    axs[0].set_xlabel(r'bilateral weight $\beta$')
    axs[0].set_ylabel(r'$\gamma(\beta,n)=\max_i\,\|V_i/V_0\|_\infty$')
    axs[0].legend(fontsize=6.5)
    periods = np.logspace(np.log10(2.5), np.log10(120), 300)
    freq = {}
    for b, col in zip((0.0, 0.25, 1.0), (GRAY, C1, C2)):
        A, B, iv = platoon_matrices(b, 15)
        I = np.eye(len(A))
        mags = []
        for T in periods:
            z = np.exp(1j * 2 * np.pi / T * DT)
            X = np.linalg.solve(z * I - A, B)
            mags.append(float(np.max(np.abs(X[iv[1:]] / X[iv[0]]))))
        freq[str(b)] = {'period_s': periods.tolist(), 'gain': mags}
        axs[1].plot(periods, mags, color=col, label=rf'$\beta$ = {b:g}')
    # simulation points: H03 (7 s wave) and H04 (32 s wave), 15 cars
    res = dsw['results']
    for sid, T in (('H03_fast_wave_7s', 7.0), ('H04_slow_large_wave', 32.0)):
        for b, col in ((0.0, GRAY), (0.25, C1), (1.0, C2)):
            c = 'MPC' if b == 0 else f'MPCF:{b:g}'
            axs[1].plot(T, res[sid][c]['speed_std_amp_max'], marker='x', color=col, ms=6, mew=1.5, ls='none')
    axs[1].plot([], [], marker='x', color=INK, ls='none', label='simulation (H03, H04)')
    axs[1].set_xscale('log')
    axs[1].axhline(1.0, color=INK, lw=0.6, ls='--')
    axs[1].set_xlabel('lead oscillation period (s)')
    axs[1].set_ylabel(r'$\max_i |V_i/V_0|$, n = 15')
    axs[1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / 'string_stability.pdf')
    fig.savefig(FIG / 'string_stability.png', dpi=200)
    plt.close(fig)
    numbers['linear_gain'] = lin

    # amplification by platoon length in the random OU scenarios (simulation)
    by = {}
    for s in dsw['scenarios']:
        if s['family'] == 'random OU':
            by.setdefault(s['car_number'], []).append(s['id'])
    numbers['ou_amp_by_length'] = {str(n): {c: float(np.median([res[i][c]['speed_std_amp_max'] for i in ids]))
                                            for c in ['MPC'] + [f'MPCF:{b:g}' for b in BETAS]}
                                   for n, ids in sorted(by.items())}
    (ROOT / 'paper' / 'numbers.json').write_text(json.dumps(numbers, indent=1, default=float))
    print('wrote', FIG, 'and paper/numbers.json')


if __name__ == '__main__':
    main()
