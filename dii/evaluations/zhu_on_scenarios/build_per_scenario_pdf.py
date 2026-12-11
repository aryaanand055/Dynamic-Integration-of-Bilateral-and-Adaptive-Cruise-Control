"""Builds Zhu_measures_per_scenario.pdf / .csv: per-scenario Zhu measures on the 11 repo scenarios,
then (at the end) the same measures on NGSIM I-80 as in Zhu et al. (2020)."""
import json, math, csv, os
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, KeepTogether, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
H_ = os.path.dirname(os.path.abspath(__file__)); NGD = os.path.join(H_, '..', 'td3_67_ngsim')
d = json.load(open(os.path.join(H_, 'zhu_measures_on_repo_scenarios.json')))
N = ['IDM_default', 'ACC', 'BCC', 'ACC+BCC', 'TD3_57', 'TD3_67']; HD = ['IDM human', 'ACC', 'BCC', 'ACC+BCC', 'TD3_57', 'TD3_67']
names = {'steady_cruise_15': '1. Steady cruise (15 cars)', 'urban_stop_and_go': '2. Urban stop-and-go', 'full_stop_standstill_hold': '3. Platoon full stop & hold', 'lead_emergency_braking': '4. Lead emergency braking (-4.5 m/s²)', 'sinusoidal_string_stability': '5. Sinusoidal wave', 'three_car_trailing_halt': '6. 3-car: trailing car brakes to halt', 'three_car_lead_stop': '7. 3-car: lead emergency stop', 'aggressive_rear_tailgater': '8. Aggressive rear tailgater', 'internal_car3_emergency_brake': '9. Car #3 emergency brake', 'mixed_heterogeneous_traffic': '10. Mixed traffic (50% human IDM)', 'highway_empirical_highd': '11. highD real highway trace'}
def f(v, k):
    if v is None or v == '' or (isinstance(v, float) and math.isnan(v)): return 'N/A'
    return f'{v*100:.1f}%' if k == 'pct' else (str(v) if k == 'int' else f'{v:.2f}')
ROWS = [('Events (followers)', 'events', 'int'), ('Events with TTC < 5 s', 'events_min_ttc_below_5s', 'pct'), ('Mean time headway (s)', 'headway_mean', '2'), ('Mean |jerk| (m/s³)', 'jerk_mean_abs', '2'), ('Collisions (gap < 0)', 'collisions', 'int'), ('Near-crashes (gap < 0.5 m)', 'near_crash_0.5m', 'int'), ('Spacing RMSPE vs IDM human', 'rmspe_spacing_vs_idm_human', 'pct'), ('Speed RMSPE vs IDM human', 'rmspe_speed_vs_idm_human', 'pct'), ('KS to IDM human (mean)', 'ks_mean_vs_idm_human', '2'), ('KS to NGSIM humans (mean)', 'ks_mean_vs_ngsim_human', '2')]
T = ParagraphStyle('t', fontName='Times-Bold', fontSize=16, spaceAfter=4); P = ParagraphStyle('n', fontName='Times-Roman', fontSize=9.5, leading=12)
Hs = ParagraphStyle('h', fontName='Times-Bold', fontSize=11.5, spaceBefore=8, spaceAfter=3)
def style(t):
    t.setStyle(TableStyle([('FONT', (0, 0), (-1, -1), 'Times-Roman', 9), ('FONT', (0, 0), (-1, 0), 'Times-Bold', 9), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0b1e3d')), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white), ('ALIGN', (1, 0), (-1, -1), 'CENTER'), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#ebeff4')]), ('BOTTOMPADDING', (0, 0), (-1, -1), 2), ('TOPPADDING', (0, 0), (-1, -1), 2)])); return t
def tbl(r):
    data = [['Measure'] + HD] + [[lab] + [('–' if (n == 'IDM_default' and 'idm_human' in key) else f(r[n].get(key), k)) for n in N] for lab, key, k in ROWS]
    return style(Table(data, colWidths=[6.2 * cm] + [3.0 * cm] * 6))
# NGSIM (slide 11 runs, all controllers on current code)
g67 = json.load(open(os.path.join(NGD, 'td3_67_ngsim_results.json'))); g57 = json.load(open(os.path.join(NGD, 'td3_57_ngsim_results.json')))
NGN = ['Human (NGSIM)', 'ACC', 'BCC', 'ACC+BCC', 'TD3_57', 'TD3_67']
def ng(split):
    c = dict(g67[split]['controllers']); c['TD3_57'] = g57[split]; return c
NGROWS = [('Events with TTC < 5 s', 'events_min_ttc_below_5s', 'pct'), ('Mean time headway (s)', 'headway_mean', '2'), ('Mean |jerk| (m/s³)', 'jerk_mean_abs', '2'), ('Collisions (gap < 0)', 'collisions', 'int'), ('Near-crashes (gap < 0.5 m)', 'near_crash_0.5m', 'int'), ('Spacing RMSPE vs the human', 'rmspe_spacing_mean', 'pct'), ('Speed RMSPE vs the human', 'rmspe_speed_mean', 'pct'), ('KS to humans (mean) [Rock 2023]', 'ks_mean', '2')]
def ngtbl(c):
    data = [['Measure'] + NGN] + [[lab] + [('–' if (n.startswith('Human') and key.startswith(('rmspe', 'ks'))) else f(c[n].get(key), k)) for n in NGN] for lab, key, k in NGROWS]
    return style(Table(data, colWidths=[6.2 * cm] + [3.0 * cm] * 6))
paper = style(Table([['Zhu et al. (2020), as reported', 'Human (NGSIM)', 'DDPG (their RL)', 'MPC-ACC'], ['Mean time headway (s)', '1.61', '1.24', '1.23'], ['Mean |jerk| (m/s³)', '1.73', '0.63', '0.70']], colWidths=[6.2 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm]))
st = [Paragraph('Zhu et al. (2020) measures on the 11 repo scenarios, per scenario', T),
      Paragraph('Repo commit 5fa0785, run 22 Nov 2026 with evaluation/driver_intuitiveness.simulate_benchmark_scenario. Each evaluated follower car in a scenario is one event. TTC = -gap/Δv (closing only, ≤ 50 s), headway = gap/v, jerk = |Δa|/0.1 s, collision = gap < 0, near-crash = gap < 0.5 m (Zhu 2020); RMSPE as Zhu, Wang & Wang (2018) Eqs. 5-6; KS = mean two-sample KS distance over TTC, headway and jerk (Rock et al. 2023). Human reference: the repo default IDM human model (s0 = 2 m, T = 1.5 s) on the same scenario; second KS row against the real NGSIM drivers. N/A = no closing moments, so no TTC values. In scenario 9 the repo IDM city overrides the scripted braking car, so the IDM human column there is not comparable. TD3_57 = be303cf checkpoint run on current code; TD3_67 = current repo model with the hybrid layer. The NGSIM results, as in the paper, are at the end.', P),
      Paragraph('All 11 scenarios pooled', Hs), tbl(d['all'])]
for s, r in d['per_scenario'].items(): st.append(KeepTogether([Paragraph(names.get(s, s), Hs), tbl(r)]))
st += [PageBreak(), Paragraph('NGSIM I-80 real human drivers, as in Zhu et al. (2020)', T),
       Paragraph('Zhu et al. (2020) NGSIM I-80 car-following events (10 Hz, reconstructed by Montanino & Punzo 2015). The lead car replays its recorded speed; each controller replaces the human follower from the recorded starting gap and speed (Zhu 2020, Sec. 5.2). Human = the recorded driver. All controllers on current repo code, run 22 Nov 2026 (same runs as slide 11). Our human values reproduce the paper (headway 1.62 vs 1.61 s; jerk 1.73 vs 1.73 m/s³).', P),
       KeepTogether([Paragraph('403 test events (the paper\'s test set)', Hs), ngtbl(ng('test_403'))]),
       KeepTogether([Paragraph('All 1,341 events', Hs), ngtbl(ng('all_1341'))]),
       KeepTogether([Paragraph('Values reported in Zhu et al. (2020) for comparison', Hs), paper]),
       Paragraph('Zhu, M., Wang, Y., Pu, Z., Hu, J., Wang, X., Ke, R. (2020). Safe, efficient, and comfortable velocity control based on reinforcement learning for autonomous driving. Transportation Research Part C 117, 102662. · Zhu, M., Wang, X., Wang, Y. (2018). Human-like autonomous car-following model with deep reinforcement learning. TR-C 97, 348-368. · Rock, T. et al. (2023). Objectively scoring the human-likeness of artificial driver models. Applied Sciences 13, 10218.', P)]
SimpleDocTemplate(os.path.join(H_, 'Zhu_measures_per_scenario.pdf'), pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm).build(st)
with open(os.path.join(H_, 'zhu_measures_per_scenario.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['dataset', 'scenario', 'controller'] + [k for _, k, _ in ROWS] + ['rmspe_spacing_vs_recorded_human', 'rmspe_speed_vs_recorded_human', 'ks_mean_vs_recorded_human'])
    for s, r in list(d['per_scenario'].items()) + [('ALL', d['all'])]:
        for n in N: w.writerow(['repo_scenarios', s, n] + [r[n].get(k, '') for _, k, _ in ROWS] + ['', '', ''])
    for split in ('test_403', 'all_1341'):
        c = ng(split)
        for n in NGN:
            x = c[n]; w.writerow(['NGSIM_I80', split, n, '', x['events_min_ttc_below_5s'], x['headway_mean'], x['jerk_mean_abs'], x['collisions'], x['near_crash_0.5m'], '', '', '', x.get('ks_mean_vs_ngsim_human', ''), x.get('rmspe_spacing_mean', ''), x.get('rmspe_speed_mean', ''), x.get('ks_mean', '')])
print('ok')
