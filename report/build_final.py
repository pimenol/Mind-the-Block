"""Build report/final.html and final_ru.html from results/final_step2.json
(the single frozen test run), results/final_compare.json (team comparison)
and results/e10_decayed_fill.json (dev reference). Every number is read from
the result files. Run: python report/build_final.py"""
import json
from pathlib import Path

import numpy as np

from charts import COL, NAME, OPACITY, SEEDS, dot_groups, f, fs, hbar_groups, line_chart, per_seed
from i18n_ru_final import tr

ROOT = Path(__file__).resolve().parent.parent
FINAL = json.loads((ROOT / 'results/final_step2.json').read_text())
RES = {o['seed']: o for o in FINAL['results']}
VER = FINAL['verdicts']
VS = {r['seed']: r for r in VER['per_seed']}
CMP = json.loads((ROOT / 'results/final_compare.json').read_text())
TEAM = {o['seed']: o for o in CMP['per_seed']}
E10 = {o['seed']: o for o in json.loads((ROOT / 'results/e10_decayed_fill.json').read_text())}
KINDS = ['scatter', 'block', 'value']
STALE_G = 2
CRIT = .85
N_FROZEN = len([x for x in (ROOT / 'final/frozen_models.sha256').read_text().split('\n') if x])
BINS = [b['bin'] for b in RES[940]['masks']['block']['kalman']['sensitivity_s0']]

COL.update({'kalman': 'var(--s2)', 'gru': 'var(--s1)', 'decay': 'var(--s3)', 'gru_age': 'var(--muted)',
            'pipeline': 'var(--s5)', 'mixed': 'var(--s4)', 'decayed_persistence': 'var(--muted)',
            'dev_block': 'var(--muted)', 'test_block': 'var(--s3)', 'test_value': 'var(--s2)',
            'fwd_block': 'var(--s1)', 'dec_block': 'var(--s3)', 'fwd_value': 'var(--s1)', 'dec_value': 'var(--s3)',
            'marginal_scatter': 'var(--s1)', 'marginal_aug': 'var(--s4)', 'age_scatter': 'var(--s5)', 'age_aug': 'var(--s3)'})
NAME.update({'kalman': 'Kalman filter (reference)', 'gru': 'GRU, starter (forward fill)', 'decay': 'GRU, decayed fill',
             'gru_age': 'GRU with age input', 'pipeline': 'Fill-then-forecast (Gaia)', 'mixed': 'GRU, mixed-mask training',
             'decayed_persistence': 'Decayed persistence (no training)',
             'dev_block': 'dev, block mask', 'test_block': 'test, block mask', 'test_value': 'test, value mask',
             'fwd_block': 'Forward fill, block mask', 'dec_block': 'Decayed fill, block mask',
             'fwd_value': 'Forward fill, value mask', 'dec_value': 'Decayed fill, value mask',
             'marginal_scatter': 'One quantile, scatter calibration', 'marginal_aug': 'One quantile, + synthetic outages',
             'age_scatter': 'Per age bin, scatter calibration', 'age_aug': 'Per age bin, + synthetic outages'})
OPACITY.update({'fwd_block': .45, 'dec_block': .45})
CONF_ARMS = ['marginal_scatter', 'marginal_aug', 'age_scatter', 'age_aug']


def pc(x, d=0):
  return f'{100 * x:+.{d}f}%'


def span(vals, fmt):
  return f'{fmt(min(vals))} to {fmt(max(vals))}'


def arm(s, k, a):
  return RES[s]['masks'][k]['arms'][a]


def stale_change(s, k):
  return arm(s, k, 'decay')['mse_stale']['mean'] / arm(s, k, 'gru')['mse_stale']['mean'] - 1


def cov(s, a, k, g=None, model='gru'):
  c = RES[s]['conformal'][model][a][k]
  return (c['coverage'] if g is None else c['coverage_by_group'][g])['mean']


def fill(s, k, which):
  return RES[s]['masks'][k]['fill_error']['stale'][which]['signed']


def team(s, k, a, part='stale'):
  return TEAM[s]['masks'][k]['methods'][a][part]


def team_txt(k, a, part='stale'):
  return ', '.join(f"{s}: {pc(team(s, k, a, part)['pct'], 1)} [{pc(team(s, k, a, part)['lo'], 1)}, {pc(team(s, k, a, part)['hi'], 1)}]"
                   for s in SEEDS)


# ---------------------------------------------------------------- run checks
starter_diff = max(max(abs(arm(s, r['condition'], 'gru_age' if r['age_input'] else 'gru')['per_init_rmse'][0] - r['rmse']),
                       abs(arm(s, r['condition'], 'persistence')['rmse']['mean'] - r['persistence_rmse']))
                   for s in SEEDS for r in RES[s]['starter'])
assert starter_diff < 1e-6
assert all(len(RES[s]['starter']) == 6 for s in SEEDS)

# ---------------------------------------------------------------- the fix (T7, T7m, L1)
t7 = [stale_change(s, 'block') for s in SEEDS]
l1 = [stale_change(s, 'value') for s in SEEDS]
dev_t7 = [E10[s]['arms']['decay']['mse_stale_block'] / E10[s]['arms']['gru']['mse_stale_block'] - 1 for s in SEEDS]
rem_test = [arm(s, 'block', 'decay')['removed'] for s in SEEDS]
rem_dev = [E10[s]['arms']['decay']['removed'] for s in SEEDS]
t7_hits = sum(x < 0 for x in t7)
assert VER['T7'] and t7_hits == 3 and max(rem_test) < .5 and sum(x >= .5 for x in rem_dev) == 1
t9 = {a: [arm(s, 'block', a)['trust'][-1]['value'] for s in SEEDS] for a in ['gru', 'decay']}
t9_kf = [RES[s]['masks']['block']['kalman']['sensitivity_s0'][-1]['value'] for s in SEEDS]
assert VER['T7m'] and all(x < .15 for x in t9['decay'])
ratio = [VS[s]['L1_ratio'] for s in SEEDS]
assert VER['L1'] and all(r is not None and r < 0 for r in ratio) and all(x > 0 for x in l1)
v_rmse = [arm(s, 'value', 'decay')['rmse']['mean'] / arm(s, 'value', 'gru')['rmse']['mean'] - 1 for s in SEEDS]
assert max(abs(x) for x in v_rmse) < .02
fb = {(w, k): [fill(s, k, w) for s in SEEDS] for w in ['forward', 'decayed'] for k in ['block', 'value']}
assert all(d < fw < 0 for fw, d in zip(fb['forward', 'value'], fb['decayed', 'value']))
assert all(abs(d) < abs(fw) for fw, d in zip(fb['forward', 'block'], fb['decayed', 'block']))
dp = {k: [team(s, k, 'decayed_persistence', 'all')['pct'] for s in SEEDS] for k in KINDS}
dp_wins_b, dp_lose_v = sum(x < 0 for x in dp['block']), sum(x > 0 for x in dp['value'])
assert dp_wins_b == 3 and dp_lose_v == 3

# ---------------------------------------------------------------- intervals (TC1, TC2, L2)
tc1 = [cov(s, 'marginal_scatter', 'block', STALE_G) for s in SEEDS]
tc2_st = [cov(s, 'age_aug', 'block', STALE_G) for s in SEEDS]
tc2_all = {k: [cov(s, 'age_aug', k) for s in SEEDS] for k in ['scatter', 'block']}
tc1_hits = sum(x < CRIT for x in tc1)
assert VER['TC1'] and tc1_hits == 2 and VER['TC2'] and min(tc2_st) >= CRIT
out_seeds = [s for s in SEEDS if not VS[s]['TC2_overall']]
assert out_seeds == [941]
all_941 = [cov(941, a, k) for a in CONF_ARMS for k in ['scatter', 'block']]
assert max(all_941) < .88
# the later period: test errors of the starter GRU against dev errors, scatter mask
r_dev = [E10[s]['arms']['gru']['rmse_scatter']['mean'] for s in SEEDS]
r_test = [arm(s, 'scatter', 'gru')['rmse']['mean'] for s in SEEDS]
assert [s for s, a, b in zip(SEEDS, r_dev, r_test) if b > a] == [941]
l2_v = [cov(s, 'age_aug', 'value', STALE_G) for s in SEEDS]
v_marg = [cov(s, 'marginal_scatter', 'value', STALE_G) for s in SEEDS]
l2_hits = sum(VS[s]['L2'] for s in SEEDS)
assert not VER['L2'] and l2_hits == 1 and all(b > a for a, b in zip(v_marg, l2_v))
v_improve = sum(b > a for a, b in zip(v_marg, l2_v))
w_v = [RES[s]['conformal']['gru']['age_aug']['value']['width_by_group'][STALE_G]
       / RES[s]['conformal']['gru']['marginal_scatter']['value']['width_by_group'][STALE_G] - 1 for s in SEEDS]
w_all = [RES[s]['conformal']['gru']['age_aug'][k]['width'] / RES[s]['conformal']['gru']['marginal_scatter'][k]['width'] - 1
         for s in SEEDS for k in KINDS]
assert all(RES[s]['conformal'][m][a][k]['n_infinite'] == 0 for s in SEEDS for m in RES[s]['conformal'] for a in CONF_ARMS
           for k in KINDS)

# ---------------------------------------------------------------- team comparison
pair = max(TEAM[s]['pairing_max_rel_diff'] for s in SEEDS)
assert pair < 1e-5
gb = CMP['gaia_fill_bias']
g_fwd = [gb[str(s)]['value']['forward_fill']['bias'] for s in SEEDS]
g_fil = [gb[str(s)]['value']['filler']['bias'] for s in SEEDS]
g_less = sum(abs(b) < abs(a) for a, b in zip(g_fwd, g_fil))
pipe_v = [team(s, 'value', 'pipeline')['pct'] for s in SEEDS]
dec_v = [team(s, 'value', 'decay')['pct'] for s in SEEDS]
assert g_less == 3 and sum(x < -.1 for x in pipe_v) == 2 and all(x > 0 for x in dec_v)
pipe_s = [team(s, 'scatter', 'pipeline', 'all')['pct'] for s in SEEDS]
dec_s = [team(s, 'scatter', 'decay', 'all')['pct'] for s in SEEDS]
assert max(pipe_s) > .04 and max(dec_s) < .005
assert all(team(s, 'block', 'decay')['pct'] < 0 for s in SEEDS)


# ---------------------------------------------------------------- charts
def pct_label(v):
  return f'{v:+.1f}%'


change_chart = hbar_groups(
    'change', 'Decayed fill against the starter GRU: change in stale-window MSE (age 3+)',
    [(f'seed {s}', {'dev_block': 100 * a, 'test_block': 100 * b, 'test_value': 100 * c})
     for s, a, b, c in zip(SEEDS, dev_t7, t7, l1)],
    ['dev_block', 'test_block', 'test_value'], '% change in MSE on stale windows (negative = better)', signed=True,
    fmt=pct_label)

fill_chart = hbar_groups(
    'fillerr', 'Error of the held sensor-0 value at the origin, stale windows (fill minus the hidden reading)',
    [(f'seed {s}', {'fwd_block': fb['forward', 'block'][i], 'dec_block': fb['decayed', 'block'][i],
                    'fwd_value': fb['forward', 'value'][i], 'dec_value': fb['decayed', 'value'][i]})
     for i, s in enumerate(SEEDS)],
    ['fwd_block', 'dec_block', 'fwd_value', 'dec_value'], 'mean signed error in sensor units (negative = too low)',
    signed=True, fmt=lambda v: f'{v:+.2f}')

trust_chart = line_chart(
    'trust', 'T7m: trust in the last real sensor-0 reading by its age, test block mask (mean of 3 seeds)', BINS,
    [('kalman', 'Kalman filter', list(np.mean([[b['value'] for b in RES[s]['masks']['block']['kalman']['sensitivity_s0']]
                                               for s in SEEDS], 0))),
     ('gru', 'GRU, starter', list(np.mean([[b['value'] for b in arm(s, 'block', 'gru')['trust']] for s in SEEDS], 0))),
     ('decay', 'GRU, decayed fill', list(np.mean([[b['value'] for b in arm(s, 'block', 'decay')['trust']] for s in SEEDS], 0)))],
    ('age of the sensor-0 value at the forecast origin (steps)', 'trust (forecast change per unit)'),
    ymin=0, ref=(.15, 'T7m limit (0.15)', True))

cover_chart = dot_groups(
    'cover', 'Coverage on stale windows (age 3+) on the test period, starter GRU',
    [(f'{s} {k}', {a: RES[s]['conformal']['gru'][a][k]['coverage_by_group'][STALE_G] for a in CONF_ARMS})
     for s in SEEDS for k in ['block', 'value']],
    CONF_ARMS, 'share of targets inside the 90% interval', .6, 1., [(CRIT, 'limit'), (.9, 'target')])


def team_chart(cid, title, part, kinds):
  groups = [(f'{s} {k}', {a: {'mean': 100 * team(s, k, a, part)['pct'], 'min': 100 * team(s, k, a, part)['lo'],
                              'max': 100 * team(s, k, a, part)['hi']} for a in ['decay', 'pipeline', 'mixed']})
            for s in SEEDS for k in kinds]
  vals = [v for _, d in groups for x in d.values() for v in (x['min'], x['max'])]
  lo, hi = 10 * np.floor(min(vals) / 10), 10 * np.ceil(max(vals) / 10)
  return dot_groups(cid, title, groups, ['decay', 'pipeline', 'mixed'], '% change in MSE against the age-aware starter GRU',
                    lo, hi, [(0, 'no change')], span='95% interval', whisker='line = 95% block-bootstrap interval')


team_stale = team_chart('team_stale', 'Stale windows (age 3+): change in MSE against the age-aware starter GRU', 'stale',
                        ['block', 'value'])
team_all = team_chart('team_all', 'All windows: change in MSE against the age-aware starter GRU', 'all', KINDS)


# ---------------------------------------------------------------- tables
def rmse_rows():
  rows = []
  names = [('persistence', 'Persistence'), ('decayed_persistence', 'Decayed persistence'), ('gru', 'GRU, starter'),
           ('gru_age', 'GRU, age input'), ('decay0', 'GRU, decayed fill, sensor 0'), ('decay', 'GRU, decayed fill, all sensors')]
  for s in SEEDS:
    kf = {k: RES[s]['masks'][k]['kalman'] for k in KINDS}
    rows.append(f'<tr><td>{s}</td><td>Kalman filter (reference)</td>'
                + ''.join(f'<td>{f(kf[k]["rmse"], 4)}</td>' for k in KINDS)
                + ''.join(f'<td>{f(kf[k]["mse_stale"])}</td>' for k in ['block', 'value'])
                + f'<td>{f(kf["block"]["sensitivity_s0"][-1]["value"], 2)}</td></tr>')
    for a, lab in names:
      t = arm(s, 'block', a)['trust']
      rows.append(f'<tr><td>{s}</td><td>{lab}</td>'
                  + ''.join(f'<td>{f(arm(s, k, a)["rmse"]["mean"], 4)}</td>' for k in KINDS)
                  + ''.join(f'<td>{f(arm(s, k, a)["mse_stale"]["mean"])}</td>' for k in ['block', 'value'])
                  + f'<td>{"" if t is None else f(t[-1]["value"], 2)}</td></tr>')
  return ''.join(rows)


def cover_rows():
  rows = []
  for s in SEEDS:
    for model, mlab in [('gru', 'starter GRU'), ('decay', 'decayed fill')]:
      for a in CONF_ARMS:
        c = RES[s]['conformal'][model][a]
        rows.append(f'<tr><td>{s}</td><td>{mlab}, {NAME[a][0].lower() + NAME[a][1:]}</td>'
                    + ''.join(f'<td>{f(c[k]["coverage"]["mean"])}</td>' for k in KINDS)
                    + ''.join(f'<td>{f(c[k]["coverage_by_group"][STALE_G]["mean"])}</td>' for k in ['block', 'value'])
                    + ''.join(f'<td>{f(c[k]["width_by_group"][STALE_G], 2)}</td>' for k in ['block', 'value'])
                    + f'<td>{f(c["value"]["coverage_others_stale"]["mean"])}</td></tr>')
  return ''.join(rows)


def team_rows():
  rows = []
  for s in SEEDS:
    for k in KINDS:
      m = TEAM[s]['masks'][k]['methods']
      for a in ['gru_age', 'decay', 'pipeline', 'mixed', 'decayed_persistence', 'kalman']:
        cell = lambda part: (f'{pc(m[a][part]["pct"], 1)} [{pc(m[a][part]["lo"], 1)}, {pc(m[a][part]["hi"], 1)}]'
                             if part in m[a] else '')
        rows.append(f'<tr><td>{s}</td><td>{k}</td><td>{NAME[a]}</td><td>{f(m[a]["mse"], 4)}</td><td>{cell("all")}</td>'
                    f'<td>{f(m[a]["mse_stale"], 4)}</td><td>{cell("stale")}</td></tr>')
  return ''.join(rows)


def expo_rows():
  rows = []
  for s in SEEDS:
    for k in KINDS:
      e = RES[s]['masks'][k]['exposure']
      fe = RES[s]['masks'][k]['fill_error']['stale']
      rows.append(f'<tr><td>{s}</td><td>{k}</td><td>{e["n"]}</td><td>{e["n_stale"]}</td><td>{f(e["share_stale"], 2)}</td>'
                  f'<td>{e["distinct_outages"]}</td><td>{f(e["obs_count_s0_mean"], 1)}</td>'
                  f'<td>{fs(fe["forward"]["signed"])}</td><td>{fs(fe["decayed"]["signed"])}</td>'
                  f'<td>{f(fe["forward"]["mse"])}</td><td>{f(fe["decayed"]["mse"])}</td></tr>')
  return ''.join(rows)


def n_stale(k):
  return span([RES[s]['masks'][k]['exposure']['n_stale'] for s in SEEDS], str)


def n_out(k):
  return span([RES[s]['masks'][k]['exposure']['distinct_outages'] for s in SEEDS], str)


subs = {
    'CHANGE_CHART': change_chart, 'FILL_CHART': fill_chart, 'TRUST_CHART': trust_chart, 'COVER_CHART': cover_chart,
    'TEAM_STALE': team_stale, 'TEAM_ALL': team_all,
    'RMSE_ROWS': rmse_rows(), 'COVER_ROWS': cover_rows(), 'TEAM_ROWS': team_rows(), 'EXPO_ROWS': expo_rows(),
    'T7_RANGE': f'{100 * min(t7):.0f}% to {100 * max(t7):.0f}%'.replace('-', '−'),
    'L1_RANGE': f'{100 * min(l1):+.0f}% to {100 * max(l1):+.0f}%',
    'V_MARG_RANGE': f'{min(v_marg):.2f}–{max(v_marg):.2f}', 'L2_RANGE': f'{min(l2_v):.2f}–{max(l2_v):.2f}',
    'N_FROZEN': str(N_FROZEN), 'STARTER_DIFF': f'{starter_diff:.0e}',
    'N_WIN': span([RES[s]['n_windows'] for s in SEEDS], str),
    'N_ST_S': n_stale('scatter'), 'N_ST_B': n_stale('block'), 'N_ST_V': n_stale('value'),
    'OUT_B': n_out('block'), 'OUT_V': n_out('value'),
    'T7_PER': per_seed(t7, pc), 'T7_HITS': str(t7_hits), 'REM_TEST': per_seed(rem_test, lambda v: f'{100 * v:.0f}%'),
    'REM_DEV': per_seed(rem_dev, lambda v: f'{100 * v:.0f}%'),
    'T9_DEC': per_seed(t9['decay']), 'T9_GRU': per_seed(t9['gru']), 'T9_KF': per_seed(t9_kf),
    'DP_WINS': str(dp_wins_b), 'DP_LOSE_V': str(dp_lose_v),
    'L1_PER': per_seed(l1, pc), 'L1_RATIO': per_seed(ratio), 'V_RMSE': per_seed(v_rmse, lambda v: pc(v, 1)),
    'FB_FWD_V': per_seed(fb['forward', 'value'], lambda v: fs(v, 2)), 'FB_DEC_V': per_seed(fb['decayed', 'value'], lambda v: fs(v, 2)),
    'FB_FWD_B': per_seed(fb['forward', 'block'], lambda v: fs(v, 2)), 'FB_DEC_B': per_seed(fb['decayed', 'block'], lambda v: fs(v, 2)),
    'TC1': per_seed(tc1), 'TC1_HITS': str(tc1_hits), 'TC2_ST': per_seed(tc2_st),
    'TC2_ALL_S': per_seed(tc2_all['scatter']), 'TC2_ALL_B': per_seed(tc2_all['block']),
    'ALL_941': span(all_941, lambda v: f(v, 2)),
    'L2_V': per_seed(l2_v), 'L2_HITS': str(l2_hits), 'V_MARG': per_seed(v_marg), 'V_IMPROVE': str(v_improve),
    'W_V': span(w_v, lambda v: f'{100 * v:.0f}%'), 'W_ALL': span(w_all, lambda v: pc(v, 1)),
    'R941': f'{f(r_dev[1], 3)} on dev, {f(r_test[1], 3)} on test',
    'R_OTHERS': ', '.join(f'{s}: {f(a, 3)} on dev, {f(b, 3)} on test' for s, a, b in zip(SEEDS, r_dev, r_test) if s != 941),
    'PAIR_DIFF': f'{pair:.0e}',
    'TM_DEC_B': team_txt('block', 'decay'), 'TM_PIPE_B': team_txt('block', 'pipeline'), 'TM_MIX_B': team_txt('block', 'mixed'),
    'TM_DEC_V': team_txt('value', 'decay'), 'TM_PIPE_V': team_txt('value', 'pipeline'),
    'TM_PIPE_S': team_txt('scatter', 'pipeline', 'all'), 'TM_DEC_S': team_txt('scatter', 'decay', 'all'),
    'G_FWD_V': per_seed(g_fwd), 'G_FIL_V': per_seed(g_fil), 'G_LESS': str(g_less),
}


def render(template, values, out):
  html = (ROOT / 'report' / template).read_text()
  for k, v in values.items():
    assert '{{' + k + '}}' in html, k
    html = html.replace('{{' + k + '}}', v)
  assert '{{' not in html, html[html.index('{{'):html.index('{{') + 40]
  (ROOT / 'report' / out).write_text(html)
  print('wrote report/' + out, len(html), 'bytes')


render('template_final.html', subs, 'final.html')
render('template_final_ru.html', {k: tr(v) for k, v in subs.items()}, 'final_ru.html')
