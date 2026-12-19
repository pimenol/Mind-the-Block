"""Build report/step2.html from results/e10_decayed_fill.json and
results/e11_age_conformal.json. Every number is read from the result files.
Run: python report/build_step2.py"""
import json
from pathlib import Path

import numpy as np

from i18n_ru_step2 import tr

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [940, 941, 942]


def by_seed(name):
  return {r['seed']: r for r in json.loads((ROOT / 'results' / f'{name}.json').read_text())}


E10, E11 = by_seed('e10_decayed_fill'), by_seed('e11_age_conformal')
BINS = [x['bin'] for x in E10[940]['kalman']['sensitivity_s0']]
GROUPS = ['0', '1-2', '3+']
STALE_G = 2
CRIT = .85  # registered coverage threshold for C1-C3
TARGET = 1 - E11[940]['alpha']

COL = {'kalman': 'var(--s2)', 'gru': 'var(--s1)', 'gru_age': 'var(--muted)', 'decay0': 'var(--s4)', 'decay': 'var(--s3)',
       'gru_fresh': 'var(--s1)', 'gru_stale': 'var(--s1)', 'decay_fresh': 'var(--s3)', 'decay_stale': 'var(--s3)',
       'marginal_scatter': 'var(--s1)', 'marginal_aug': 'var(--s4)', 'age_scatter': 'var(--s5)', 'age_aug': 'var(--s3)'}
NAME = {'kalman': 'Kalman filter (best possible)', 'gru': 'GRU, starter (forward fill)', 'gru_age': 'GRU with age input',
        'decay0': 'GRU, decayed fill on sensor 0 only', 'decay': 'GRU, decayed fill on all sensors',
        'persistence': 'Persistence', 'decayed_persistence': 'Decayed persistence (no training)',
        'gru_fresh': 'Starter GRU, fresh windows (age 0)', 'gru_stale': 'Starter GRU, stale windows (age 3+)',
        'decay_fresh': 'Decayed fill, fresh windows', 'decay_stale': 'Decayed fill, stale windows',
        'marginal_scatter': 'One quantile, scatter calibration', 'marginal_aug': 'One quantile, + synthetic outages',
        'age_scatter': 'Per age bin, scatter calibration', 'age_aug': 'Per age bin, + synthetic outages'}
OPACITY = {'gru_fresh': .45, 'decay_fresh': .45}
CONF_ARMS = ['marginal_scatter', 'marginal_aug', 'age_scatter', 'age_aug']


def f(x, d=3):
  return f'{x:.{d}f}'


def fs(x, d=3):
  return f'{x:+.{d}f}'


def rng(vals, d=2):
  return f'{min(vals):.{d}f} to {max(vals):.{d}f}'


def pct(x):
  return f'{100 * x:.0f}%'


def per_seed(vals, fmt=lambda v: f(v, 2)):
  return ', '.join(f'{s}: {fmt(v)}' for s, v in zip(SEEDS, vals))


def nice_ticks(lo, hi, n=5):
  raw = (hi - lo) / (n - 1)
  mag = 10 ** np.floor(np.log10(raw))
  step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw))
  t0 = np.floor(lo / step) * step
  return [round(t0 + i * step, 10) for i in range(int(np.ceil((hi - t0) / step)) + 1)]


def tfmt(t):
  return f'{t:g}'


def line_chart(cid, title, xlabels, series, ylab, ymin=None, ymax=None, w=700, h=320, zero=False, ref=None, direct=True):
  """series: list of (key, label, values). Values may contain None.
  ref: dashed line (value, label, in_margin); the label goes in the right margin or in the legend."""
  pl, pr, pt, pb = 52, (250 if direct else 16), 16, 40
  allv = [v for _, _, vs in series for v in vs if v is not None] + ([ref[0]] if ref else [])
  lo = min(allv + ([0] if zero else [])) if ymin is None else ymin
  hi = max(allv) if ymax is None else ymax
  pad = (hi - lo) * .08 or .01
  lo, hi = (lo - pad if ymin is None else lo), (hi + pad if ymax is None else hi)
  ticks = nice_ticks(lo, hi)
  lo, hi = ticks[0], ticks[-1]
  X = lambda i: pl + (w - pl - pr) * (i / (len(xlabels) - 1))
  Y = lambda v: pt + (h - pt - pb) * (1 - (v - lo) / (hi - lo))
  out = [f'<figure class="chart" id="{cid}"><figcaption>{title}</figcaption>',
         f'<div class="svgwrap"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}">']
  for t in ticks:
    out.append(f'<line class="grid" x1="{pl}" x2="{w - pr}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
               f'<text class="tick" x="{pl - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{tfmt(t)}</text>')
  if zero and lo < 0 < hi:
    out.append(f'<line class="zero" x1="{pl}" x2="{w - pr}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
  if ref:
    out.append(f'<line class="ref" x1="{pl}" x2="{w - pr}" y1="{Y(ref[0]):.1f}" y2="{Y(ref[0]):.1f}"/>'
               + (f'<text class="tick" x="{w - pr + 8}" y="{Y(ref[0]) + 4:.1f}">{ref[1]}</text>' if ref[2] else ''))
  for i, lab in enumerate(xlabels):
    out.append(f'<text class="tick" x="{X(i):.1f}" y="{h - pb + 18}" text-anchor="middle">{lab}</text>')
  out.append(f'<text class="axis" x="{(pl + w - pr) / 2}" y="{h - 4}" text-anchor="middle">{ylab[0]}</text>')
  out.append(f'<text class="axis" x="12" y="{pt + (h - pt - pb) / 2}" text-anchor="middle" '
             f'transform="rotate(-90 12 {pt + (h - pt - pb) / 2})">{ylab[1]}</text>')
  label_y = []
  for key, label, vs in sorted(series, key=lambda s: -[v for v in s[2] if v is not None][-1]):
    pts = [(X(i), Y(v), v, xlabels[i]) for i, v in enumerate(vs) if v is not None]
    d = ' '.join(('M' if j == 0 else 'L') + f'{x:.1f},{y:.1f}' for j, (x, y, _, _) in enumerate(pts))
    out.append(f'<path d="{d}" fill="none" stroke="{COL[key]}" stroke-width="2"/>')
    for x, y, v, xl in pts:
      out.append(f'<circle class="pt" cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{COL[key]}" '
                 f'data-tip="{label} | {xl}: {v:.3f}"/>')
    if not direct:
      continue
    ly = pts[-1][1]
    for prev in label_y:
      if abs(ly - prev) < 13:
        ly = prev + 13
    label_y.append(ly)
    out.append(f'<text class="dlabel" x="{pts[-1][0] + 8:.1f}" y="{ly + 4:.1f}">{label}</text>')
  out.append('</svg></div>')
  out.append('<div class="legend">' + ''.join(
      f'<span><i style="background:{COL[k]}"></i>{lab}</span>' for k, lab, _ in series)
      + (f'<span>dashed line: {ref[1]}</span>' if ref and not ref[2] else '') + '</div></figure>')
  return ''.join(out)


def hbar_groups(cid, title, groups, keys, xlab, w=640, row=22, signed=False):
  """groups: list of (label, {key: value}). One bar per key inside each group."""
  pl, pr, pt, pb = 150, 70, 8, 38
  gh = row * len(keys) + 12
  h = pt + pb + gh * len(groups)
  vals = [v for _, d in groups for v in d.values()]
  ticks_ = nice_ticks(min(0, min(vals)) if min(vals) < -.05 * max(vals) else 0, max(vals) * 1.08)
  lo, hi = ticks_[0], ticks_[-1]
  X = lambda v: pl + (w - pl - pr) * (v - lo) / (hi - lo)
  out = [f'<figure class="chart" id="{cid}"><figcaption>{title}</figcaption>',
         f'<div class="svgwrap"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}">']
  for t in ticks_:
    out.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{pt}" y2="{h - pb}"/>'
               f'<text class="tick" x="{X(t):.1f}" y="{h - pb + 16}" text-anchor="middle">{tfmt(t)}</text>')
  if lo < 0:
    out.append(f'<line class="zero" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{pt}" y2="{h - pb}"/>')
  for gi, (lab, d) in enumerate(groups):
    y0 = pt + gi * gh
    out.append(f'<text class="glabel" x="{pl - 10}" y="{y0 + gh / 2 + 4:.1f}" text-anchor="end">{lab}</text>')
    for ki, k in enumerate(keys):
      v = d[k]
      y = y0 + 6 + ki * row
      x0, x1 = sorted([X(0), X(max(v, lo))])
      out.append(f'<rect class="pt" x="{x0:.1f}" y="{y:.1f}" width="{max(x1 - x0, 1.5):.1f}" height="{row - 6}" rx="3" '
                 f'fill="{COL[k]}" fill-opacity="{OPACITY.get(k, 1)}" data-tip="{lab} | {NAME[k]}: {v:.4f}"/>')
      out.append(f'<text class="dlabel" x="{max(X(v), X(0)) + 6:.1f}" y="{y + row / 2 + 1:.1f}">{fs(v) if signed else f(v)}</text>')
  out.append(f'<text class="axis" x="{(pl + w - pr) / 2}" y="{h - 4}" text-anchor="middle">{xlab}</text></svg></div>')
  out.append('<div class="legend">' + ''.join(
      f'<span><i style="background:{COL[k]};opacity:{OPACITY.get(k, 1)}"></i>{NAME[k]}</span>' for k in keys)
      + '</div></figure>')
  return ''.join(out)


def dot_groups(cid, title, groups, keys, xlab, lo, hi, refs, w=640, row=20):
  """Coverage dots with a whisker over inits. groups: list of (label, {key: summary dict})."""
  pl, pr, pt, pb = 90, 30, 24, 38
  gh = row * len(keys) + 12
  h = pt + pb + gh * len(groups)
  X = lambda v: pl + (w - pl - pr) * (min(max(v, lo), hi) - lo) / (hi - lo)
  out = [f'<figure class="chart" id="{cid}"><figcaption>{title}</figcaption>',
         f'<div class="svgwrap"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}">']
  for t in nice_ticks(lo, hi):
    if lo <= t <= hi:
      out.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{pt}" y2="{h - pb}"/>'
                 f'<text class="tick" x="{X(t):.1f}" y="{h - pb + 16}" text-anchor="middle">{tfmt(t)}</text>')
  for v, lab in refs:
    out.append(f'<line class="ref" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{pt}" y2="{h - pb}"/>'
               f'<text class="tick" x="{X(v):.1f}" y="{pt - 8}" text-anchor="middle">{lab}</text>')
  for gi, (lab, d) in enumerate(groups):
    y0 = pt + gi * gh
    out.append(f'<text class="glabel" x="{pl - 10}" y="{y0 + gh / 2 + 4:.1f}" text-anchor="end">{lab}</text>')
    for ki, k in enumerate(keys):
      sm = d[k]
      y = y0 + 6 + ki * row + (row - 6) / 2
      out.append(f'<line x1="{X(sm["min"]):.1f}" x2="{X(sm["max"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                 f'stroke="{COL[k]}" stroke-width="2.5" stroke-linecap="round" opacity=".55"/>')
      out.append(f'<circle class="pt" cx="{X(sm["mean"]):.1f}" cy="{y:.1f}" r="5.5" fill="{COL[k]}" '
                 f'data-tip="{lab} | {NAME[k]}: {sm["mean"]:.3f} (inits {sm["min"]:.3f} to {sm["max"]:.3f})"/>')
  out.append(f'<text class="axis" x="{(pl + w - pr) / 2}" y="{h - 4}" text-anchor="middle">{xlab}</text></svg></div>')
  out.append('<div class="legend">' + ''.join(f'<span><i style="background:{COL[k]}"></i>{NAME[k]}</span>' for k in keys)
             + '<span>line = range over the 5 inits</span></div></figure>')
  return ''.join(out)


# ---------------------------------------------------------------- E10 numbers
def arm(s, a):
  return E10[s]['arms'][a]


def trust(s, a):
  return [x['value'] for x in arm(s, a)['trust']]


kf_trust = [[x['value'] for x in E10[s]['kalman']['sensitivity_s0']] for s in SEEDS]
removed = [arm(s, 'decay')['removed'] for s in SEEDS]
removed0 = [arm(s, 'decay0')['removed'] for s in SEEDS]
t9_dec = [trust(s, 'decay')[-1] for s in SEEDS]
t9_gru = [trust(s, 'gru')[-1] for s in SEEDS]
h7_hits = sum(v >= .5 for v in removed)
h7m_hits = sum(v < .15 for v in t9_dec)
# Verdict guards: the template states these verdicts in words.
assert h7_hits <= 1, removed      # H7 falsified (removes < 50% in 2 of 3 seeds)
assert h7m_hits >= 2, t9_dec      # H7m holds
fresh_share = [arm(s, 'gru')['excess_fresh']['mean'] / arm(s, 'gru')['excess_stale']['mean'] for s in SEEDS]
spec_removed = [arm(s, 'decay')['removed_stale_minus_fresh'] for s in SEEDS]
s0only = [(arm(s, 'decay')['mse_stale_block'], E10[s]['kalman']['mse_stale_block_s0only']) for s in SEEDS]
assert all(a > b for a, b in s0only[1:]), s0only  # the text says the s0-only oracle is better in 941 and 942
dpers = [(arm(s, 'decayed_persistence')['rmse_scatter']['mean'], arm(s, 'gru')['rmse_scatter']['mean']) for s in SEEDS]
dpers_wins = sum(a < b for a, b in dpers)
gap_gru = [arm(s, 'gru')['gap']['mean'] for s in SEEDS]
gap_dec = [arm(s, 'decay')['gap']['mean'] for s in SEEDS]
age_diff = max(abs(arm(s, 'gru_age')['rmse_block']['mean'] - arm(s, 'gru')['rmse_block']['mean']) for s in SEEDS)
fresh_cost = [arm(s, 'decay')['excess_fresh']['mean'] - arm(s, 'gru')['excess_fresh']['mean'] for s in SEEDS]

excess_chart = hbar_groups('excess', 'H7: extra error on stale windows (age 3+), above the Kalman filter, block mask (MSE)',
    [(f'seed {s}', {k: arm(s, k)['excess_stale']['mean'] for k in ['gru', 'gru_age', 'decay0', 'decay']}) for s in SEEDS],
    ['gru', 'gru_age', 'decay0', 'decay'], 'MSE above the Kalman filter on the same windows (mean of 5 inits)')
split_chart = hbar_groups('split', 'Post-hoc: how much of the stale excess is also there on fresh windows (MSE above the Kalman filter)',
    [(f'seed {s}', {'gru_fresh': arm(s, 'gru')['excess_fresh']['mean'], 'gru_stale': arm(s, 'gru')['excess_stale']['mean'],
                    'decay_fresh': arm(s, 'decay')['excess_fresh']['mean'], 'decay_stale': arm(s, 'decay')['excess_stale']['mean']})
     for s in SEEDS],
    ['gru_fresh', 'gru_stale', 'decay_fresh', 'decay_stale'], 'MSE above the Kalman filter (mean of 5 inits)')
trust_chart = line_chart('trust', 'H7m: trust in the last real sensor-0 reading, by its age (mean of 3 seeds)', BINS, [
    ('kalman', NAME['kalman'], list(np.mean(kf_trust, 0))),
    ('gru', 'GRU, starter', list(np.mean([trust(s, 'gru') for s in SEEDS], 0))),
    ('decay0', 'Decayed fill, sensor 0', list(np.mean([trust(s, 'decay0') for s in SEEDS], 0))),
    ('decay', 'Decayed fill, all sensors', list(np.mean([trust(s, 'decay') for s in SEEDS], 0)))],
    ('age of the sensor-0 value at the forecast origin (steps)', 'trust (forecast change per unit)'), ymin=0,
    ref=(.15, 'H7m limit (0.15)', True))

E10_ARMS = [('persistence', 'Persistence'), ('decayed_persistence', 'Decayed persistence'), ('gru', 'GRU, starter'),
            ('gru_age', 'GRU, age input'), ('decay0', 'GRU, decayed fill, sensor 0'), ('decay', 'GRU, decayed fill, all sensors')]


def e10_table():
  rows = []
  for s in SEEDS:
    k = E10[s]['kalman']
    rows.append(f'<tr><td>{s}</td><td>Kalman filter (reference)</td><td>{f(k["rmse_scatter"], 4)}</td><td>{f(k["rmse_block"], 4)}</td>'
                f'<td>{fs(k["rmse_block"] - k["rmse_scatter"], 4)}</td><td>{f(k["mse_stale_block"])}</td><td>0</td><td>0</td><td>-</td>'
                f'<td>{f(kf_trust[SEEDS.index(s)][0], 2)} / {f(kf_trust[SEEDS.index(s)][-1], 2)}</td></tr>')
    for a, lab in E10_ARMS:
      x = arm(s, a)
      ex = x['excess_stale']
      tr = f'{f(x["trust"][0]["value"], 2)} / {f(x["trust"][-1]["value"], 2)}' if 'trust' in x else '-'
      rows.append(f'<tr><td>{s}</td><td>{lab}</td><td>{f(x["rmse_scatter"]["mean"], 4)}</td><td>{f(x["rmse_block"]["mean"], 4)}</td>'
                  f'<td>{fs(x["gap"]["mean"], 4)}</td><td>{f(x["mse_stale_block"])}</td>'
                  f'<td>{f(ex["mean"])}' + (f'<span class="d">{f(ex["min"])} to {f(ex["max"])}</span>' if ex['max'] > ex['min'] else '') + '</td>'
                  f'<td>{f(x["excess_fresh"]["mean"])}</td><td>{pct(x["removed"])}</td><td>{tr}</td></tr>')
  return '\n'.join(rows)


# ---------------------------------------------------------------- E11 numbers
def cv(s, a, mask='block', model='gru'):
  return E11[s]['models'][model][a][mask]


def stale_cov(s, a, model='gru'):
  return cv(s, a, model=model)['coverage_by_group'][STALE_G]['mean']


c1 = [stale_cov(s, 'marginal_scatter') for s in SEEDS]
c2 = [stale_cov(s, 'age_aug') for s in SEEDS]
c3 = [stale_cov(s, 'marginal_aug') for s in SEEDS]
c2_all = [cv(s, 'age_aug', m)['coverage']['mean'] for s in SEEDS for m in ['scatter', 'block']]
c1_hits, c2_fail, c3_hits = sum(v < CRIT for v in c1), sum(v < CRIT for v in c2), sum(v < CRIT for v in c3)
c2_out = max(sum(not .87 <= cv(s, 'age_aug', m)['coverage']['mean'] <= .93 for s in SEEDS) for m in ['scatter', 'block'])
assert c1_hits >= 2 and c2_fail <= 1 and c2_out <= 1 and c3_hits >= 2, (c1, c2, c3, c2_all)
marg_all = [cv(s, 'marginal_scatter', m)['coverage']['mean'] for s in SEEDS for m in ['scatter', 'block']]
w_all = [cv(s, 'age_aug')['width'] / cv(s, 'marginal_scatter')['width'] - 1 for s in SEEDS]
w_stale = [cv(s, 'age_aug')['width_by_group'][STALE_G] / cv(s, 'marginal_scatter')['width_by_group'][STALE_G] - 1 for s in SEEDS]
w_fresh = [cv(s, 'age_aug')['width_by_group'][0] / cv(s, 'marginal_scatter')['width_by_group'][0] - 1 for s in SEEDS]
ncal_sc = [n[STALE_G] for s in SEEDS for n in E11[s]['n_cal']['scatter']]
ncal_aug = [sum(E11[s]['n_cal'][k][fo][STALE_G] for k in ['scatter', 'out4', 'out16']) for s in SEEDS for fo in (0, 1)]
inf_seeds = [s for s in SEEDS if cv(s, 'age_scatter')['n_infinite'] > 0]
assert all(cv(s, a)['n_infinite'] == 0 for s in SEEDS for a in ['marginal_scatter', 'marginal_aug', 'age_aug'])
ex_ms = [cv(s, 'marginal_scatter', 'extra_blocks')['coverage_stale']['mean'] for s in SEEDS]
ex_aa = [cv(s, 'age_aug', 'extra_blocks')['coverage_stale']['mean'] for s in SEEDS]
others = [cv(s, a)['coverage_others_stale']['mean'] for s in SEEDS for a in CONF_ARMS]
n_others = [cv(s, 'age_aug')['n_others_stale'] for s in SEEDS]
dec_c1 = [stale_cov(s, 'marginal_scatter', 'decay') for s in SEEDS]
dec_c2 = [stale_cov(s, 'age_aug', 'decay') for s in SEEDS]
bin_chart = line_chart('bins', 'Coverage by sensor-0 age at the origin, block mask, starter GRU (mean of 3 seeds)', GROUPS,
    [(a, NAME[a], list(np.mean([[g['mean'] for g in cv(s, a)['coverage_by_group']] for s in SEEDS], 0))) for a in CONF_ARMS],
    ('sensor-0 age at the forecast origin (steps)', 'share of targets inside the interval'), ymin=.75, ymax=1.0,
    ref=(TARGET, f'target coverage {TARGET:.2f}', False), direct=False, w=640)
cover_chart = dot_groups('cover', 'C1 to C3: coverage on stale windows (age 3+), block mask, starter GRU',
    [(f'seed {s}', {a: cv(s, a)['coverage_by_group'][STALE_G] for a in CONF_ARMS}) for s in SEEDS],
    CONF_ARMS, 'share of targets inside the 90% interval', .7, 1.0, [(CRIT, 'limit'), (TARGET, 'target')])
cover_chart_extra = dot_groups('cover-extra', 'The same, pooled over 10 more block-mask draws (more distinct outages)',
    [(f'seed {s}', {a: cv(s, a, 'extra_blocks')['coverage_stale'] for a in CONF_ARMS}) for s in SEEDS],
    CONF_ARMS, 'share of targets inside the 90% interval', .7, 1.0, [(CRIT, 'limit'), (TARGET, 'target')])


def e11_table():
  rows = []
  for s in SEEDS:
    for model, mlab in [('gru', 'starter GRU'), ('decay', 'decayed fill')]:
      for a in CONF_ARMS:
        sc, bl, ex = cv(s, a, 'scatter', model), cv(s, a, 'block', model), cv(s, a, 'extra_blocks', model)
        g = bl['coverage_by_group']
        inf = f'{bl["n_infinite"]}' if bl['n_infinite'] else '0'
        rows.append(f'<tr><td>{s}</td><td>{mlab}, {NAME[a].lower()}</td><td>{f(sc["coverage"]["mean"])}</td>'
                    f'<td>{f(bl["coverage"]["mean"])}</td><td>{f(g[0]["mean"])}</td><td>{f(g[1]["mean"])}</td>'
                    f'<td>{f(g[2]["mean"])}<span class="d">{f(g[2]["min"])} to {f(g[2]["max"])}</span></td>'
                    f'<td>{f(ex["coverage_stale"]["mean"])}</td><td>{f(bl["coverage_others_stale"]["mean"])}</td>'
                    f'<td>{f(bl["width"])}</td><td>{f(bl["width_by_group"][STALE_G])}</td><td>{inf}</td></tr>')
  return '\n'.join(rows)


def expo_table():
  rows = []
  for s in SEEDS:
    e, x = E10[s]['exposure'], E11[s]
    cal = x['n_cal']
    rows.append(f'<tr><td>{s}</td><td>{e["block"]["n"]}</td><td>{f(e["scatter"]["share_stale"])} / {f(e["block"]["share_stale"])}</td>'
                f'<td>{e["block"]["n_stale"]}</td><td>{e["block"]["distinct_outages"]}</td>'
                f'<td>{f(e["scatter"]["obs_count_s0_mean"], 1)} / {f(e["block"]["obs_count_s0_mean"], 1)}</td>'
                f'<td>{x["n_fold"][0]} / {x["n_fold"][1]}</td>'
                f'<td>{" / ".join(str(n[STALE_G]) for n in cal["scatter"])}</td>'
                f'<td>{" / ".join(str(sum(cal[k][fo][STALE_G] for k in ["scatter", "out4", "out16"])) for fo in (0, 1))}</td>'
                f'<td>{x["exposure"]["block_stale"]["windows"]} / {x["exposure"]["block_stale"]["distinct_outages"]}</td>'
                f'<td>{x["exposure"]["extra_stale"]["distinct_outages"]}</td></tr>')
  return '\n'.join(rows)


def acf_row():
  lags = list(E10[940]['acf']['s0'])
  return ', '.join(f'{s}: ' + ' / '.join(f(E10[s]['acf']['s0'][k], 2) for k in lags) for s in SEEDS), ', '.join(lags)


acf_vals, acf_lags = acf_row()
# Guards for statements the template makes in words.
assert max(abs(a - b) for s in SEEDS for a, b in zip(trust(s, 'gru'), trust(s, 'gru_age'))) < .01
assert h7_hits == 1 and removed[0] >= .5 and h7m_hits == 3, (removed, t9_dec)
assert removed0[1] >= removed[1]                      # 941: sensor-0-only decay is no worse
assert max(fresh_cost) < .005                         # "costs about nothing" on fresh windows
assert dpers_wins == 3 and dpers[1][1] - dpers[1][0] < .002  # small margin in 941
assert c1_hits == 2 and c2_fail == 0 and c3_hits == 2 and c2[0] < .87
assert inf_seeds and all(a < b for a, b in zip(ex_ms, ex_aa)) and min(others) >= CRIT
assert all(a >= b for a, b in zip(dec_c1, c1)) and all(b > a for a, b in zip(dec_c1, dec_c2))
subs = {
    'EXCESS_CHART': excess_chart, 'SPLIT_CHART': split_chart, 'TRUST_CHART': trust_chart,
    'BIN_CHART': bin_chart, 'COVER_CHART': cover_chart, 'COVER_CHART_EXTRA': cover_chart_extra,
    'E10_ROWS': e10_table(), 'E11_ROWS': e11_table(), 'EXPO_ROWS': expo_table(),
    'REMOVED': per_seed(removed, pct), 'REMOVED0': per_seed(removed0, pct), 'H7_HITS': str(h7_hits),
    'T9_DEC': per_seed(t9_dec), 'T9_GRU': per_seed(t9_gru), 'H7M_HITS': str(h7m_hits),
    'KF_T': f'{f(np.mean(kf_trust, 0)[0], 2)} → {f(np.mean(kf_trust, 0)[-1], 2)}',
    'DEC_T': f'{f(np.mean([trust(s, "decay") for s in SEEDS], 0)[0], 2)} → {f(np.mean([trust(s, "decay") for s in SEEDS], 0)[-1], 2)}',
    'GRU_T': f'{f(np.mean([trust(s, "gru") for s in SEEDS], 0)[0], 2)} → {f(np.mean([trust(s, "gru") for s in SEEDS], 0)[-1], 2)}',
    'FRESH_SHARE': per_seed(fresh_share, pct), 'SPEC_REMOVED': per_seed(spec_removed, pct),
    'S0ONLY': ', '.join(f'{s}: {f(a)} vs {f(b)}' for s, (a, b) in zip(SEEDS[1:], s0only[1:])),
    'DPERS': ', '.join(f'{s}: {f(a)} vs {f(b)}' for s, (a, b) in zip(SEEDS, dpers)), 'DPERS_WINS': str(dpers_wins),
    'GAP_GRU': per_seed(gap_gru, lambda v: fs(v, 4)), 'GAP_DEC': per_seed(gap_dec, lambda v: fs(v, 4)),
    'AGE_DIFF': f(age_diff, 4), 'FRESH_COST': per_seed(fresh_cost, lambda v: fs(v, 4)),
    'ACF_S0': acf_vals, 'ACF_LAGS': acf_lags,
    'C1': per_seed(c1), 'C2': per_seed(c2), 'C3': per_seed(c3), 'C1_HITS': str(c1_hits), 'C2_HOLDS': str(3 - c2_fail),
    'C3_HITS': str(c3_hits), 'C2_ALL': rng(c2_all), 'MARG_ALL': rng(marg_all),
    'C1_RANGE': f'{min(c1):.2f}–{max(c1):.2f}', 'C2_RANGE': f'{min(c2):.2f}–{max(c2):.2f}',
    'W_ALL': f'{100 * min(w_all):.0f}% to {100 * max(w_all):.0f}%', 'W_STALE': f'{100 * min(w_stale):.0f}% to {100 * max(w_stale):.0f}%',
    'W_FRESH': f'{100 * min(w_fresh):+.0f}% to {100 * max(w_fresh):+.0f}%',
    'NCAL_SC': f'{min(ncal_sc)} to {max(ncal_sc)}', 'NCAL_AUG': f'{min(ncal_aug)} to {max(ncal_aug)}',
    'INF_SEEDS': ' and '.join(map(str, inf_seeds)),
    'EX_MS': rng(ex_ms), 'EX_AA': rng(ex_aa),
    'EX_OUT': f"{min(E11[s]['exposure']['extra_stale']['distinct_outages'] for s in SEEDS)} to {max(E11[s]['exposure']['extra_stale']['distinct_outages'] for s in SEEDS)}",
    'E11_OUT': f"{min(E11[s]['exposure']['block_stale']['distinct_outages'] for s in SEEDS)} to {max(E11[s]['exposure']['block_stale']['distinct_outages'] for s in SEEDS)}",
    'E11_STALE_N': f"{min(E11[s]['exposure']['block_stale']['windows'] for s in SEEDS)} to {max(E11[s]['exposure']['block_stale']['windows'] for s in SEEDS)}",
    'OTHERS': rng(others), 'N_OTHERS': f'{min(n_others)} to {max(n_others)}',
    'DEC_C1': per_seed(dec_c1), 'DEC_C2': per_seed(dec_c2),
    'E10_OUT': f"{min(E10[s]['exposure']['block']['distinct_outages'] for s in SEEDS)} to {max(E10[s]['exposure']['block']['distinct_outages'] for s in SEEDS)}",
}



def render(template, values, out):
  html = (ROOT / 'report' / template).read_text()
  for k, v in values.items():
    assert '{{' + k + '}}' in html, k
    html = html.replace('{{' + k + '}}', v)
  assert '{{' not in html, html[html.index('{{'):html.index('{{') + 40]
  (ROOT / 'report' / out).write_text(html)
  print('wrote report/' + out, len(html), 'bytes')


render('template_step2.html', subs, 'step2.html')
ru = {k: tr(v) for k, v in subs.items()}
ru['INF_SEEDS'] = ' и '.join(map(str, inf_seeds))
render('template_step2_ru.html', ru, 'step2_ru.html')
for k in ['REMOVED', 'T9_DEC', 'C1', 'C2', 'C3', 'W_ALL', 'W_STALE', 'EX_MS', 'EX_AA']:
  print(k, subs[k])
