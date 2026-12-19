"""Paper figures: results/*.json + text/outline.json -> text/Images/<figure_id>.{pdf,jpg} and figures.json (captions).
Needs matplotlib. Palette and rcParams follow .claude/rules/visualization.md. The canvas is larger than the page,
so include every figure at \\textwidth (the half-width pair at .49\\textwidth)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from charts import SEEDS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'text', 'Images')
TEXTWIDTH = 6.69  # inches, paper class
FULL, HALF = 9.0, 4.4  # canvas inches, printed at about .74
ROSE, GREEN, TEAL, PURPLE, BLUE, GRAY = '#EB6692', '#7BC67B', '#32ABA2', '#9E66C4', '#3B7DD8', '#888888'
BASE, DECAY, PIPE, INTERVAL = ROSE, GREEN, TEAL, PURPLE  # one color per method in every figure but the diagnosis
SEED_COL, SEED_MARK = dict(zip(SEEDS, [ROSE, GREEN, TEAL])), dict(zip(SEEDS, 'os^'))
INK, INK2, GRID, TRUE = '#191919', '#555555', '#e6e6e6', '#cfcfcf'
BAR = dict(edgecolor='black', linewidth=.5)
CLEAR = dict(facecolor='white', edgecolor='none', pad=.8)  # keeps grid lines out of text
DASH, DOT = (0, (4, 2)), (0, (1, 1.5))

plt.rcParams.update({
  'figure.dpi': 150, 'savefig.dpi': 300, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
  'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
  'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.5, 'lines.markersize': 5,
  'savefig.bbox': 'tight', 'savefig.pad_inches': .05,
  'axes.titlelocation': 'left', 'axes.axisbelow': True, 'grid.color': GRID, 'legend.frameon': False, 'pdf.fonttype': 42})


def load(name):
  return json.load(open(os.path.join(ROOT, 'results', name + '.json')))


E2, E3, E8, E10 = [{r['seed']: r for r in load(n)} for n in
                   ['e2_block_position', 'e3_window_oracle', 'e8_transformer', 'e10_decayed_fill']]
E9 = load('e9_beijing')
FIN = {r['seed']: r for r in load('final_step2')['results']}
CMP = {r['seed']: r for r in load('final_compare')['per_seed']}
GAIA = {r['seed']: r for r in load('gaia_summary')['per_seed']}
BINS = [b['bin'].replace('-', '–') for b in E10[940]['kalman']['sensitivity_s0']]
MASK = {'block': 'Test, block mask', 'value': 'Test, value mask'}


def vals(rows):
  return [b['value'] for b in rows]


def signed(v, d=0):
  return f'{v:+.{d}f}'.replace('-', '−')


def per_seed(fmt, fn):
  v = [fmt(fn(s)) for s in SEEDS]
  return f'{v[0]}, {v[1]} and {v[2]}'


def line(ax, x, y, c, ref=False, marker='o'):
  ax.plot(x, y, color=c, ls=DASH if ref else '-', marker=marker, ms=5.5, mfc='white' if ref else c, mec=c if ref else 'white',
          mew=1.1 if ref else .6, clip_on=False, zorder=3)


def key(label, c=INK2, marker='o', ls='-', open_=False):
  return Line2D([], [], color=c, marker=marker, ms=5.5, ls=ls, mfc='white' if open_ else c, mec=c if open_ else 'white',
                mew=1.1 if open_ else .6, label=label)


def failure_share(s):
  g = E3[s]['mse_gap']
  return 1 - g['kalman_window24'] / g['gru_scatter']


def outage_cost(s, model):
  return [c['delta_mse'][model] for c in E2[s]['cells'] if c['sensors'] == 's0']


def decay_change(s, split):
  if split == 'dev':
    a = E10[s]['arms']
    return 100 * (a['decay']['mse_stale_block'] / a['gru']['mse_stale_block'] - 1)
  a = FIN[s]['masks'][split]['arms']
  return 100 * (a['decay']['mse_stale']['mean'] / a['gru']['mse_stale']['mean'] - 1)


def fill_bias(s, k, which):
  return FIN[s]['masks'][k]['fill_error']['stale'][which]['signed']


def coverage(s, k, kind):
  return FIN[s]['conformal']['gru'][kind][k]['coverage_by_group'][2]['mean']


def overview():
  hgt, k = 2.1, FULL / TEXTWIDTH  # drawn in printed inches, fonts scaled by k
  fig = plt.figure(figsize=(FULL, hgt * k))
  ax = fig.add_axes([0, 0, 1, 1])
  ax.set(xlim=(0, TEXTWIDTH), ylim=(0, hgt))
  ax.axis('off')
  t = np.arange(30)
  sig = .5 + .30 * np.sin(t / 4.3 + .7) + .13 * np.sin(t / 1.7) - .08 * np.cos(t / 2.6)

  def text(x, y, s, size=7, **kw):
    ax.text(x, y, s, fontsize=size * k, **{'va': 'center', **kw})

  def arrow(a, b, c=INK2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, color=c, lw=1.1, shrinkA=0, shrinkB=0))

  def dots(x, y, c=INK2, filled=False):
    ax.plot(x, y, ls='', marker='o', ms=5 if filled else 4.6, mfc=c if filled else 'white', mec='white' if filled else c,
            mew=.5 if filled else 1.2, zorder=4)

  text(.05, 2.02, '(a) Same number of missing readings, different age', 8)
  x0, dx, h = .12, .098, .46
  xs = x0 + dx * t
  org = xs[23]
  for y0, name, miss in [(1.25, 'Scattered gaps', [2, 5, 6, 10, 13, 16, 19, 21]), (.46, 'One 8-step outage', list(range(16, 24)))]:
    obs = np.ones(24, bool)
    obs[miss] = False
    last = np.maximum.accumulate(np.where(obs, np.arange(24), 0))
    ys = y0 + h * sig
    ax.add_patch(Rectangle((org + dx / 2, y0 - .02), 6 * dx, h + .06, fc='#f3f3f3', ec='none'))
    ax.plot(xs, ys, color=TRUE, lw=1.5, zorder=1)
    ax.plot([org, org], [y0 - .02, y0 + h + .04], color=INK, lw=1, zorder=2)
    dots(xs[:24][obs], ys[:24][obs], filled=True)
    dots(xs[:24][~obs], ys[last][~obs], BASE)
    ax.plot(xs[29], ys[29], marker='D', ms=5, mfc='white', mec=INK, mew=1.2, zorder=4)
    text(x0 - .05, y0 + h + .12, name, weight='bold', color=INK2)
    text(org, y0 + h + .12, f'age at origin: {23 - last[23]}', ha='center')
  text(xs[29] + .03, 1.25 + h * sig[29] - .14, 'target', 6.5, ha='right', color=INK2)
  yb = .35
  for a, b, s in [(xs[0] - dx / 2, org + dx / 2, 'lookback, 24 steps'), (org + dx / 2, xs[29] + dx / 2, 'horizon, 6')]:
    ax.plot([a + .02, a + .02, b - .02, b - .02], [yb + .04, yb, yb, yb + .04], color=GRAY, lw=1)
    text((a + b) / 2, yb - .08, s, 6.5, ha='center', color=INK2)
  dots([x0], [.08], filled=True)
  text(x0 + .07, .08, 'observed', 6.5, color=INK2)
  dots([x0 + .62], [.08], BASE)
  text(x0 + .69, .08, 'forward fill', 6.5, color=INK2)
  ax.plot([x0 + 1.28, x0 + 1.46], [.08, .08], color=TRUE, lw=1.5)
  text(x0 + 1.51, .08, 'true signal', 6.5, color=INK2)
  text(x0 + 2.12, .08, '(drawing, not data)', 6.5, color=INK2, style='italic')

  text(3.42, 2.02, '(b) Where each response acts', 8)
  for x, w, s in [(3.44, 1.60, 'filled values, flags, ages'), (5.16, .36, 'GRU'), (5.64, 1.00, 'forecast ± width')]:
    ax.add_patch(FancyBboxPatch((x, 1.62), w, .24, boxstyle='round,pad=0,rounding_size=.04', fc='white', ec=GRAY, lw=1))
    text(x + w / 2, 1.74, s, ha='center')
  arrow((5.04, 1.74), (5.16, 1.74))
  arrow((5.52, 1.74), (5.64, 1.74))

  w, yp, hp = 1.0, .46, .76
  px = [3.44, 4.54, 5.64]
  for x, xa, c, name, note in [
      (px[0], .5, DECAY, '1 Decayed fill', 'changes the input:\npulls an old value\nto the mean'),
      (px[1], .25, PIPE, '2 Fill-then-forecast', 'replaces the input:\nestimate from the\nother sensors'),
      (px[2], .5, INTERVAL, '3 Intervals by age', 'keeps the forecast:\none width per age\nof the last reading')]:
    ax.add_patch(FancyBboxPatch((x, yp), w, hp, boxstyle='round,pad=0,rounding_size=.04', fc='#fafafa', ec=GRID, lw=1))
    text(x + .02, yp + hp + .11, name, weight='bold')
    text(x + w / 2, .23, note, 6.5, ha='center', color=INK2, linespacing=1.05)
    arrow((x + xa, yp + hp + .20), (x + xa, 1.62), c)

  xx = .07 + .078 * np.arange(12)
  seg, ym = sig[12:24], yp + .20
  yy = yp + .16 + .58 * seg
  ax.plot(px[0] + xx, yy, color=TRUE, lw=1.5, zorder=1)
  ax.plot([px[0] + .05, px[0] + w - .05], [ym, ym], color=GRAY, lw=1, ls=DASH, zorder=1)
  text(px[0] + .07, ym - .09, 'training mean', 6.2, color=INK2)
  dots(px[0] + xx[:4], yy[:4], filled=True)
  dots(px[0] + xx[4:], ym + (yy[3] - ym) * .80 ** np.arange(1, 9), DECAY)

  yy = yp + .05 + .36 * seg
  ax.plot(px[1] + xx, yy, color=TRUE, lw=1.5, zorder=1)
  dots(px[1] + xx[:4], yy[:4], filled=True)
  dots(px[1] + xx[4:], yy[4:] + .03 * np.array([1, -1, .6, 1, -.8, .9, -1, .7]), PIPE)
  for j in range(2):
    dots(px[1] + xx, np.full(12, yp + hp - .07 - .09 * j), filled=True)
  text(px[1] + .05, yp + hp - .27, 'other sensors', 6.2, color=INK2)
  for j in (7, 9, 11):
    arrow((px[1] + xx[j], yp + hp - .21), (px[1] + xx[j], yy[j] + .08), PIPE)

  ym = yp + .47
  for j, (half, lab) in enumerate([(.13, '0'), (.15, '1–2'), (.22, '3+')]):
    x = px[2] + .34 + .25 * j
    ax.plot([x, x], [ym - half, ym + half], color=INTERVAL, lw=1.6)
    for e in (-half, half):
      ax.plot([x - .045, x + .045], [ym + e, ym + e], color=INTERVAL, lw=1.6)
    ax.plot(x, ym, marker='D', ms=5, mfc='white', mec=INK, mew=1.2, zorder=4)
    text(x, yp + .11, lab, 6.5, ha='center', color=INK2)
  text(px[2] + .05, yp + .11, 'age', 6.5, color=INK2)
  return fig


def diagnosis():
  fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, FULL * 9 / 21), gridspec_kw=dict(width_ratios=[1, 1.05, 1.2]))
  fig.subplots_adjust(left=.07, right=.99, top=.78, bottom=.19, wspace=.38)
  for i, s in enumerate(SEEDS):
    f = failure_share(s)
    a.bar(i, 1 - f, width=.6, color=to_rgba(SEED_COL[s], .2), **BAR)
    a.bar(i, f, bottom=1 - f, width=.6, color=to_rgba(SEED_COL[s], .7), **BAR)
    a.text(i, 1 - f / 2, f'{f:.2f}', ha='center', va='center', weight='bold', fontsize=11)
  a.set_xticks(range(3), [f"{s}\n{E3[s]['mse_gap']['gru_scatter']:.4f}" for s in SEEDS])
  a.set(ylim=(0, 1), yticks=[0, .25, .5, .75, 1], ylabel='Share of the MSE gap', xlabel='Data seed, total MSE gap')
  a.tick_params(axis='x', length=0)
  a.set_title('(a) Block − scatter gap', pad=20)
  a.legend(handles=[Patch(fc='#8c8c8c', ec='black', lw=.5, label='model failure'), Patch(fc='#e4e4e4', ec='black', lw=.5, label='information lost')],
           loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1, handletextpad=.4, columnspacing=.9, borderpad=0)
  off = [k['offset'] for k in E2[940]['cells'] if k['sensors'] == 's0']
  for s in SEEDS:
    g = outage_cost(s, 'gru_scatter')
    line(b, off, outage_cost(s, 'kalman'), SEED_COL[s], True, SEED_MARK[s])
    line(b, off, g, SEED_COL[s], marker=SEED_MARK[s])
    b.annotate(f'{g[0]:.3f}', (0, g[0]), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', color=INK2, fontsize=9, bbox=CLEAR)
  b.set(xlabel='Steps from outage end to origin', ylabel='Added MSE', xticks=off, xlim=(-4.8, 16.8), ylim=(-.008, .18), yticks=[0, .05, .10, .15])
  b.set_title('(b) One 8-step outage', pad=20)
  for s in SEEDS:
    line(c, range(6), vals(E10[s]['kalman']['sensitivity_s0']), SEED_COL[s], True, SEED_MARK[s])
    line(c, range(6), vals(E10[s]['arms']['gru']['trust']), SEED_COL[s], marker=SEED_MARK[s])
  c.set(xlabel='Age of the last reading (steps)', ylabel='Trust', ylim=(0, .42), yticks=[0, .1, .2, .3, .4])
  c.set_title('(c) Trust in the last reading', pad=20)
  c.set_xticks(range(6), BINS)
  for ax in (b, c):
    ax.grid(axis='y')
  fig.legend(handles=[key(f'seed {s}', SEED_COL[s], SEED_MARK[s], '') for s in SEEDS] +
             [Line2D([], [], color=INK2, label='GRU'), Line2D([], [], color=INK2, ls=DASH, label='Kalman filter')],
             loc='lower right', bbox_to_anchor=(.995, .775), ncol=5, columnspacing=1.5, handletextpad=.4, borderpad=0)
  return fig


def decay_gain():
  fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, FULL * 9 / 21), gridspec_kw=dict(width_ratios=[1.1, 1]))
  fig.subplots_adjust(left=.08, right=.99, top=.80, bottom=.165, wspace=.24)
  groups = [('dev', 'Dev, block'), ('block', 'Test, block'), ('value', 'Test, value mask')]
  for g, (k, _) in enumerate(groups):
    for i, s in enumerate(SEEDS):
      v, x = decay_change(s, k), g + (i - 1) * .28
      up = 1 if v > 0 else -1
      a.bar(x, v, width=.28, color=to_rgba(DECAY, .7), **BAR)
      for y, lab, side, c in [(v, signed(v), up, INK), (0, s, -up, INK2)]:
        a.annotate(lab, (x, y), xytext=(0, 3 * side), textcoords='offset points', ha='center', va='bottom' if side > 0 else 'top',
                   color=c, fontsize=9)
  a.axhline(0, color=INK, lw=.8)
  a.set_xticks(range(3), [l for _, l in groups])
  a.tick_params(axis='x', length=0)
  a.spines['bottom'].set_visible(False)
  a.set(ylabel='Decayed fill vs. starter GRU (%)', ylim=(-21, 15))
  a.set_title('(a) Change in stale-window MSE', pad=20)
  a.grid(axis='y')
  ypos = {}
  for g, k in enumerate(MASK):
    for i, s in enumerate(SEEDS):
      y = ypos[k, s] = -(g * 4.2 + i)
      f, d = fill_bias(s, k, 'forward'), fill_bias(s, k, 'decayed')
      b.plot([f, d], [y, y], color=GRAY, lw=1.5, zorder=2)
      b.plot(f, y, 'o', ms=7, mfc='white', mec=BASE, mew=1.6, zorder=3)
      b.plot(d, y, 'o', ms=7, mfc=DECAY, mec='white', mew=.6, zorder=4)
    b.text(-1.38, -g * 4.2 + .9, MASK[k], weight='bold', color=INK2, va='center', bbox=CLEAR)
  b.axvline(0, color=INK, lw=.8, zorder=1)
  b.set_yticks(list(ypos.values()), [s for _, s in ypos])
  b.tick_params(axis='y', length=0)
  b.spines['left'].set_visible(False)
  b.set(xlabel='Fill − true reading (sensor units)', xlim=(-1.4, .7), ylim=(-6.8, 1.4))
  b.set_title('(b) Mean error of the fill, stale windows', pad=20)
  b.grid(axis='x')
  for x, ha, s in [(-.05, 'right', 'too low'), (.05, 'left', 'too high')]:
    b.text(x, -3.3, s, ha=ha, va='center', color=INK2, style='italic', fontsize=9, bbox=CLEAR)
  b.legend(handles=[key('forward fill', BASE, ls='', open_=True), key('decayed fill', DECAY, ls='')],
           loc='lower left', bbox_to_anchor=(-.03, .98), ncol=2, handletextpad=.2, columnspacing=1.2, borderpad=0)
  return fig


def half_pair():
  fig, axs = plt.subplots(1, 2, figsize=(HALF, HALF * 3 / 4), sharey=True)
  fig.subplots_adjust(left=.105, right=.98, top=.83, bottom=.165, wspace=.10)
  for ax, k in zip(axs, MASK):
    ax.set_title(MASK[k], pad=5, fontsize=11)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x')
  return fig, axs


def stale_coverage():
  fig, axs = half_pair()
  for ax, k in zip(axs, MASK):
    for v, ls in [(.90, DASH), (.85, DOT)]:
      ax.axvline(v, color=GRAY, lw=1.3, ls=ls, zorder=1)
    for i, s in enumerate(SEEDS):
      m, g = coverage(s, k, 'marginal_scatter'), coverage(s, k, 'age_aug')
      ax.plot([m, g], [-i, -i], color=GRAY, lw=1.5, zorder=2)
      ax.plot(m, -i, 'o', ms=7, mfc='white', mec=BASE, mew=1.6, zorder=3)
      ax.plot(g, -i, 'o', ms=7, mfc=INTERVAL, mec='white', mew=.6, zorder=4)
      for v, side in [(m, -1), (g, 1)]:
        ax.annotate(f'{v:.2f}', (v, -i), xytext=(0, 7 * side), textcoords='offset points', ha='center',
                    va='bottom' if side > 0 else 'top', color=INK2, fontsize=9, bbox=CLEAR)
    ax.set(xlim=(.72, .98), ylim=(-2.6, .6))
    ax.set_xticks([.75, .80, .85, .90, .95], ['.75', '.80', '.85', '.90', '.95'])
  axs[0].set_yticks([0, -1, -2], SEEDS)
  fig.supxlabel('Coverage at sensor-0 age 3+', fontsize=11, y=.015)
  fig.legend(handles=[key('one quantile', BASE, ls='', open_=True), key('per age bin', INTERVAL, ls=''),
                      Line2D([], [], color=GRAY, lw=1.3, ls=DASH, label='.90 target'),
                      Line2D([], [], color=GRAY, lw=1.3, ls=DOT, label='.85 bar')],
             loc='upper center', ncol=4, columnspacing=1, handletextpad=.4, handlelength=1.5, bbox_to_anchor=(.54, 1.0), borderpad=0)
  return fig


def stale_forest():
  fig, axs = half_pair()
  for ax, k in zip(axs, MASK):
    for g, (m, name, col) in enumerate([('decay', 'Decayed fill', DECAY), ('pipeline', 'Fill-then-forecast', PIPE)]):
      ax.text(-39, -g * 4 + .85, name, weight='bold', color=INK2, va='center', fontsize=9, bbox=CLEAR)
      for i, s in enumerate(SEEDS):
        c, y = CMP[s]['masks'][k]['methods'][m]['stale'], -(g * 4 + i)
        ax.plot([100 * c['lo'], 100 * c['hi']], [y, y], color=col, lw=1.8)
        ax.plot(100 * c['pct'], y, 'o', ms=6.5, mfc=col, mec='white', mew=.8, zorder=3)
    ax.axvline(0, color=INK, lw=.8, zorder=1)
    for x, ha, t in [(-1.5, 'right', 'better'), (1.5, 'left', 'worse')]:
      ax.text(x, -6.95, t, ha=ha, va='center', color=INK2, style='italic', fontsize=9, bbox=CLEAR)
    ax.set(xlim=(-40, 28), ylim=(-7.5, 1.4))
    ax.set_xticks([-30, -15, 0, 15], ['−30', '−15', '0', '+15'])
  axs[0].set_yticks([-(g * 4 + i) for g in range(2) for i in range(3)], SEEDS * 2)
  fig.supxlabel('Change in stale-window MSE vs. age-aware GRU (%)', fontsize=11, y=.015)
  fig.legend(handles=[key('mean change, one seed', GRAY, ls=''), Line2D([], [], color=GRAY, lw=1.8, label='95% interval')],
             loc='upper center', ncol=2, columnspacing=1.2, handletextpad=.4, handlelength=1.5, bbox_to_anchor=(.54, 1.0), borderpad=0)
  return fig


def trust_general():
  fig, axs = plt.subplots(2, 3, figsize=(FULL, FULL * 9 / 16), sharex=True, sharey=True)
  fig.subplots_adjust(left=.075, right=.99, top=.87, bottom=.105, wspace=.10, hspace=.62)
  for ax, s in zip(axs[0], SEEDS):
    line(ax, range(6), vals(E10[s]['kalman']['sensitivity_s0']), GRAY, True)
    line(ax, range(6), vals(E8[s]['arms']['tgru_scatter']['trust']), BASE)
    line(ax, range(6), vals(E8[s]['arms']['tf_scatter']['trust']), BLUE, marker='^')
    ax.set_title(f'seed {s}', fontsize=10, pad=4)
  for ax, r in zip(axs[1], E9):
    line(ax, range(6), vals(r['reference']['trust']), GRAY, True)
    line(ax, range(6), vals(r['arms']['gru_scatter']['trust']), BASE)
    ax.set_title(r['target'], fontsize=10, pad=4)
  for ax in axs.flat:
    ax.set_xticks(range(6), BINS)
    ax.set(ylim=(0, .42), yticks=[0, .1, .2, .3, .4])
    ax.tick_params(labelbottom=True)
    ax.grid(axis='y')
  fig.supylabel('Trust in the last target reading', fontsize=11, x=.005)
  fig.supxlabel('Age of the last target reading at the origin (steps)', fontsize=11, y=.01)
  for y, title, keys in [
      (.965, '(a) Synthetic benchmark, dev', [key('PyTorch GRU, AdamW', BASE), key('transformer', BLUE, '^'),
                                              key('Kalman filter', GRAY, ls=DASH, open_=True)]),
      (.475, '(b) Beijing PM2.5, dev', [key('GRU', BASE), key('ridge reference', GRAY, ls=DASH, open_=True)])]:
    fig.text(.075, y, title, fontsize=12, va='center')
    fig.legend(handles=keys, loc='center right', bbox_to_anchor=(.995, y), ncol=3, columnspacing=1.5, handlelength=2.4, borderpad=0)
  return fig


def error_by_age():
  fig, axs = plt.subplots(3, 3, figsize=(FULL, FULL * 9 / 16), sharex=True, sharey='row')
  fig.subplots_adjust(left=.095, right=.99, top=.89, bottom=.105, wspace=.08, hspace=.18)
  bins = ['0', '1-2', '3-5', '6+']
  cols = [('dev_block', 'Dev, block mask'), ('test_block', 'Test, block mask'), ('test_value', 'Test, value mask')]
  span = .46  # same RMSE range in every row, so slopes compare across seeds
  for row, s in zip(axs, SEEDS):
    allv = [v[m] for p, _ in cols for v in GAIA[s]['by_age'][p].values() for m in ('e0', 'pipeline')]
    lo = (min(allv) + max(allv) - span) / 2 - .03
    for ax, (p, _) in zip(row, cols):
      o = GAIA[s]['by_age'][p]
      line(ax, range(4), [o[b]['e0'] for b in bins], BASE, True)
      line(ax, range(4), [o[b]['pipeline'] for b in bins], PIPE)
      for i, b in enumerate(bins):
        ax.text(i, lo + .012, f"n={o[b]['n']}", ha='center', va='bottom', color=INK2, fontsize=8.5, bbox=CLEAR)
      ax.set(ylim=(lo, lo + span), xlim=(-.3, 3.3))
      ax.set_yticks(np.arange(np.ceil(10 * lo + .7), 10 * (lo + span)) / 10)  # none behind the n labels
      ax.grid(axis='y')
    row[0].set_ylabel(f'seed {s}\nRMSE', fontsize=10)
  for ax, (_, t) in zip(axs[0], cols):
    ax.set_title(t, fontsize=11, pad=5)
  axs[2, 0].set_xticks(range(4), [b.replace('-', '–') for b in bins])
  fig.supxlabel('Sensor-0 age at the origin (steps)', fontsize=11, y=.01)
  fig.legend(handles=[key('age-aware GRU', BASE, ls=DASH, open_=True), key('fill-then-forecast', PIPE)],
             loc='upper right', bbox_to_anchor=(.995, 1.0), ncol=2, columnspacing=1.6, handlelength=2.4, borderpad=0)
  return fig


def excludes_zero():
  names = {'decay': 'decayed fill', 'pipeline': 'fill-then-forecast'}
  hits = [(names[m], k, s) for m in names for k in MASK for s in SEEDS
          for c in [CMP[s]['masks'][k]['methods'][m]['stale']] if c['lo'] * c['hi'] > 0]
  return len(hits), '; '.join(f'{m}, {k} mask, seed {s}' for m, k, s in hits)


def captions():
  n_ex, ex = excludes_zero()
  n_stale = {k: [CMP[s]['masks'][k]['n_stale'] for s in SEEDS] for k in MASK}
  t9 = lambda fn: per_seed('{:.2f}'.format, fn)
  return {
    'fig_overview_stale_fill_and_responses':
      'A stale fill and three responses (drawing, not data). (a) Both windows miss 8 of 24 target-sensor readings, but after '
      'an outage forward fill carries an 8-step-old value to the forecast origin (vertical line). (b) Decayed fill and '
      'fill-then-forecast change the filled input. Age-conditional intervals keep the forecast and set its width by the age '
      'of the last reading.',
    'fig_diagnosis_gap_split_outage_position_trust':
      'Why blocks hurt (dev, one color and marker per data seed). (a) Block-minus-scatter MSE gap of the scatter-trained GRU, split into '
      'information lost (the gap of a 24-step Kalman filter with the true parameters) and model failure (the rest). Numbers '
      f"on the bars give the failure share. Bars show shares because the gaps differ by a factor of {E3[942]['mse_gap']['gru_scatter'] / E3[941]['mse_gap']['gru_scatter']:.0f}; "
      'the gap itself is under each bar. (b) MSE added by one 8-step outage of sensor 0, by its distance from the origin. '
      'Only an outage that reaches the origin is costly. (c) Change of the forecast per unit change of the last sensor-0 '
      f"reading. From age 0 to 9+ the filter falls to {t9(lambda s: vals(E10[s]['kalman']['sensitivity_s0'])[-1])}, and the GRU ends at "
      f"{t9(lambda s: vals(E10[s]['arms']['gru']['trust'])[-1])}.",
    'fig_decayed_fill_gain_and_fill_bias':
      'Decayed fill helps under random outages and hurts when high values are hidden. (a) Change in MSE on stale windows '
      '(sensor-0 age 3 or more) against the starter GRU, per data seed. (b) Mean signed error of the filled sensor-0 value on '
      'stale test windows, from forward fill (open) to decayed fill (filled). Under blocks the decay moves the error toward '
      'zero. Under the value mask forward fill is already too low, and the decay moves it further down.',
    'fig_conformal_stale_window_coverage':
      'Coverage of 90% intervals for the starter GRU on stale test windows (sensor-0 age 3 or more), per data seed. Open: one '
      'quantile, calibrated on scattered gaps. Filled: one quantile per age bin, calibrated with added synthetic outages. '
      'Dashed line: 0.90 target. Dotted line: registered bar of 0.85.',
    'fig_response_comparison_stale_windows':
      'Two responses on the same stale test windows, per data seed: change in MSE against the age-aware GRU with 95% '
      f"moving-block bootstrap intervals ({min(n_stale['block'])} to {max(n_stale['block'])} windows per seed under blocks, "
      f"{min(n_stale['value'])} to {max(n_stale['value'])} under the value mask). {n_ex} of 12 intervals exclude zero: {ex}.",
    'fig_appendix_trust_transformer_and_real_data':
      'Trust in the last target reading by its age, in other models and on real data (dev). (a) Synthetic benchmark, per data '
      'seed: a small transformer and an 8-unit PyTorch GRU trained with AdamW, against the Kalman filter with the true '
      'parameters. (b) Beijing PM2.5, three target stations: scatter-trained GRU against an age-aware ridge regression. The '
      'ridge reference is a learned linear model, not a lower bound on the error.',
    'fig_appendix_fill_then_forecast_error_by_age':
      'Forecast RMSE by sensor-0 age at the origin, for the age-aware GRU and fill-then-forecast, per data seed. Every panel '
      'spans the same RMSE range, at a different level per seed. n is the number of windows in a bin. Under block masks the '
      'largest gain is at age 6+, except in seed 940 on test, where no bin gains.'}


DRAW = {'fig_overview_stale_fill_and_responses': overview, 'fig_diagnosis_gap_split_outage_position_trust': diagnosis,
        'fig_decayed_fill_gain_and_fill_bias': decay_gain, 'fig_conformal_stale_window_coverage': stale_coverage,
        'fig_response_comparison_stale_windows': stale_forest, 'fig_appendix_trust_transformer_and_real_data': trust_general,
        'fig_appendix_fill_then_forecast_error_by_age': error_by_age}

os.makedirs(OUT, exist_ok=True)
plan = {p['figure_id']: p for p in json.load(open(os.path.join(ROOT, 'text', 'outline.json')))['plotting_plan']}
rec_path = os.path.join(OUT, 'figures.json')
old = {r['figure_id']: r for r in json.load(open(rec_path))} if os.path.exists(rec_path) else {}
caps, recs = captions(), []
for fid, draw in DRAW.items():
  fig = draw()
  # no creation date, so an unchanged figure gives an unchanged file
  fig.savefig(os.path.join(OUT, fid + '.pdf'), metadata={'CreationDate': None})
  fig.savefig(os.path.join(OUT, fid + '.jpg'))
  plt.close(fig)
  recs.append(dict(figure_id=fid, title=plan[fid]['title'], task_name=plan[fid]['plot_type'],
                   description=old.get(fid, {}).get('description', ''), caption=caps[fid], aspect_ratio=plan[fid]['aspect_ratio'],
                   critic_history=old.get(fid, {}).get('critic_history', []), image_path=f'text/Images/{fid}.jpg'))
json.dump(recs, open(rec_path, 'w'), indent=1, ensure_ascii=False)
