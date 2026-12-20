"""Figures for the draft text/main (5).tex: results/*.json + dev data -> text/Images/<id>.{pdf,jpg}.
Same palette, rcParams and canvas as build_figures.py. Reads train and dev only. Needs matplotlib."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from charts import SEEDS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'research'))
from common import HORIZON, LOOKBACK, load as load_data, make_split  # noqa: E402
import e10_decayed_fill as e10  # noqa: E402

OUT = os.path.join(ROOT, 'text', 'Images')
FULL = 9.0  # canvas inches, printed at about .74 of \textwidth
ROSE, GREEN, TEAL, PURPLE, GOLD, BLUE, GRAY = '#EB6692', '#7BC67B', '#32ABA2', '#9E66C4', '#E8B830', '#3B7DD8', '#888888'
BASE, DECAY, PIPE, MIXED, INTERVAL = ROSE, GREEN, TEAL, GOLD, PURPLE
SEED_COL, SEED_MARK = dict(zip(SEEDS, [ROSE, GREEN, TEAL])), dict(zip(SEEDS, 'os^'))
INK, INK2, GRID, TRUE = '#191919', '#555555', '#e6e6e6', '#cfcfcf'
BAR = dict(edgecolor='black', linewidth=.5)
CLEAR = dict(facecolor='white', edgecolor='none', pad=.8)
DASH, DOT = (0, (4, 2)), (0, (1, 1.5))
SETUP_SEED = 940
SETUP_AGE = (6, 8)  # block row: age of sensor 0 at the origin, so the decay shows

plt.rcParams.update({
  'figure.dpi': 150, 'savefig.dpi': 300, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
  'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
  'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.5, 'lines.markersize': 5,
  'savefig.bbox': 'tight', 'savefig.pad_inches': .05,
  'axes.titlelocation': 'left', 'axes.axisbelow': True, 'grid.color': GRID, 'legend.frameon': False, 'pdf.fonttype': 42})


def load(name):
  return json.load(open(os.path.join(ROOT, 'results', name + '.json')))


E2, E3, E10 = [{r['seed']: r for r in load(n)} for n in ['e2_block_position', 'e3_window_oracle', 'e10_decayed_fill']]
E9 = load('e9_beijing')
FIN = {r['seed']: r for r in load('final_step2')['results']}
CMP = {r['seed']: r for r in load('final_compare')['per_seed']}
BINS = [b['bin'].replace('-', '–') for b in E10[940]['kalman']['sensitivity_s0']]
MASKS = [('block', 'Test, block mask'), ('value', 'Test, value mask')]


def vals(rows):
  return [b['value'] for b in rows]


def line(ax, x, y, c, ref=False, marker='o'):
  ax.plot(x, y, color=c, ls=DASH if ref else '-', marker=marker, ms=5.5, mfc='white' if ref else c, mec=c if ref else 'white',
          mew=1.1 if ref else .6, clip_on=False, zorder=3)


def key(label, c=INK2, marker='o', ls='-', open_=False):
  return Line2D([], [], color=c, marker=marker, ms=5.5, ls=ls, mfc='white' if open_ else c, mec=c if open_ else 'white',
                mew=1.1 if open_ else .6, label=label)


def dumbbell(ax, a, b, y, ca, cb):
  ax.plot([a, b], [y, y], color=GRAY, lw=1.5, zorder=2)
  ax.plot(a, y, 'o', ms=7, mfc='white', mec=ca, mew=1.6, zorder=3)
  ax.plot(b, y, 'o', ms=7, mfc=cb, mec='white', mew=.6, zorder=4)


def setup():
  d = load_data(SETUP_SEED)
  r0 = e10.train_acf(d)[0]
  sp = {k: make_split(d, 'dev', k, SETUP_SEED + 20, 'zero') for k in ['scatter', 'block']}
  a_sc, a_bl = sp['scatter']['age_end'][:, 0], sp['block']['age_end'][:, 0]
  ends = sp['block']['ends']
  nat = d['dev_natural_missing'][:, 0]
  ok = (a_sc == 0) & (a_bl >= SETUP_AGE[0]) & (a_bl <= SETUP_AGE[1])
  ok &= np.array([not nat[e - LOOKBACK + 1:e + HORIZON + 1].any() for e in ends])
  last = sp['block']['filled'][ends, 0]
  e = ends[ok][np.argmax(np.abs(last[ok] - d['mean'][0]))]  # biggest pull toward the mean
  t = np.arange(e - LOOKBACK + 1, e + HORIZON + 1)
  x = t - e
  true = d['dev_target'][t]
  fig, axs = plt.subplots(1, 2, figsize=(FULL, FULL * 7 / 21), sharey=True)
  fig.subplots_adjust(left=.07, right=.99, top=.74, bottom=.17, wspace=.06)
  share = {k: [100 * E10[s]['exposure'][k]['share_stale'] for s in SEEDS] for k in sp}
  for ax, (k, name) in zip(axs, [('scatter', 'Scatter mask'), ('block', 'Block mask')]):
    s = sp[k]
    lb = t[:LOOKBACK]
    hid = ~s['valid'][lb, 0]
    fill = s['filled'][lb, 0]
    age = np.minimum(s['age'][lb, 0], e10.MAXLAG).astype(int)
    dec = d['mean'][0] + r0[age] * (fill - d['mean'][0])
    ax.axvspan(.5, HORIZON + .5, color='#f3f3f3', lw=0, zorder=0)
    ax.axhline(d['mean'][0], color=GRAY, lw=1, ls=DASH, zorder=1)
    ax.plot(x, true, color=TRUE, lw=1.5, zorder=1)
    ax.axvline(0, color=INK, lw=1, zorder=2)
    ax.plot(x[:LOOKBACK][~hid], fill[~hid], 'o', ms=5, mfc=INK2, mec='white', mew=.5, zorder=4)
    ax.plot(x[:LOOKBACK][hid], fill[hid], 'o', ms=5.5, mfc='white', mec=BASE, mew=1.3, zorder=4)
    ax.plot(x[:LOOKBACK][hid], dec[hid], 'o', ms=5, mfc=DECAY, mec='white', mew=.5, zorder=5)
    ax.plot(x[-1], true[-1], 'D', ms=6, mfc='white', mec=INK, mew=1.3, zorder=5)
    a0 = int(s['age_end'][np.searchsorted(s['ends'], e), 0])
    ax.set_title(f'{name}: age at the origin {a0}', fontsize=11, pad=4)
    lo, hi = min(share[k]), max(share[k])
    ax.text(.02, .04, f'sensor 0 is 3+ steps old at the origin\nin {lo:.1f}% to {hi:.1f}% of dev windows', transform=ax.transAxes,
            fontsize=9, color=INK2, va='bottom', bbox=CLEAR)
    ax.set_xticks([-23, -16, -8, 0, HORIZON], ['−23', '−16', '−8', 'origin', f'+{HORIZON}'])
    ax.set_xlim(-24, HORIZON + 1)
    ax.grid(axis='y')
  axs[0].set_ylabel(f'Sensor 0, seed {SETUP_SEED}')
  axs[0].text(HORIZON - .2, d['mean'][0], 'train mean', ha='right', va='bottom', fontsize=8.5, color=INK2)
  fig.supxlabel('Step relative to the forecast origin (lookback 24, horizon 6)', fontsize=11, y=.01)
  fig.legend(handles=[key('observed', INK2, ls=''), key('hidden: forward fill', BASE, ls='', open_=True),
                      key('hidden: decayed fill', DECAY, ls=''), Line2D([], [], color=TRUE, lw=1.5, label='true reading'),
                      key('target', INK, 'D', ls='', open_=True)],
             loc='upper center', ncol=5, bbox_to_anchor=(.53, 1.0), columnspacing=1.3, handletextpad=.4, borderpad=0)
  return fig


def diagnosis():
  fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, FULL * 9 / 21), gridspec_kw=dict(width_ratios=[1.05, 1, 1.2]))
  fig.subplots_adjust(left=.07, right=.99, top=.78, bottom=.19, wspace=.38)
  off = [k['offset'] for k in E2[940]['cells'] if k['sensors'] == 's0']
  for s in SEEDS:
    cost = lambda m: [k['delta_mse'][m] for k in E2[s]['cells'] if k['sensors'] == 's0']
    g = cost('gru_scatter')
    line(a, off, cost('kalman'), SEED_COL[s], True, SEED_MARK[s])
    line(a, off, g, SEED_COL[s], marker=SEED_MARK[s])
    a.annotate(f'{g[0]:.3f}', (0, g[0]), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', color=INK2, fontsize=9, bbox=CLEAR)
  a.set(xlabel='Steps from outage end to origin', ylabel='Added MSE', xticks=off, xlim=(-4.8, 16.8), ylim=(-.008, .18), yticks=[0, .05, .10, .15])
  a.set_title('(a) One 8-step outage', pad=20)
  for i, s in enumerate(SEEDS):
    gap = E3[s]['mse_gap']
    f = 1 - gap['kalman_window24'] / gap['gru_scatter']
    b.bar(i, 1 - f, width=.6, color=to_rgba(SEED_COL[s], .2), **BAR)
    b.bar(i, f, bottom=1 - f, width=.6, color=to_rgba(SEED_COL[s], .7), **BAR)
    b.text(i, 1 - f / 2, f'{f:.2f}', ha='center', va='center', weight='bold', fontsize=11)
    b.text(i, 1.03, f"GRU {gap['gru_scatter']:.4f}\nKF {gap['kalman_window24']:.4f}", ha='center', va='bottom', fontsize=8.5,
           color=INK2, linespacing=1.15)
  b.set_xticks(range(3), SEEDS)
  b.set(ylim=(0, 1.24), yticks=[0, .25, .5, .75, 1], ylabel='Share of the GRU gap', xlabel='Data seed')
  b.spines['left'].set_bounds(0, 1)
  b.tick_params(axis='x', length=0)
  b.set_title('(b) Block − scatter gap', pad=20)
  b.legend(handles=[Patch(fc='#8c8c8c', ec='black', lw=.5, label='model failure'), Patch(fc='#e4e4e4', ec='black', lw=.5, label='Kalman loses too')],
           loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2, handlelength=1, handletextpad=.4, columnspacing=.9, borderpad=0)
  for s in SEEDS:
    line(c, range(6), vals(E10[s]['kalman']['sensitivity_s0']), SEED_COL[s], True, SEED_MARK[s])
    line(c, range(6), vals(E10[s]['arms']['gru']['trust']), SEED_COL[s], marker=SEED_MARK[s])
  c.set(xlabel='Age of the last reading (steps)', ylabel='Trust', ylim=(0, .42), yticks=[0, .1, .2, .3, .4])
  c.set_title('(c) Trust, block windows', pad=20)
  c.set_xticks(range(6), BINS)
  for ax in (a, c):
    ax.grid(axis='y')
  fig.legend(handles=[key(f'seed {s}', SEED_COL[s], SEED_MARK[s], '') for s in SEEDS] +
             [Line2D([], [], color=INK2, label='GRU'), Line2D([], [], color=INK2, ls=DASH, label='Kalman filter')],
             loc='lower right', bbox_to_anchor=(.995, .775), ncol=5, columnspacing=1.5, handletextpad=.4, borderpad=0)
  return fig


def test_run():
  fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, FULL * 10 / 21), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
  fig.subplots_adjust(left=.115, right=.99, top=.76, bottom=.13, wspace=.10)
  ys = {}
  for g, (k, _) in enumerate(MASKS):
    for i, s in enumerate(SEEDS):
      ys[k, s] = -(g * 3.8 + i)
  for (k, s), y in ys.items():
    fe = FIN[s]['masks'][k]['fill_error']['stale']
    dumbbell(a, fe['forward']['signed'], fe['decayed']['signed'], y, BASE, DECAY)
    for dy, (m, col) in zip([.24, 0, -.24], [('decay', DECAY), ('mixed', MIXED), ('pipeline', PIPE)]):
      ci = CMP[s]['masks'][k]['methods'][m]['stale']
      b.plot([100 * ci['lo'], 100 * ci['hi']], [y + dy, y + dy], color=col, lw=1.6, zorder=2)
      b.plot(100 * ci['pct'], y + dy, 'o', ms=5, mfc=col, mec='white', mew=.6, zorder=3)
    cv = lambda kind: FIN[s]['conformal']['gru'][kind][k]['coverage_by_group'][2]['mean']
    dumbbell(c, cv('marginal_scatter'), cv('age_aug'), y, BASE, INTERVAL)
  for ax in (a, b, c):
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x')
    ax.set_ylim(-6.6, 1.3)
  for g, (k, name) in enumerate(MASKS):
    a.text(-1.38, -g * 3.8 + .85, name, weight='bold', color=INK2, va='center', fontsize=9.5, bbox=CLEAR)
  a.set_yticks(list(ys.values()), [f"{s}  n={CMP[s]['masks'][k]['n_stale']}" for k, s in ys])
  a.axvline(0, color=INK, lw=.8, zorder=1)
  a.set(xlim=(-1.4, .7), xlabel='Fill − hidden reading')
  for x, ha, t in [(-.05, 'right', 'too low'), (.05, 'left', 'too high')]:
    a.text(x, -2.9, t, ha=ha, va='center', color=INK2, style='italic', fontsize=9, bbox=CLEAR)
  a.set_title('(a) Error of the fill', pad=34)
  a.legend(handles=[key('forward', BASE, ls='', open_=True), key('decayed', DECAY, ls='')],
           loc='lower left', bbox_to_anchor=(-.03, .98), ncol=2, handletextpad=.2, columnspacing=1, borderpad=0)
  b.axvline(0, color=INK, lw=.8, zorder=1)
  b.set(xlim=(-36, 24), xlabel='MSE change vs. age-input GRU (%)')
  b.set_xticks([-30, -15, 0, 15], ['−30', '−15', '0', '+15'])
  for x, ha, t in [(-1.5, 'right', 'better'), (1.5, 'left', 'worse')]:
    b.text(x, -2.9, t, ha=ha, va='center', color=INK2, style='italic', fontsize=9, bbox=CLEAR)
  b.set_title('(b) Change in MSE, 95% CI', pad=34)
  b.legend(handles=[key('decayed fill', DECAY, ls=''), key('mixed training', MIXED, ls=''), key('fill-then-forecast', PIPE, ls='')],
           loc='lower left', bbox_to_anchor=(-.03, .98), ncol=2, handletextpad=.2, columnspacing=1, borderpad=0)
  for v, ls in [(.90, DASH), (.85, DOT)]:
    c.axvline(v, color=GRAY, lw=1.3, ls=ls, zorder=1)
  c.set(xlim=(.72, .98), xlabel='Coverage, target .90')
  c.set_xticks([.75, .80, .85, .90, .95], ['.75', '.80', '.85', '.90', '.95'])
  c.set_title('(c) Coverage of 90% intervals', pad=34)
  c.legend(handles=[key('one quantile', BASE, ls='', open_=True), key('per age bin', INTERVAL, ls='')],
           loc='lower left', bbox_to_anchor=(-.03, .98), ncol=2, handletextpad=.2, columnspacing=1, borderpad=0)
  return fig


def trust_appendix():
  fig, axs = plt.subplots(2, 3, figsize=(FULL, FULL * 9 / 16), sharex=True, sharey=True)
  fig.subplots_adjust(left=.075, right=.99, top=.87, bottom=.105, wspace=.10, hspace=.62)
  for ax, s in zip(axs[0], SEEDS):
    line(ax, range(6), vals(E10[s]['kalman']['sensitivity_s0']), GRAY, True)
    line(ax, range(6), vals(E10[s]['arms']['gru']['trust']), BASE)
    line(ax, range(6), vals(E10[s]['arms']['decay']['trust']), DECAY, marker='s')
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
      (.965, '(a) Synthetic benchmark, dev', [key('starter GRU', BASE), key('GRU, decayed fill', DECAY, 's'),
                                              key('Kalman filter', GRAY, ls=DASH, open_=True)]),
      (.475, '(b) Beijing PM2.5, dev', [key('GRU', BASE), key('ridge reference', GRAY, ls=DASH, open_=True)])]:
    fig.text(.075, y, title, fontsize=12, va='center')
    fig.legend(handles=keys, loc='center right', bbox_to_anchor=(.995, y), ncol=3, columnspacing=1.5, handlelength=2.4, borderpad=0)
  return fig


DRAW = {'fig_setup_scatter_vs_block_fill': setup, 'fig_diagnosis_outage_position_gap_split_trust': diagnosis,
        'fig_test_fill_error_mse_change_coverage': test_run, 'fig_appendix_trust_decayed_fill_and_real_data': trust_appendix}

for fid, draw in DRAW.items():
  fig = draw()
  fig.savefig(os.path.join(OUT, fid + '.pdf'), metadata={'CreationDate': None})
  fig.savefig(os.path.join(OUT, fid + '.jpg'))
  plt.close(fig)
