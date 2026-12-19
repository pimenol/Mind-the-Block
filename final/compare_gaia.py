"""Team comparison on the final test windows, from saved per-window errors.

Reads results/final_errors_{seed}.npz (this repo's frozen run) and Gaia's
f4_errors_{seed}.npz and f4_final.json (fill-then-forecast, frozen run on
branch step1_gaia). Reads no data partition. Checks that Gaia's starter GRU
errors equal ours window by window, then compares every method with the
age-aware starter GRU: % change in MSE, overall and on stale windows, with a
paired moving-block bootstrap interval.

  python final/compare_gaia.py [path to Gaia's research/results]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GAIA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'Mind-the-Block-Gaia/research/results'
SEEDS = [940, 941, 942]
KINDS = ['scatter', 'block', 'value']
LOOKBACK, STALE = 24, 3
BLOCK, DRAWS = 48, 2000
BASE = 'gru_age'
OURS = ['persistence', 'decayed_persistence', 'gru', 'gru_age', 'decay']
THEIRS = {'pipeline': 'pipeline', 'mixed': 'e5_mixed'}


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def block_index(n, rng):
  starts = rng.integers(0, n - BLOCK + 1, (DRAWS, int(np.ceil(n / BLOCK))))
  return (starts[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n]


def change(m, b, sel, idx):
  point = m[sel].sum() / b[sel].sum() - 1
  s = sel[idx]
  boot = (m[idx] * s).sum(1) / (b[idx] * s).sum(1) - 1
  return dict(pct=float(point), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)))


def per_seed(seed):
  o = np.load(ROOT / f'results/final_errors_{seed}.npz')
  g = np.load(GAIA / f'f4_errors_{seed}.npz')
  ends = o['ends']
  assert all(np.array_equal(g[f'{k}_ends'], ends) for k in KINDS)
  diff = 0.
  for k in KINDS:
    assert np.array_equal(g[f'{k}_sensor0_age_at_end'], o[f'{k}_age0'])
    for md, arm in [('zero', 'gru'), ('age', 'gru_age')]:
      ref = o[f'{k}_{arm}']
      diff = max(diff, float(np.abs(g[f'{md}_{k}_e0'] - ref).max() / ref.mean()))
  assert diff < 1e-5, diff
  idx = block_index(len(ends), np.random.default_rng(seed))
  out = dict(seed=seed, n=len(ends), pairing_max_rel_diff=diff, masks={})
  for k in KINDS:
    err = {a: o[f'{k}_{a}'].mean(0) for a in OURS}
    err.update({a: g[f'age_{k}_{b}'].mean(0) for a, b in THEIRS.items()})
    err['kalman'] = o[f'{k}_kalman']
    ok = ends >= LOOKBACK
    stale = ok & (o[f'{k}_age0'] >= STALE)
    every = np.ones(len(ends), bool)
    rows = {}
    for a, e in err.items():
      rows[a] = dict(mse=float(e.mean()), mse_stale=float(e[stale].mean()))
      if a not in (BASE, 'kalman'):
        rows[a]['all'] = change(e, err[BASE], every, idx)
        rows[a]['stale'] = change(e, err[BASE], stale, idx)
    per_init = {a: g[f'age_{k}_{b}'].mean(1).tolist() for a, b in THEIRS.items()}
    out['masks'][k] = dict(n_stale=int(stale.sum()), methods=rows, per_init_mse_gaia=per_init)
  return out


def gaia_fill_bias():
  res = json.loads((GAIA / 'f4_final.json').read_text())['results']
  return {r['seed']: {k: r['fill_bias']['age'][k]['sensor0'] for k in KINDS} for r in res}


if __name__ == '__main__':
  res = [per_seed(s) for s in SEEDS]
  inputs = {p.name: sha(p) for p in [GAIA / f'f4_errors_{s}.npz' for s in SEEDS] + [GAIA / 'f4_final.json']}
  for r in res:
    print('seed', r['seed'], 'pairing', '%.1e' % r['pairing_max_rel_diff'])
    for k, mk in r['masks'].items():
      print('  %-7s stale %d' % (k, mk['n_stale']), ' '.join(
          '%s %+.1f%% [%+.1f,%+.1f] stale %+.1f%%' % (a, 100 * v['all']['pct'], 100 * v['all']['lo'], 100 * v['all']['hi'],
                                                    100 * v['stale']['pct'])
          for a, v in mk['methods'].items() if 'all' in v and a in ('decay', 'pipeline', 'mixed')))
  out = dict(base=BASE, block=BLOCK, draws=DRAWS, gaia_inputs_sha256=inputs, per_seed=res, gaia_fill_bias=gaia_fill_bias())
  (ROOT / 'results/final_compare.json').write_text(json.dumps(out, indent=1))
  print('wrote results/final_compare.json')
