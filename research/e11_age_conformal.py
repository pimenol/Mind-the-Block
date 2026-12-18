"""E11 (C1-C3): age-conditional split conformal on frozen forecasters.

Score = |y - forecast| of a frozen model (normalized units). One quantile
for all windows (marginal) or one per sensor-0 age bin at the origin
(0, 1-2, 3+). Target coverage 1 - ALPHA.

Calibration and evaluation use the two halves of dev in time: fold A has
windows whose target is before step SPLIT, fold B windows that start at
SPLIT or later, so they share no reading and no target. Calibrate on A,
evaluate on B, then the reverse, and pool.

Calibration pools: 'scatter' (the training pattern) and 'aug' (the same
windows under scatter, and under outages of length 4 and 16 that remove
25% per sensor, as impose does with length 8). Evaluation: scatter and the
8-step block mask (seed+20), so the block pattern is never calibrated on.
Extra block draws (seed+400+k) give more distinct outages for the stale bin.

Each init of each model is calibrated and scored separately; coverage is
then averaged over inits inside the seed.
"""
import common
from common import (HORIZON, INITS, LOOKBACK, SEEDS, ends_for, feature_series,
                    fill_age, load, run_parallel, save, stack_windows, summarize)
import numpy as np
from starter import impose
import e10_decayed_fill as e10

ALPHA = .1
SPLIT = 500
GROUPS = [(0, 0), (1, 2), (3, 10**6)]
GROUP_LABELS = ['0', '1-2', '3+']
CAL = {'scatter': ('scatter', 30), 'out4': (4, 31), 'out16': (16, 32)}
EXTRA = 10
MODELS = ['gru', 'decay']
ARMS = ['marginal_scatter', 'marginal_aug', 'age_scatter', 'age_aug']


def outage_mask(observed, length, seed, rate=.25):
  """starter.impose block branch with a block length other than 8."""
  rng = np.random.default_rng(seed)
  mask = np.zeros(observed.shape, bool)
  n = len(observed)
  for j in range(observed.shape[1]):
    count = int(rate * np.isfinite(observed[:, j]).sum())
    blocks = rng.permutation(int(np.ceil(n / length)))
    order = np.concatenate([np.arange(b * length, min((b + 1) * length, n)) for b in blocks])
    mask[order[np.isfinite(observed[order, j])][:count], j] = True
  return mask


def get_mask(obs, kind, seed):
  return impose(obs, kind, seed)[1] if isinstance(kind, str) else outage_mask(obs, kind, seed)


def split_from_mask(d, mask, mode='zero'):
  """make_split on dev with a given artificial mask."""
  raw = d['dev_observed'].copy()
  raw[mask] = np.nan
  mean, std = d['mean'], d['std']
  filled, valid, age = fill_age(raw, mean)
  ends = ends_for(len(raw))
  ends = ends[~d['dev_natural_missing'][ends + HORIZON, 0]]
  x = stack_windows(feature_series(filled, valid, age, mean, std, mode), ends)
  y = (d['dev_target'][ends + HORIZON] - mean[0]) / std[0]
  return dict(x=x, y=y, ends=ends, filled=filled, valid=valid, age=age, age_end=age[ends])


def group_of(age0):
  g = np.zeros(len(age0), int)
  for i, (lo, hi) in enumerate(GROUPS):
    g[(age0 >= lo) & (age0 <= hi)] = i
  return g


def qhat(scores):
  n = len(scores)
  k = int(np.ceil((n + 1) * (1 - ALPHA)))
  return np.inf if k > n else float(np.sort(scores)[k - 1])


def thresholds(res, grp, by_age):
  if not by_age:
    return np.full(len(GROUPS), qhat(res))
  return np.array([qhat(res[grp == g]) for g in range(len(GROUPS))])


def calibrate(cal, fold):
  """cal: {pool name: (res, grp)} on all windows; returns {arm: q per group}."""
  sc = cal['scatter']
  aug = [np.concatenate([cal[k][i][fold] for k in CAL]) for i in (0, 1)]
  return {'marginal_scatter': thresholds(sc[0][fold], sc[1][fold], False),
          'marginal_aug': thresholds(*aug, False),
          'age_scatter': thresholds(sc[0][fold], sc[1][fold], True),
          'age_aug': thresholds(*aug, True)}


def score(q, res, grp, others):
  qi = q[grp]
  cov = res <= qi
  fin = np.isfinite(qi)
  return dict(cov=cov, width=np.where(fin, 2 * qi, np.nan), grp=grp, others=others)


def per_seed(seed):
  d = load(seed)
  std0 = d['std'][0]
  r = e10.train_acf(d)
  obs = d['dev_observed']
  cal_s = {k: split_from_mask(d, get_mask(obs, kind, seed + off)) for k, (kind, off) in CAL.items()}
  ev_s = {k: split_from_mask(d, get_mask(obs, k, seed + 20)) for k in ['scatter', 'block']}
  ev_s.update({f'block{k}': split_from_mask(d, get_mask(obs, 'block', seed + 400 + k)) for k in range(EXTRA)})
  ends = cal_s['scatter']['ends']
  assert all(np.array_equal(s['ends'], ends) for s in list(cal_s.values()) + list(ev_s.values()))
  folds = [ends + HORIZON < SPLIT, ends - LOOKBACK + 1 >= SPLIT]

  out = dict(seed=seed, alpha=ALPHA, n_fold=[int(f.sum()) for f in folds], n_cal={}, exposure={}, models={})
  for k, s in list(cal_s.items()) + list(ev_s.items()):
    g = group_of(s['age_end'][:, 0])
    out['n_cal' if k in CAL else 'exposure'][k] = [[int((g[f] == i).sum()) for i in range(len(GROUPS))] for f in folds]
  for k in ['scatter', 'block']:
    a0 = ev_s[k]['age_end'][:, 0].astype(int)
    st = (folds[0] | folds[1]) & (a0 >= 3)
    out['exposure'][k + '_stale'] = dict(windows=int(st.sum()), distinct_outages=int(len(np.unique((ends - a0)[st]))))
  outages = set()
  for k in range(EXTRA):
    a0 = ev_s[f'block{k}']['age_end'][:, 0].astype(int)
    st = (folds[0] | folds[1]) & (a0 >= 3)
    outages |= {(k, int(e)) for e in np.unique((ends - a0)[st])}
  out['exposure']['extra_stale'] = dict(draws=EXTRA, distinct_outages=len(outages))

  def inputs(s, model):
    return e10.decay_x(s, d, r, e10.DECAY['decay']) if model == 'decay' else s['x']

  for model in MODELS:
    per_init = []
    for init in INITS:
      net = e10.arm_model(d, seed, model, init, r)
      resid = {}
      for k, s in list(cal_s.items()) + list(ev_s.items()):
        a = s['age_end']
        resid[k] = (np.abs(net.predict(inputs(s, model)) - s['y']), group_of(a[:, 0]),
                    (a[:, 0] == 0) & (a[:, 1:].max(1) >= 3))
      cal = {k: resid[k][:2] for k in CAL}
      rows = {arm: {k: [] for k in ev_s} for arm in ARMS}
      for fc, fe in [(0, 1), (1, 0)]:
        qs = calibrate(cal, folds[fc])
        for arm in ARMS:
          for k in ev_s:
            res, grp, oth = resid[k]
            f = folds[fe]
            rows[arm][k].append(score(qs[arm], res[f], grp[f], oth[f]))
      per_init.append({arm: {k: {key: np.concatenate([p[key] for p in v]) for key in v[0]}
                             for k, v in by_mask.items()} for arm, by_mask in rows.items()})

    def cov_summary(arm, keys, sel=lambda p: np.ones(len(p['cov']), bool)):
      vals = []
      for p in per_init:
        c = np.concatenate([p[arm][k]['cov'][sel(p[arm][k])] for k in keys])
        vals.append(c.mean() if len(c) else np.nan)
      return summarize(vals)

    res_model = {}
    for arm in ARMS:
      res_arm = {}
      for k in ['scatter', 'block']:
        w = [p[arm][k]['width'] for p in per_init]
        res_arm[k] = dict(
            coverage=cov_summary(arm, [k]),
            coverage_by_group=[cov_summary(arm, [k], lambda p, i=i: p['grp'] == i) for i in range(len(GROUPS))],
            coverage_others_stale=cov_summary(arm, [k], lambda p: p['others']),
            n_others_stale=int(per_init[0][arm][k]['others'].sum()),
            width=float(np.nanmean([np.nanmean(x) for x in w]) * std0),
            width_by_group=[float(np.nanmean([np.nanmean(x[p[arm][k]['grp'] == i]) for x, p in zip(w, per_init)]) * std0)
                            for i in range(len(GROUPS))],
            n_infinite=int(sum(np.isnan(x).sum() for x in w)))
      extra = [f'block{k}' for k in range(EXTRA)]
      res_arm['extra_blocks'] = dict(coverage=cov_summary(arm, extra),
                                     coverage_stale=cov_summary(arm, extra, lambda p: p['grp'] == 2))
      res_model[arm] = res_arm
    out['models'][model] = res_model
  return out


if __name__ == '__main__':
  # warm the E10 cache (no-op when E10 has run)
  run_parallel(e10.warm, [(s, a, i) for s in SEEDS for a in MODELS for i in INITS], procs=e10.PROCS)
  res = run_parallel(per_seed, [(s,) for s in SEEDS])
  for r in res:
    print('seed', r['seed'], 'folds', r['n_fold'], 'n_cal', r['n_cal'], 'stale exposure', r['exposure']['block_stale'],
          r['exposure']['extra_stale'])
    for model, arms in r['models'].items():
      for arm, a in arms.items():
        print('  %-6s %-17s' % (model, arm), ' '.join(
            '%s cov %.3f [%s] others %.2f (n=%d) width %.3f [%s] inf %d |' % (
                k, a[k]['coverage']['mean'], ' '.join('%.2f' % g['mean'] for g in a[k]['coverage_by_group']),
                a[k]['coverage_others_stale']['mean'], a[k]['n_others_stale'], a[k]['width'],
                ' '.join('%.2f' % w for w in a[k]['width_by_group']), a[k]['n_infinite'])
            for k in ['scatter', 'block']),
            'extra stale %.3f' % a['extra_blocks']['coverage_stale']['mean'])
  save('e11_age_conformal.json', res)
