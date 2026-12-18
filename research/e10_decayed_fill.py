"""E10 (H7, H7m): put the age discount into the input.

Decayed fill: the held value of sensor j is pulled toward the train mean by
the train autocorrelation of sensor j at its age,
  fill_j = mean_j + r_j(age) * (last_j - mean_j).
No learned parameters, only past readings. At age 0 it is the starter input.
The GRU is trained on scatter windows only, with the starter budget, inits
and minibatch order. Arms: decay0 (sensor 0 only) and decay (all sensors,
the method frozen for a later final run).

Excess = dev block MSE minus the 24-step window-oracle MSE on the same
windows (as in E7). Trust = forecast change per unit change of the last real
sensor-0 reading, passed through the fill: the step whose held value is k
steps old moves by r_0(k). So it compares with the Kalman sensitivity.

Post-hoc (added after the first run, not registered): a window oracle that
uses sensor 0 only, and the stale excess minus the fresh excess per arm.
They show how much of the stale excess is age-independent model error.
"""
import common
from common import (HORIZON, INITS, LOOKBACK, SEEDS, cached_model, feature_series,
                    get_model, load, make_split, rmse, run_parallel, save,
                    stack_windows, summarize, train_gru)
import numpy as np
import oracle
import e3_window_oracle as e3
import e4_training_masks as e4

MAXLAG = 80
STALE = 3
PROCS = 10
DECAY = {'decay0': [0], 'decay': list(range(6))}
GRU_ARMS = ['gru', 'gru_age', 'decay0', 'decay']
LAGS = [1, 3, 8, 14]


def acf(x, maxlag=MAXLAG):
  # autocorrelation over pairs where both readings are observed
  z = (x - np.nanmean(x)) / np.nanstd(x)
  r = [1.]
  for k in range(1, maxlag + 1):
    a, b = z[:-k], z[k:]
    ok = np.isfinite(a) & np.isfinite(b)
    r.append(float(np.mean(a[ok] * b[ok])))
  return np.array(r)


def train_acf(d):
  return np.stack([acf(d['train_observed'][:, j]) for j in range(6)])


def decay_x(s, d, r, sensors, mode='zero'):
  filled = s['filled'].copy()
  a = np.minimum(s['age'], MAXLAG).astype(int)
  for j in sensors:
    filled[:, j] = d['mean'][j] + r[j][a[:, j]] * (filled[:, j] - d['mean'][j])
  series = feature_series(filled, s['valid'], s['age'], d['mean'], d['std'], mode)
  return stack_windows(series, s['ends'])


def arm_model(d, seed, arm, init, r):
  if arm == 'gru':
    return get_model(d, seed, 'scatter', 'zero', init)
  if arm == 'gru_age':
    return get_model(d, seed, 'scatter', 'age', init)

  def build():
    s = make_split(d, 'train', 'scatter', seed + 10, 'zero')
    return train_gru(decay_x(s, d, r, DECAY[arm]), s['y'], seed, init)
  return cached_model(f'{seed}_scatter_zero_{init}_{arm}', build)


def warm(seed, arm, init):
  d = load(seed)
  arm_model(d, seed, arm, init, train_acf(d))


def trust(model, x, age0, r0):
  k = np.arange(x.shape[1])[None] - (x.shape[1] - 1 - age0)[:, None]
  xp = x.copy()
  xp[:, :, 0] += e4.DELTA * np.where(k >= 0, r0[np.clip(k, 0, MAXLAG)], 0.)
  return (model.predict(xp) - model.predict(x)) / e4.DELTA


def exposure(s, ok):
  a0 = s['age_end'][:, 0].astype(int)
  st = ok & (a0 >= STALE)
  return dict(n=int(ok.sum()), n_stale=int(st.sum()), share_stale=float(st.sum() / ok.sum()),
              distinct_outages=int(len(np.unique((s['ends'] - a0)[st]))),
              age0_mean=float(a0[ok].mean()), obs_count_s0_mean=float(s['obs_count'][ok, 0].mean()))


def per_seed(seed):
  d = load(seed)
  std0 = d['std'][0]
  m, _ = oracle.recover(seed)
  r = train_acf(d)
  sp = {k: {md: make_split(d, 'dev', k, seed + 20, md) for md in ['zero', 'age']} for k in ['scatter', 'block']}
  sS, sB = sp['scatter']['zero'], sp['block']['zero']
  assert np.array_equal(sS['ends'], sB['ends'])
  a0B = sB['age_end'][:, 0].astype(int)
  ok = sB['ends'] >= LOOKBACK
  stale, fresh = ok & (a0B >= STALE), ok & (a0B == 0)
  y_raw = d['dev_target'][sB['ends'] + HORIZON]
  kf = {k: ((e3.window_kf(sp[k]['zero'], m) - y_raw) / std0) ** 2 for k in sp}
  use = np.ones((len(sB['ends']), LOOKBACK, 6), bool)
  use[:, :, 1:] = False
  kf_s0 = ((e3.window_kf(sB, m, use) - y_raw) / std0) ** 2

  def x_for(kind, arm):
    if arm == 'gru_age':
      return sp[kind]['age']['x']
    if arm in DECAY:
      return decay_x(sp[kind]['zero'], d, r, DECAY[arm])
    return sp[kind]['zero']['x']

  def point(kind, arm):
    s = sp[kind]['zero']
    if arm == 'persistence':
      return s['persistence']
    a0 = s['age_end'][:, 0].astype(int)
    return r[0][np.minimum(a0 + HORIZON, MAXLAG)] * s['persistence']

  def scores(eS, eB):
    # eS, eB: list of per-window squared errors (normalized), one per init
    rS = [float(np.sqrt(e.mean()) * std0) for e in eS]
    rB = [float(np.sqrt(e.mean()) * std0) for e in eB]
    ex_st = [float((e - kf['block'])[stale].mean() * std0 ** 2) for e in eB]
    ex_fr = [float((e - kf['block'])[fresh].mean() * std0 ** 2) for e in eB]
    mS, mB = np.mean(eS, 0), np.mean(eB, 0)
    gap = float((mB - mS)[ok].mean() * std0 ** 2)
    kf_gap = float((kf['block'] - kf['scatter'])[ok].mean() * std0 ** 2)
    return dict(rmse_scatter=summarize(rS), rmse_block=summarize(rB), gap=summarize(np.array(rB) - np.array(rS)),
                per_init_gap=(np.array(rB) - np.array(rS)).tolist(), mse_gap=gap, excess_share=(gap - kf_gap) / gap,
                excess_stale=summarize(ex_st), excess_fresh=summarize(ex_fr), per_init_excess_stale=ex_st,
                mse_stale_block=float(mB[stale].mean() * std0 ** 2), mse_fresh_block=float(mB[fresh].mean() * std0 ** 2))

  out = dict(seed=seed, arms={},
             acf={f's{j}': {str(k): float(r[j][k]) for k in LAGS} for j in range(6)},
             exposure=dict(scatter=exposure(sS, ok), block=exposure(sB, ok)),
             kalman=dict(rmse_scatter=float(np.sqrt(kf['scatter'][ok].mean()) * std0),
                         rmse_block=float(np.sqrt(kf['block'][ok].mean()) * std0),
                         mse_gap=float((kf['block'] - kf['scatter'])[ok].mean() * std0 ** 2),
                         mse_stale_block=float(kf['block'][stale].mean() * std0 ** 2),
                         mse_fresh_block=float(kf['block'][fresh].mean() * std0 ** 2),
                         mse_stale_block_s0only=float(kf_s0[stale].mean() * std0 ** 2),
                         mse_fresh_block_s0only=float(kf_s0[fresh].mean() * std0 ** 2),
                         sensitivity_s0=e4.by_bin(e4.kalman_sensitivity(seed, d, sB, m), a0B)))
  for arm in ['persistence', 'decayed_persistence']:
    eS = [(point('scatter', arm) - sS['y']) ** 2]
    eB = [(point('block', arm) - sB['y']) ** 2]
    out['arms'][arm] = scores(eS, eB)
  ones = np.ones(MAXLAG + 1)
  for arm in GRU_ARMS:
    models = [arm_model(d, seed, arm, i, r) for i in INITS]
    xS, xB = x_for('scatter', arm), x_for('block', arm)
    eS = [(mm.predict(xS) - sS['y']) ** 2 for mm in models]
    eB = [(mm.predict(xB) - sB['y']) ** 2 for mm in models]
    r0 = r[0] if arm in DECAY else ones
    t = np.mean([trust(mm, xB, a0B, r0) for mm in models], 0)
    out['arms'][arm] = dict(scores(eS, eB), trust=e4.by_bin(t, a0B))
  base = out['arms']['gru']['excess_stale']['mean']
  spec = out['arms']['gru']['excess_stale']['mean'] - out['arms']['gru']['excess_fresh']['mean']
  for a in out['arms'].values():
    a['removed'] = 1 - a['excess_stale']['mean'] / base
    a['stale_minus_fresh'] = a['excess_stale']['mean'] - a['excess_fresh']['mean']
    a['removed_stale_minus_fresh'] = 1 - a['stale_minus_fresh'] / spec
  return out


if __name__ == '__main__':
  run_parallel(warm, [(s, a, i) for s in SEEDS for a in GRU_ARMS for i in INITS], procs=PROCS)
  res = run_parallel(per_seed, [(s,) for s in SEEDS])
  for r in res:
    k = r['kalman']
    print('seed', r['seed'], 'exposure block', r['exposure']['block'], 'acf s0', r['acf']['s0'])
    print('   kalman rmseS %.4f rmseB %.4f stale mse %.4f' % (k['rmse_scatter'], k['rmse_block'], k['mse_stale_block']),
          'sens', [None if b['value'] is None else round(b['value'], 2) for b in k['sensitivity_s0']])
    for arm, a in r['arms'].items():
      print('  %-20s rmseS %.4f rmseB %.4f gap %+.4f share %.2f excess stale %.4f [%.4f,%.4f] fresh %.4f removed %+.2f' % (
          arm, a['rmse_scatter']['mean'], a['rmse_block']['mean'], a['gap']['mean'], a['excess_share'],
          a['excess_stale']['mean'], a['excess_stale']['min'], a['excess_stale']['max'], a['excess_fresh']['mean'],
          a['removed']), 'trust', [None if b['value'] is None else round(b['value'], 2) for b in a.get('trust', [])])
  save('e10_decayed_fill.json', res)
