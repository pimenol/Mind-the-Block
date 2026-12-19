"""Final test of Step 2. Run once, after the freeze (tag freeze-step2).

This is the only code that reads the test partition. Nothing is trained:
every model is loaded from results/models and checked against
final/frozen_models.sha256 before and after the run. The protocol and the
registered predictions are in research/HYPOTHESES.md ("Final run").

  python final/final_step2.py --dry   # same code on dev (scatter, block), checked against E10
  python final/final_step2.py         # the test run: scatter, block, value masks

Writes results/final_step2.json and results/final_errors_{seed}.npz
(per-window squared errors in original units, for paired comparisons).
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))

import common  # noqa: E402
from common import HORIZON, INITS, LOOKBACK, SEEDS, make_split, run_parallel, save, summarize  # noqa: E402
import json  # noqa: E402
import numpy as np  # noqa: E402
import oracle  # noqa: E402
import starter  # noqa: E402
import e3_window_oracle as e3  # noqa: E402
import e4_training_masks as e4  # noqa: E402
import e10_decayed_fill as e10  # noqa: E402
import e11_age_conformal as e11  # noqa: E402

DRY = '--dry' in sys.argv
PART = 'dev' if DRY else 'test'
KINDS = ['scatter', 'block'] if DRY else ['scatter', 'block', 'value']
oracle.OFFSET.setdefault('test', 3800)  # generate_data: train 2800, dev 1000, then test
STALE = e10.STALE
POINT_ARMS = ['persistence', 'decayed_persistence']
ARMS = POINT_ARMS + e10.GRU_ARMS
HASHES = Path(__file__).parent / 'frozen_models.sha256'


def verify_frozen():
  for line in HASHES.read_text().split('\n'):
    if line:
      h, name = line.split()
      path = common.MODELS / name
      assert path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == h, name


def load_all(seed):
  d = common.load(seed)
  with np.load(ROOT / f'data/synthetic_{seed}.npz') as z:
    d.update({k: z[k] for k in z.files if k.startswith(PART + '_')})
  return d


def kalman_sensitivity(s, m):
  # e4.kalman_sensitivity with the partition offset as a parameter
  means, covs, t, c = oracle.kalman_states(s['raw'], m, PART)
  age0 = s['age_end'][:, 0].astype(int)
  starts = s['ends'] - age0
  ok = starts >= 1
  use = np.ones((ok.sum(), int(age0[ok].max()) + 1, 6), bool)
  bump = np.zeros((ok.sum(), 6))
  bump[:, 0] = 1.
  base, _ = oracle.batched_restart(means, covs, t, c, s['raw'], m, starts[ok], s['ends'][ok], use)
  pert, _ = oracle.batched_restart(means, covs, t, c, s['raw'], m, starts[ok], s['ends'][ok], use, bump=bump)
  out = np.full(len(age0), np.nan)
  out[ok] = pert - base
  return out


def fill_error(d, s, r, sel):
  # signed and squared error of the held sensor-0 value at the origin against the pre-mask reading
  e = s['ends'][sel]
  truth = d[PART + '_observed'][e, 0]
  ff = s['filled'][e, 0]
  a0 = np.minimum(s['age_end'][sel, 0], e10.MAXLAG).astype(int)
  dec = d['mean'][0] + r[0][a0] * (ff - d['mean'][0])
  ok = np.isfinite(truth)
  out = dict(n=int(ok.sum()))
  for name, v in [('forward', ff), ('decayed', dec)]:
    out[name] = dict(signed=float((v - truth)[ok].mean()), mse=float(((v - truth)[ok] ** 2).mean()))
  return out


def per_seed(seed):
  d = load_all(seed)
  std0 = d['std'][0]
  m, _ = oracle.recover(seed)
  r = e10.train_acf(d)
  for arm in e10.GRU_ARMS:
    for i in INITS:
      name = {'gru': f'{seed}_scatter_zero_{i}', 'gru_age': f'{seed}_scatter_age_{i}'}.get(arm, f'{seed}_scatter_zero_{i}_{arm}')
      assert (common.MODELS / f'{name}.npz').exists(), name  # never train here
  nets = {arm: [e10.arm_model(d, seed, arm, i, r) for i in INITS] for arm in e10.GRU_ARMS}
  sp = {k: {md: make_split(d, PART, k, seed + 20, md) for md in ['zero', 'age']} for k in KINDS}
  ends = sp['scatter']['zero']['ends']
  assert all(np.array_equal(sp[k][md]['ends'], ends) for k in KINDS for md in sp[k])
  ok = ends >= LOOKBACK
  y_raw = d[PART + '_target'][ends + HORIZON]
  out = dict(seed=seed, part=PART, kinds=KINDS, n_windows=len(ends), masks={}, conformal={})
  saved = dict(ends=ends)

  def x_for(k, arm):
    if arm == 'gru_age':
      return sp[k]['age']['x']
    if arm in e10.DECAY:
      return e10.decay_x(sp[k]['zero'], d, r, e10.DECAY[arm])
    return sp[k]['zero']['x']

  for k in KINDS:
    s = sp[k]['zero']
    a0 = s['age_end'][:, 0].astype(int)
    stale, fresh = ok & (a0 >= STALE), ok & (a0 == 0)
    kf = ((e3.window_kf(s, m, split=PART) - y_raw) / std0) ** 2
    errs = {'persistence': [(s['persistence'] - s['y']) ** 2],
            'decayed_persistence': [(r[0][np.minimum(a0 + HORIZON, e10.MAXLAG)] * s['persistence'] - s['y']) ** 2]}
    trust = {}
    for arm in e10.GRU_ARMS:
      x = x_for(k, arm)
      errs[arm] = [(net.predict(x) - s['y']) ** 2 for net in nets[arm]]
      r0 = r[0] if arm in e10.DECAY else np.ones(e10.MAXLAG + 1)
      trust[arm] = e4.by_bin(np.mean([e10.trust(net, x, a0, r0) for net in nets[arm]], 0), a0)
    res = dict(exposure=e10.exposure(s, ok), arms={},
               kalman=dict(rmse=float(np.sqrt(kf.mean()) * std0), mse_stale=float(kf[stale].mean() * std0 ** 2),
                           mse_fresh=float(kf[fresh].mean() * std0 ** 2),
                           sensitivity_s0=e4.by_bin(kalman_sensitivity(s, m), a0)),
               fill_error=dict(held=fill_error(d, s, r, ok & (a0 >= 1)), stale=fill_error(d, s, r, stale)))
    for arm in ARMS:
      e = np.asarray(errs[arm])
      mse = lambda sel: [float(v[sel].mean() * std0 ** 2) for v in e]
      ex = lambda sel: [float((v - kf)[sel].mean() * std0 ** 2) for v in e]
      rmse = np.sqrt(mse(np.ones(len(ends), bool)))
      res['arms'][arm] = dict(rmse=summarize(rmse), per_init_rmse=rmse.tolist(),
                              mse_stale=summarize(mse(stale)), mse_fresh=summarize(mse(fresh)),
                              excess_stale=summarize(ex(stale)), excess_fresh=summarize(ex(fresh)),
                              trust=trust.get(arm))
      saved[f'{k}_{arm}'] = e * std0 ** 2
    base = res['arms']['gru']['excess_stale']['mean']
    for a in res['arms'].values():
      a['removed'] = 1 - a['excess_stale']['mean'] / base
    saved[f'{k}_kalman'] = kf * std0 ** 2
    saved[f'{k}_age0'] = a0
    out['masks'][k] = res

  # conformal: calibrate each init on all dev windows, score on the evaluation windows
  cal_s = {k: e11.split_from_mask(d, e11.get_mask(d['dev_observed'], kind, seed + off))
           for k, (kind, off) in e11.CAL.items()}
  every = np.ones(len(cal_s['scatter']['ends']), bool)
  out['n_cal'] = {k: [int((e11.group_of(s['age_end'][:, 0]) == g).sum()) for g in range(len(e11.GROUPS))]
                  for k, s in cal_s.items()}
  for model in e11.MODELS:
    def inputs(s):
      return e10.decay_x(s, d, r, e10.DECAY['decay']) if model == 'decay' else s['x']
    per_init, qs_all = [], []
    for net in nets[model]:
      cal = {k: (np.abs(net.predict(inputs(s)) - s['y']), e11.group_of(s['age_end'][:, 0])) for k, s in cal_s.items()}
      qs = e11.calibrate(cal, every)
      qs_all.append(qs)
      row = {arm: {} for arm in e11.ARMS}
      for k in KINDS:
        s = sp[k]['zero']
        a = s['age_end']
        res_k = np.abs(net.predict(inputs(s)) - s['y'])
        for arm in e11.ARMS:
          row[arm][k] = e11.score(qs[arm], res_k, e11.group_of(a[:, 0]), (a[:, 0] == 0) & (a[:, 1:].max(1) >= 3))
      per_init.append(row)

    def cov(arm, k, sel=lambda p: np.ones(len(p['cov']), bool)):
      vals = [p[arm][k]['cov'][sel(p[arm][k])].mean() if sel(p[arm][k]).any() else np.nan for p in per_init]
      return summarize(vals)

    res_model = {}
    for arm in e11.ARMS:
      res_arm = dict(q=[float(np.mean([q[arm][g] for q in qs_all]) * std0) for g in range(len(e11.GROUPS))])
      for k in KINDS:
        w = [p[arm][k]['width'] for p in per_init]
        res_arm[k] = dict(
            coverage=cov(arm, k),
            coverage_by_group=[cov(arm, k, lambda p, g=g: p['grp'] == g) for g in range(len(e11.GROUPS))],
            coverage_others_stale=cov(arm, k, lambda p: p['others']),
            n_by_group=[int((per_init[0][arm][k]['grp'] == g).sum()) for g in range(len(e11.GROUPS))],
            n_others_stale=int(per_init[0][arm][k]['others'].sum()),
            width=float(np.nanmean([np.nanmean(x) for x in w]) * std0),
            width_by_group=[float(np.nanmean([np.nanmean(x[p[arm][k]['grp'] == g]) for x, p in zip(w, per_init)]) * std0)
                            for g in range(len(e11.GROUPS))],
            n_infinite=int(sum(np.isnan(x).sum() for x in w)))
      res_model[arm] = res_arm
    out['conformal'][model] = res_model

  # starter check: init 0 of the scatter GRUs is the starter's own run
  st = starter.run(seed, False, not DRY)
  out['starter'] = st['results']
  for rec in st['results']:
    arm = 'gru_age' if rec['age_input'] else 'gru'
    got = out['masks'][rec['condition']]['arms']
    assert abs(got[arm]['per_init_rmse'][0] - rec['rmse']) < 1e-6, (seed, rec, got[arm]['per_init_rmse'][0])
    assert abs(got['persistence']['rmse']['mean'] - rec['persistence_rmse']) < 1e-6, (seed, rec)
  if not DRY:
    np.savez_compressed(common.RESULTS / f'final_errors_{seed}.npz', **saved)
  return out


def verdicts(res):
  rows = []
  for o in res:
    b = o['masks']['block']
    v = o['masks'].get('value')
    c = o['conformal']['gru']
    row = dict(seed=o['seed'],
               T7=b['arms']['decay']['mse_stale']['mean'] < b['arms']['gru']['mse_stale']['mean'],
               T7m=b['arms']['decay']['trust'][-1]['value'] < .15,
               TC1=c['marginal_scatter']['block']['coverage_by_group'][2]['mean'] < .85,
               TC2_stale=c['age_aug']['block']['coverage_by_group'][2]['mean'] >= .85,
               TC2_overall=all(.87 <= c['age_aug'][k]['coverage']['mean'] <= .93 for k in ['scatter', 'block']))
    if v is not None:
      gain = {k: o['masks'][k]['arms']['gru']['mse_stale']['mean'] - o['masks'][k]['arms']['decay']['mse_stale']['mean']
              for k in ['block', 'value']}
      row['L1_gain'] = gain
      row['L1_ratio'] = gain['value'] / gain['block'] if gain['block'] > 0 else None
      row['L1'] = None if row['L1_ratio'] is None else row['L1_ratio'] <= .5
      row['L2'] = (c['age_aug']['value']['coverage_by_group'][2]['mean'] < .85 and
                   c['age_aug']['block']['coverage_by_group'][2]['mean'] >= .85)
    rows.append(row)
  out = dict(per_seed=rows)
  for key in ['T7', 'T7m', 'TC1', 'L2']:
    if key in rows[0]:
      out[key] = sum(r[key] for r in rows) >= 2
  # TC2 is falsified by either condition failing in 2 of 3 seeds
  out['TC2'] = all(sum(not r[key] for r in rows) < 2 for key in ['TC2_stale', 'TC2_overall'])
  if 'L1' in rows[0]:
    testable = [r['L1'] for r in rows if r['L1'] is not None]
    out['L1'] = None if len(testable) < 2 else sum(not t for t in testable) < 2
  return out


def check_dry(res):
  # the dev run must give back the E10 numbers
  e10r = {o['seed']: o for o in json.loads((common.RESULTS / 'e10_decayed_fill.json').read_text())}
  for o in res:
    ref = e10r[o['seed']]
    for arm in ARMS:
      for k in KINDS:
        assert abs(o['masks'][k]['arms'][arm]['rmse']['mean'] - ref['arms'][arm][f'rmse_{k}']['mean']) < 1e-7, (arm, k)
      assert abs(o['masks']['block']['arms'][arm]['excess_stale']['mean'] - ref['arms'][arm]['excess_stale']['mean']) < 1e-7
      if arm in e10.GRU_ARMS:
        for a, b in zip(o['masks']['block']['arms'][arm]['trust'], ref['arms'][arm]['trust']):
          assert a['value'] is None or abs(a['value'] - b['value']) < 1e-7, arm
    for a, b in zip(o['masks']['block']['kalman']['sensitivity_s0'], ref['kalman']['sensitivity_s0']):
      assert a['value'] is None or abs(a['value'] - b['value']) < 1e-7
  print('dry run matches E10 on dev')


if __name__ == '__main__':
  verify_frozen()
  res = run_parallel(per_seed, [(s,) for s in SEEDS])
  verify_frozen()
  for o in res:
    print('seed', o['seed'], PART, 'windows', o['n_windows'])
    for k in KINDS:
      mk = o['masks'][k]
      print('  %-7s stale %d (%d outages) kalman %.4f' % (k, mk['exposure']['n_stale'], mk['exposure']['distinct_outages'],
                                                          mk['kalman']['rmse']),
            ' '.join('%s %.4f' % (a, mk['arms'][a]['rmse']['mean']) for a in ARMS))
      c = o['conformal']['gru']
      print('          cov 3+ marg %.3f age_aug %.3f | overall age_aug %.3f' % (
          c['marginal_scatter'][k]['coverage_by_group'][2]['mean'], c['age_aug'][k]['coverage_by_group'][2]['mean'],
          c['age_aug'][k]['coverage']['mean']))
  if DRY:
    check_dry(res)
  else:
    v = verdicts(res)
    print(json.dumps(v, indent=1))
    save('final_step2.json', dict(results=res, verdicts=v))
