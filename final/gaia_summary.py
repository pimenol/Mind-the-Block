"""Copy the numbers of Gaia's fill-then-forecast work (branch step1_gaia) into
results/gaia_summary.json, so the one-page report builds from this repository.

Reads Gaia's saved result files only (exploration E0-E5, filler F1, dev F3,
test F4, doubled budget F5), including RMSE by sensor-0 age. Age-input mode, as Gaia's primary arm. Nothing is
trained or rerun. Run: python final/gaia_summary.py"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAIA = ROOT / 'Mind-the-Block-Gaia/research/results'
OUT = ROOT / 'results/gaia_summary.json'
FILES = ['e0_baseline', 'e2_sensor_outage', 'e3_mask_swap', 'e4_context_length', 'e5_training_masks',
         'f1_filler', 'f3_evaluate', 'f4_final', 'f5_budget']
MODE = 'age'
SWAP = 4  # e3: last steps made scatter-like


def load(name):
  return json.loads((GAIA / f'{name}.json').read_text())


def by_seed(rows):
  return {r['seed']: r for r in rows}


def change(d):
  return {'pct': d['pct_change_mse'], 'lo': d['ci95'][0], 'hi': d['ci95'][1]}


J = {n: load(n) for n in FILES}
E0, E2, E3, E4, E5, F1, F5 = (by_seed(J[n]) for n in ['e0_baseline', 'e2_sensor_outage', 'e3_mask_swap',
                                                      'e4_context_length', 'e5_training_masks', 'f1_filler', 'f5_budget'])
F3, F4 = by_seed(J['f3_evaluate']['results']), by_seed(J['f4_final']['results'])

per_seed = []
for s in sorted(E0):
  m = E0[s]['models']
  gap = {k: m[k]['block']['mse'] - m[k]['scatter']['mse'] for k in ['gru_age', 'gru_zero', 'persistence']}
  e2 = {(c['sensor'], c['position']): c['delta_mse'] for c in E2[s]['conditions']['gru_' + MODE]}
  e3 = E3[s]['directions']['forward']['models']['gru_' + MODE]['all_windows']
  e5 = {(r['train_mask'], r['eval_mask'], r['subset']): r['mse'] for r in E5[s]['rows'] if r['mode'] == MODE}
  f1 = F1[s]['modes'][MODE]['dev']
  f3, f4 = F3[s]['modes'][MODE], F4[s]['modes'][MODE]
  bias = F4[s]['fill_bias'][MODE]['value']['all_sensors']
  per_seed.append({
      'seed': s,
      'e0': {'rmse_scatter': m['gru_age']['scatter']['rmse'], 'rmse_block': m['gru_age']['block']['rmse'],
             'gap_age': gap['gru_age'], 'gap_zero': gap['gru_zero'], 'gap_persistence': gap['persistence']},
      'e2': {'s0_recent': e2[0, 'recent'], 'others_recent_max': max(e2[k, 'recent'] for k in range(1, 6)),
             'early_max_abs': max(abs(e2[k, 'early']) for k in range(6))},
      'e3': {'swap_steps': SWAP, 'gap_closed': 1 - e3['gap_share'][E3[s]['swap_steps'].index(SWAP)]},
      'e4': {'lengths': E4[s]['lengths'], 'mse_scatter': E4[s]['models']['gru_' + MODE]['scatter'],
             'mse_block': E4[s]['models']['gru_' + MODE]['block']},
      'e5': {'n_all': E5[s]['subsets']['all'], 'n_matched': E5[s]['subsets']['age_matched'],
             'gap_all': e5['scatter', 'block', 'all'] - e5['scatter', 'scatter', 'all'],
             'gap_matched': e5['scatter', 'block', 'age_matched'] - e5['scatter', 'scatter', 'age_matched'],
             'block_mse': {t: e5[t, 'block', 'all'] for t in ['scatter', 'block', 'mixed']}},
      'f1': {'stale_n': f1['block']['age_4_plus']['n'], 'stale_filler': f1['block']['age_4_plus']['filler'],
             'stale_forward': f1['block']['age_4_plus']['forward_fill'],
             'stale_inits_better': sum(v < f1['block']['age_4_plus']['forward_fill'] for v in f1['block']['age_4_plus']['filler_per_init']),
             'ratio_age1': {k: next(a['ratio_to_forward_fill'] for a in f1[k]['by_age'] if a['age'] == '1') for k in ['scatter', 'block']}},
      'f3': {'rmse': {a: {k: f3['methods'][a][k]['rmse'] for k in ['scatter', 'block']} for a in ['e0', 'e5_mixed', 'pipeline']},
             'change': {k: {a: change(f3['relative_to_e0'][k][a]) for a in ['pipeline', 'e5_mixed']} for k in ['scatter', 'block']},
             'gap': {a: f3['gap'][a]['mse_gap'] for a in ['e0', 'pipeline']}},
      'f4': {'rmse': {a: {k: f4['methods'][a][k]['rmse'] for k in ['scatter', 'block', 'value']} for a in ['e0', 'e5_mixed', 'pipeline']},
             'change': {k: {a: change(f4['relative_to_e0'][k][a]) for a in ['pipeline', 'e5_mixed']} for k in ['scatter', 'block', 'value']},
             'e0_gap_block': f4['gap_vs_scatter']['block']['e0']['mse_gap'],
             'fill_bias_value': {'forward': bias['forward_fill']['bias'], 'filler': bias['filler']['bias']},
             'fill_mse': {k: {'forward': F4[s]['fill_bias'][MODE][k]['all_sensors']['forward_fill']['mse'],
                              'filler': F4[s]['fill_bias'][MODE][k]['all_sensors']['filler']['mse']} for k in ['block', 'value']}},
      'by_age': {name: {r['age']: {'n': r['n'], 'e0': r['e0']['rmse'], 'pipeline': r['pipeline']['rmse']} for r in rows}
                 for name, rows in [('dev_block', f3['by_age_block']), ('test_block', f4['by_age_block']), ('test_value', f4['by_age_value'])]},
      'f5': {k: {'pct_600': f3['relative_to_e0'][k]['pipeline']['pct_change_mse'], 'pct_1200': F5[s]['masks'][k]['pct_change_mse_1200'],
                 'lo_1200': F5[s]['masks'][k]['ci95_1200'][0], 'hi_1200': F5[s]['masks'][k]['ci95_1200'][1]} for k in ['scatter', 'block']},
  })

out = {
    'source': 'Gaia, branch step1_gaia, research/results (fill-then-forecast); mode ' + MODE,
    'inputs_sha256': {n: hashlib.sha256((GAIA / f'{n}.json').read_bytes()).hexdigest() for n in FILES},
    'per_seed': per_seed,
    'dev_verdicts': J['f3_evaluate']['verdicts'][MODE],
    'final_predictions': J['f4_final']['predictions'][MODE],
}
OUT.write_text(json.dumps(out, indent=1))
for r in per_seed:
  print(r['seed'], 'e3 closed', round(r['e3']['gap_closed'], 3), 'f1 stale', round(r['f1']['stale_filler'], 3), 'vs', round(r['f1']['stale_forward'], 3),
        'f4 value', round(r['f4']['change']['value']['pipeline']['pct'], 1))
print('wrote', OUT.relative_to(ROOT))
