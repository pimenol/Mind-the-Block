"""Build report/project_log.md: everything done in the project, with every result.

All result numbers are read from results/*.json. Only fixed settings (sizes,
seeds, dates) are typed here. Run: python report/build_project_log.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = [940, 941, 942]
BINS = ['0', '1', '2', '3-4', '5-8', '9+']
COV_OK, TRUST_BAR = .85, .15


def load(name):
  return json.loads((ROOT / f'results/{name}.json').read_text())


def by_seed(rows):
  return {r['seed']: r for r in rows}


E0, E1, E2, E3, E4, E4B, E5, E6, E7, E8, E10, E11 = (by_seed(load(n)) for n in [
    'e0_baseline_exposure', 'e1_age_stratified', 'e2_block_position', 'e3_window_oracle', 'e4_training_masks',
    'e4b_budget_capacity', 'e5_cross_sensor', 'e6_representation', 'e7_distillation', 'e8_transformer',
    'e10_decayed_fill', 'e11_age_conformal'])
E9 = {r['target']: r for r in load('e9_beijing')}
FS = load('final_step2')
FT, FV = by_seed(FS['results']), by_seed(FS['verdicts']['per_seed'])
CMP = by_seed(load('final_compare')['per_seed'])
GJ = load('gaia_summary')
G = by_seed(GJ['per_seed'])
FIGS = json.loads((ROOT / 'text/Images/figures.json').read_text())
ST = list(E9)


def n(x, d=4):
  if x is None:
    return '–'
  t = f'{x:.{d}f}'
  return t.lstrip('-') if float(t) == 0 else t


def sg(x, d=4):
  if x is None:
    return '–'
  t = f'{x:+.{d}f}'
  return t.replace('-', '+') if float(t) == 0 else t


def pc(x, d=0):
  return sg(100 * x, d) + '%'


def share(x, d=1):
  return f'{100 * x:.{d}f}%'


def rg(s, d=4):
  return f'{n(s["mean"], d)} [{n(s["min"], d)}, {n(s["max"], d)}]'


def ps(vals, fmt=lambda v: n(v, 2)):
  return ', '.join(f'{s}: {fmt(v)}' for s, v in zip(S, vals))


def span(vals, d=2):
  vals = list(vals)
  return f'{n(min(vals), d)} to {n(max(vals), d)}'


def hits(flags, unit='seeds'):
  flags = list(flags)
  return f'{sum(flags)} of {len(flags)} {unit}'


def bins(rows, d=2, key='value'):
  return [n(r[key], d) for r in rows]


def tbl(head, rows):
  return '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in [head, ['---'] * len(head)] + rows)


out = []


def add(*parts):
  out.extend(parts)


# values used in more than one section
gap_share = [1 - E3[s]['mse_gap']['kalman_window24'] / E3[s]['mse_gap']['gru_scatter'] for s in S]
trust_gru = {s: [b['value'] for b in E4[s]['arms']['scatter/zero']['sensitivity_s0']] for s in S}
trust_kf = {s: [b['value'] for b in E4[s]['kalman_sensitivity']] for s in S}
cell = {(s, c['sensors'], c['offset']): c for s in S for c in E2[s]['cells']}
e2 = lambda s, sens, off, m: cell[s, sens, off]['delta_mse'][m]
stale_chg = {k: [FT[s]['masks'][k]['arms']['decay']['mse_stale']['mean'] / FT[s]['masks'][k]['arms']['gru']['mse_stale']['mean'] - 1
                 for s in S] for k in ['scatter', 'block', 'value']}
dev_chg = [E10[s]['arms']['decay']['mse_stale_block'] / E10[s]['arms']['gru']['mse_stale_block'] - 1 for s in S]
cov = lambda s, m, a, k: FT[s]['conformal'][m][a][k]
cov3 = lambda s, a, k, m='gru': cov(s, m, a, k)['coverage_by_group'][2]['mean']
dcov3 = lambda s, a, k, m='gru': E11[s]['models'][m][a][k]['coverage_by_group'][2]['mean']
dcov = lambda s, a, k, m='gru': E11[s]['models'][m][a][k]['coverage']['mean']
age_effect = {t: max(abs(E4[s]['arms'][f'{t}/age']['rmse_block']['mean'] - E4[s]['arms'][f'{t}/zero']['rmse_block']['mean'])
                     for s in S) for t in ['scatter', 'block', 'mixed']}
assert all(stale < 0 for stale in stale_chg['block']) and all(v > 0 for v in stale_chg['value'])
assert all(FS['verdicts'][k] for k in ['T7', 'T7m', 'TC1', 'TC2', 'L1']) and not FS['verdicts']['L2']

add('# Mind the Block (Project 04): full project log', f'''
This file records everything done in the project up to 2026-12-19: the question, the set-up, every experiment, every result with its per-seed numbers, the failed checks and the open items. `report/build_project_log.py` writes it from `results/*.json`. Do not edit the numbers by hand.

**How to read the numbers**

- Three data seeds: 940, 941, 942. The seed is the unit of replication. Where a cell lists three values, the order is 940, 941, 942.
- Each GRU result is a mean over 5 initializations inside a seed. `a [b, c]` means the mean, then the lowest and the highest initialization.
- RMSE and MSE are in original sensor units. Lower is better. Seed 942 has a larger error scale (MSE about {E0[942]['conditions']['scatter']['gru']['zero']['mean'] ** 2 / E0[940]['conditions']['scatter']['gru']['zero']['mean'] ** 2:.1f} times that of 940), so a mean over seeds mostly shows 942.
- "Dev" is the development period. "Test" is the later, withheld period. Only sections 9 to 11 use the test period.

**Contents**

1. [Short version](#1-short-version)
2. [Task, data and baseline](#2-task-data-and-baseline)
3. [Rules, measures and timeline](#3-rules-measures-and-timeline)
4. [Step 1: what causes the gap (E0 to E5)](#4-step-1-what-causes-the-gap-e0-to-e5)
5. [Step 1b: why the GRU does not learn the discount (E6, E7)](#5-step-1b-why-the-gru-does-not-learn-the-discount-e6-e7)
6. [Step 1c: a transformer and real data (E8, E9)](#6-step-1c-a-transformer-and-real-data-e8-e9)
7. [Step 2: decayed fill (E10)](#7-step-2-decayed-fill-e10)
8. [Step 2: intervals by data age (E11)](#8-step-2-intervals-by-data-age-e11)
9. [Final test](#9-final-test)
10. [Gaia's work: fill-then-forecast](#10-gaias-work-fill-then-forecast)
11. [Team comparison on the test windows](#11-team-comparison-on-the-test-windows)
12. [All hypotheses and verdicts](#12-all-hypotheses-and-verdicts)
13. [Deviations, late additions and checks that failed](#13-deviations-late-additions-and-checks-that-failed)
14. [Limits](#14-limits)
15. [Reports, literature and paper](#15-reports-literature-and-paper)
16. [Files and commands](#16-files-and-commands)
17. [Open items](#17-open-items)
''')

add('## 1. Short version', f'''
**Question.** A forecaster is trained on scattered missing readings. The same share of readings is then removed in 8-step outages ("blocks"). The error goes up. Why?

**Diagnosis (dev).**

- {share(min(gap_share), 0)} to {share(max(gap_share), 0)} of the GRU's extra error under blocks is model failure, not lost information ({ps(gap_share, lambda v: share(v, 0))}). The reference is a Kalman filter that knows the true generator and sees the same 24 steps.
- The trigger is an old value at the forecast origin. Forward fill repeats the last reading, and the GRU does not discount it by its age. From age 0 to age 9+, the GRU's trust in the last sensor-0 reading goes {ps(S, lambda s: n(trust_gru[s][0], 2) + ' → ' + n(trust_gru[s][-1], 2))}. The Kalman filter goes {ps(S, lambda s: n(trust_kf[s][0], 2) + ' → ' + n(trust_kf[s][-1], 2))}.
- Lost history is not the cause. An outage that ends 8 or 16 steps before the origin costs about nothing.
- More training, more units, block training, a clean target, Adam and a small transformer do not remove the error. Real Beijing PM2.5 data shows the same trust curve, but the cost there is small.

**Responses.**

- *Decayed fill* pulls an old value toward the sensor mean. On test blocks it lowers the stale-window MSE in 3 of 3 seeds ({ps(stale_chg['block'], pc)}). When high values are more likely to be hidden, it raises it in 3 of 3 seeds ({ps(stale_chg['value'], pc)}).
- *Intervals by data age* use one conformal quantile per age bin. On test blocks they cover stale windows at {ps([cov3(s, 'age_aug', 'block') for s in S])} (target 0.90). One quantile for all windows gives {ps([cov3(s, 'marginal_scatter', 'block') for s in S])}.
- *Fill-then-forecast* (Gaia) estimates missing readings from the other sensors. On stale test windows under the value mask it lowers the MSE in 2 of 3 seeds ({ps([CMP[s]['masks']['value']['methods']['pipeline']['stale']['pct'] for s in S], pc)}). It can cost accuracy on scattered gaps (up to {pc(max(CMP[s]['masks']['scatter']['methods']['pipeline']['all']['pct'] for s in S), 1)}). All three of its registered test predictions were falsified.

**What was rejected.** H2 (lost history), H6 (noisy targets), T3 (the transformer keeps the age), H7 (decayed fill removes at least half of the stale excess) and L2 (age-conditional coverage breaks under the value mask). Section 12 lists all verdicts.
''')

add('## 2. Task, data and baseline', f'''
**Task.** Read the last 24 steps of six sensors. Forecast sensor 0 six steps after the last input.

**Data.** Synthetic, from `generate_data.py`. Five hidden AR(1) factors (coefficient 0.88, noise sd 0.22). Factor 0 also has a sine with period 96, factor 1 a cosine with period 37 and amplitude 0.6. Each sensor is a random linear mix of the factors (weights with sd 0.65) plus noise with sd 0.1. Each seed has 4800 steps: 2800 train, 1000 dev, 1000 test, in time order. 3.5% of readings are missing naturally in every condition.

**Masks.** Each mask hides exactly `int(0.25 × valid readings)` per sensor, on top of the natural gaps.

| Mask | How it hides readings | Used for |
|---|---|---|
| scatter | single random readings | training, dev, test |
| block | random 8-step outages, drawn separately for each sensor | dev, test |
| value | the highest readings after adding noise with sd 0.3 | final test only |

**Inputs.** 18 features per step: six forward-filled values (normalized), six observed flags, and six ages divided by 48 (or zeros). Mean and scale come from training observations only. The fill uses past readings only. Windows with a naturally missing target are dropped. A mask never changes which targets are scored.

**Baseline GRU** (`starter.py`, not edited). 8 units (657 parameters), NumPy, plain gradient descent, learning rate 0.025, batch 32, gradient-norm clip 5, 12 epochs of 1600 windows (600 updates). Two arms with the same start and batch order: ages as input, or zeros in the same slots. Training mask seed is seed + 10, evaluation mask seed is seed + 20, initialization seed is seed + 1000 × init. Init 0 is exactly the starter run.

**Persistence** repeats the last sensor-0 value.

**Kalman filter** (`research/oracle.py`). It replays the generator's random numbers to recover the true model and skips missing readings. Two versions: full history, and restarted on each 24-step window. It is a measuring tool, not a competing method. Under the value mask a gap carries information that it ignores, so there it is not a lower bound.
''')

add('## 3. Rules, measures and timeline', '''
**Rules that were followed**

1. Hypotheses and falsifiers were written in `research/HYPOTHESES.md` before the experiments that test them. Falsifiers were not edited after a result.
2. Every method and mask is scored on the same windows and targets.
3. Development used train and dev only. `research/common.load` does not return test arrays, and a test enforces it.
4. Methods were frozen before the test. The test ran once.
5. Negative results are reported like positive ones.

**Measures**

| Term | Meaning |
|---|---|
| Origin | The last input step. The forecast starts there. |
| Age | Steps since a sensor's last real reading. Age 0 is fresh. |
| Stale window | Sensor 0 is 3 or more steps old at the origin. Some Step 1 tables use age 5 or more, as marked there. |
| Gap | Block error minus scatter error on the same windows. |
| Excess | Model MSE minus the MSE of the 24-step Kalman filter on the same windows. This is model failure. |
| Trust | Change of the forecast per unit change of the last real sensor-0 reading. |

**Timeline** (git dates, time zone +0100 unless marked)

| Date | What | Commits |
|---|---|---|
| 2026-11-16 | Starter committed. Helpers, Kalman filter, tests, E0 to E5, first HTML report | `cb5b667`, `f237e18` to `da7ece0` |
| 2026-11-17 | Step 1b: H5 and H6 registered, E6, E7 | `2c02e60`, `b57a8c2`, `0703f79` |
| 2026-11-17 | Step 1c: T1 to T4, R1, R2 registered, E8, E9 | `9c5b060`, `01cae11`, `973f6c7` |
| 2026-11-18 | Team guide and shared kit for per-person branches | `1261819` |
| 2026-12-18 17:58 | Step 2: H7, H7m, C1 to C3, L1, L2 registered | `5512766` |
| 2026-12-18 18:02 | E10 and E11 | `010d0fd`, `b86d90c` |
| 2026-12-18 22:58 (16:58 -0500) | Gaia freezes fill-then-forecast, then runs its single test | `b57fee6`, `134d014`, `175be38` on `step1_gaia` |
| 2026-12-19 15:27 | Step 2 frozen, T7, T7m, TC1, TC2 registered (tag `freeze-step2`), then the single test run | `29685c3`, `fa696e9`, `e363556` |
| 2026-12-19 15:29 | Team comparison and test verdicts | `c9c31a1`, `60c418c` |
| 2026-12-19 | Final, summary and paper-content pages, paper outline, paper figures | `c394e11`, `e9ea970`, `bf038ca`, `cff2d63` |
''')

# step 1
rows0, rowsx = [], []
for s in S:
  c = E0[s]['conditions']
  for m, lab in [('zero', 'GRU, ages zeroed'), ('age', 'GRU, age input'), ('fill', 'GRU, fills only')]:
    a, b = c['scatter']['gru'][m], c['block']['gru'][m]
    rows0.append([s, lab, rg(a), rg(b), sg(b['mean'] - a['mean'])])
  for m, lab in [('persistence', 'Persistence'), ('kalman', 'Kalman, full history'), ('kalman_sensor0_only', 'Kalman, sensor 0 only')]:
    rows0.append([s, lab, n(c['scatter'][m]), n(c['block'][m]), sg(c['block'][m] - c['scatter'][m])])
  for k in ['scatter', 'block']:
    x = c[k]['exposure']
    rowsx.append([s, k, c[k]['n'], n(x['age0_mean'], 2), share(x['age0_ge3']), n(x['age_all_mean'], 2), n(x['n_stale_sensors_mean'], 2),
                  n(x['obs_count_s0_mean'], 1), x['obs_count_s0_min'], n(x['gap_run_mean_s0'], 1), x['gap_run_max_s0'],
                  share(x['co_missing_s0_and_any_other'])])
add('## 4. Step 1: what causes the gap (E0 to E5)', f'''
All of Step 1 is on dev. Hypotheses: H1 stale value at the origin, H2 lost history, H3 scatter training never shows old values, H4 the GRU does not use the other sensors.

### E0. Baseline and exposure

Five starts per seed, plus an arm that sees only the filled values. Init 0 gives the numbers in `VALIDATION.json`.

''' + tbl(['Seed', 'Model', 'Scatter RMSE', 'Block RMSE', 'Gap'], rows0) + f'''

The age input changes the block RMSE by at most {n(age_effect['scatter'], 5)} for the scatter-trained GRU, {n(age_effect['block'], 5)} for the block-trained and {n(age_effect['mixed'], 5)} for the mixed-trained GRU. The GRU does not use it.

Exposure: equal counts do not give equal ages.

''' + tbl(['Seed', 'Mask', 'Windows', 'Mean age, sensor 0', 'Age 3+', 'Mean age, all', 'Sensors not fresh at origin', 'Sensor-0 readings per window',
              'Lowest', 'Mean sensor-0 gap', 'Longest', 'Sensor 0 and another missing'], rowsx))

rows1, rowsd, rowsf = [], [], []
for s in S:
  p = E1[s]['paired']
  for i, b in enumerate(BINS):
    rows1.append([s, b, p['gru']['by_block_age'][i]['n']] + [sg(p[m]['by_block_age'][i]['delta'], 3) for m in ['gru', 'kalman', 'kalman_s0', 'persistence']])
  for m, lab in [('gru', 'GRU'), ('persistence', 'Persistence'), ('kalman', 'Kalman'), ('kalman_s0', 'Kalman, sensor 0 only')]:
    d = E1[s]['decomposition'][m]
    rowsd.append([s, lab, sg(d['total_mse_gap']), sg(d['composition']), sg(d['within_age']), sg(E1[s]['fresh_origin_gap'][m]), sg(p[m]['both_fresh'])])
  rowsf += [[s, a['missing_s0_steps'], a['n'], sg(a['delta'], 4), sg(b['delta'], 4)]
            for a, b in zip(p['gru']['both_fresh_by_interior_missing'], p['kalman']['both_fresh_by_interior_missing'])]
add(f'''
### E1. Error by the age of sensor 0

Each window is scored under both masks. The table shows block MSE minus scatter MSE, for windows where sensor 0 is fresh under scatter, grouped by its age under block.

''' + tbl(['Seed', 'Age under block', 'Windows', 'GRU', 'Kalman', 'Kalman, sensor 0 only', 'Persistence'], rows1) + '''

Split of the whole MSE gap. "Composition" is the part from having more old origins. "Within age" is the part at equal age. "Fresh origins" compares all age-0 windows of each mask. "Fresh under both" uses the same windows.

''' + tbl(['Seed', 'Model', 'MSE gap', 'Composition', 'Within age', 'Fresh origins', 'Fresh under both'], rowsd) + '''

Windows that are fresh under both masks, by the number of sensor-0 steps missing inside the block window (a check of H2 on the real masks):

''' + tbl(['Seed', 'Missing sensor-0 steps', 'Windows', 'GRU', 'Kalman'], rowsf) + '''

Persistence loses nothing when sensor 0 is fresh. The GRU loses most on old windows, where the Kalman filter loses much less. Bins for ages 1 to 4 hold few windows and are noisy.''')

rows2 = []
for s in S:
  for sens, lab in [('s0', 'sensor 0'), ('others', '5 others'), ('all', 'all six')]:
    rows2.append([s, lab] + [' / '.join(sg(e2(s, sens, o, m)) for o in [0, 4, 8, 16]) for m in ['gru_scatter', 'kalman', 'kalman_s0', 'persistence']])
far = max(abs(e2(s, k, o, 'gru_scatter')) for s in S for k in ['s0', 'others', 'all'] for o in [8, 16])
add(f'''
### E2. One 8-step outage moved through the window

Start from the scatter windows. Add one 8-step outage that ends 0, 4, 8 or 16 steps before the origin. Cells show the added MSE in that order. Windows per seed: {', '.join(str(E2[s]['n']) for s in S)}.

''' + tbl(['Seed', 'Outage on', 'GRU', 'Kalman', 'Kalman, sensor 0 only', 'Persistence'], rows2) + f'''

Only an outage that reaches the origin costs error. At 8 or 16 steps the GRU cost is at most {n(far)} in size. On sensor 0 at the origin the GRU loses {span([e2(s, 's0', 0, 'gru_scatter') for s in S], 3)} and the Kalman filter {span([e2(s, 's0', 0, 'kalman') for s in S], 3)}. This is the cleanest test, because only the position changes. H2 is rejected.''')

rows3 = [[s, n(E3[s]['mse_gap']['gru_scatter']), n(E3[s]['mse_gap']['kalman_window24']), n(E3[s]['mse_gap']['kalman_full']), share(g, 0),
          sg(E3[s]['stale']['gru_scatter'], 3), sg(E3[s]['stale']['kalman_window24'], 3), sg(E3[s]['fresh']['gru_scatter'], 3), sg(E3[s]['fresh']['kalman_window24'], 3),
          n(E3[s]['rmse_window24']['scatter']), n(E3[s]['rmse_window24']['block'])] for s, g in zip(S, gap_share)]
rows3b = [[s] + [f"{E3[s]['exposure'][k]['windows']} / {E3[s]['exposure'][k]['distinct_outages']}" for k in ['age0>=3', 'age0>=5', 'age0>=9']] for s in S]
ratio = [E3[s]['stale']['gru_scatter'] / E3[s]['stale']['kalman_window24'] for s in S]
add('''
### E3. Information lost or model failure

The Kalman filter restarts on each 24-step window, so it sees only what the GRU sees. Its block-minus-scatter gap is the information the mask removes. The rest of the GRU gap is model failure. "Stale" here means age 0 under scatter and 5 or more under block.

''' + tbl(['Seed', 'GRU MSE gap', 'Kalman gap, 24 steps', 'Kalman gap, full history', 'Model failure', 'GRU, stale', 'Kalman, stale', 'GRU, fresh', 'Kalman, fresh',
              'Kalman scatter RMSE', 'Kalman block RMSE'], rows3) + f'''

On the same stale windows the GRU loses {ps(ratio, lambda v: n(v, 1))} times as much as the Kalman filter. The 24-step and the full-history filter give almost the same gap, so the information sits inside the window.

Many windows share one outage. Windows / distinct sensor-0 outages under block:

''' + tbl(['Seed', 'Age 3+', 'Age 5+', 'Age 9+'], rows3b))

rows4, rows4c = [], []
for s in S:
  for a in E4[s]['arms'].values():
    rows4.append([s, a['train'], 'ages' if a['mode'] == 'age' else 'zeros', rg(a['rmse_scatter']), rg(a['rmse_block']), sg(a['gap']['mean'])] + bins(a['sensitivity_s0']))
  rows4.append([s, 'Kalman filter', '–', '–', '–', '–'] + bins(E4[s]['kalman_sensitivity']))
  for c in E4[s]['e2_cells/zero']:
    rows4c.append([s, {'s0': 'sensor 0', 'others': '5 others', 'all': 'all six'}[c['sensors']]] + [sg(c['delta_mse'][f'gru_{k}']) for k in ['scatter', 'block', 'mixed']] + [sg(c['delta_mse']['kalman'])])
rows4b = [[s, a['train'], a['epochs'], a['hidden'], n(a['rmse_scatter']['mean']), n(a['rmse_block']['mean']), sg(a['gap']['mean']), sg(a['stale_paired_delta'], 3)] + bins(a['sensitivity_s0'])
          for s in S for a in E4B[s]['arms']]
add('''
### E4. Training on scatter, block or mixed masks

Same budget, start and batch order. "Mixed" takes scatter or block for each window, 50/50. The last six columns give the trust in the last sensor-0 reading by its age at the origin, on dev block windows.

''' + tbl(['Seed', 'Trained on', 'Age slots', 'Scatter RMSE', 'Block RMSE', 'Gap'] + [f'Age {b}' for b in BINS], rows4) + '''

Added MSE of an 8-step outage that ends at the origin (E2 design), for each training mask:

''' + tbl(['Seed', 'Outage on', 'Scatter-trained', 'Block-trained', 'Mixed-trained', 'Kalman'], rows4c) + '''

Block training lowers the trust curve in 940 and 941 but not in 942, and in no seed does trust fall to the level of the Kalman filter. The gap closes in seed 941 only. So the fault is in the model, but showing it blocks at this budget does not teach the discount.

### E4b. More training and more units

Age input on, 3 starts per setting. "Stale" is the paired block-minus-scatter MSE at age 5 or more.

''' + tbl(['Seed', 'Trained on', 'Epochs', 'Units', 'Scatter RMSE', 'Block RMSE', 'Gap', 'Stale'] + [f'Age {b}' for b in BINS], rows4b) + '''

With 4 times more training the trust curve starts to bend down at high age, most clearly for block training. Some 48-epoch, 32-unit models overfit, so read this table for trust, not for RMSE.''')

rows5, rows5b = [], []
K5 = ['gru_scatter', 'gru_block', 'ridge_scatter', 'ridge_block', 'persistence', 'kalman', 'kalman_s0']
H5 = ['GRU, scatter-trained', 'GRU, block-trained', 'Ridge, scatter-trained', 'Ridge, block-trained', 'Persistence', 'Kalman', 'Kalman, sensor 0 only']
for s in S:
  rows5 += [[s, name] + [n(v[k]) for k in K5] for name, v in E5[s]['factorial'].items()]
  rows5b += [[s, lab] + [sg(E5[s]['paired_block_minus_scatter'][k][p]) for p in ['stale', 'fresh', 'all']] for k, lab in zip(K5, H5)]
fac = lambda s, c, k: E5[s]['factorial'][c][k] - E5[s]['factorial']['S0 scatter / others scatter'][k]
part = [fac(s, c, 'gru_scatter') / fac(s, 'S0 block / others block', 'gru_scatter') for s in S for c in ['S0 block / others scatter', 'S0 scatter / others block']]
add('''
### E5. Which sensors' outages cost error

Sensor 0 and the five other sensors get their mask separately. RMSE per cell. The ridge model is a simple learned reference with value × age terms (penalty 1, not tuned).

''' + tbl(['Seed', 'Mask cell'] + H5, rows5) + f'''

Paired block minus scatter MSE (stale: age 5+ under block, windows {', '.join(str(E5[s]['n_stale']) for s in S)}; fresh under both: {', '.join(str(E5[s]['n_fresh']) for s in S)}):

''' + tbl(['Seed', 'Model', 'Stale', 'Fresh', 'All'], rows5b) + f'''

For the scatter-trained GRU, each part alone (sensor 0, or the five others) gives {share(min(part), 0)} to {share(max(part), 0)} of the full RMSE gap. The GRU trusts the held value of every sensor, so H4 holds and is wider than expected.''')

# step 1b
ARM6 = [('scatter/zero', 'scatter-trained'), ('mixed/zero', 'mixed-trained'), ('scatter/age', 'scatter-trained, age input')]
m6 = lambda rows, k: sum(r[k] for r in rows) / len(rows)
rows6, rows6r, rows6h = [], [], []
for s in S:
  for a, lab in ARM6:
    x = E6[s]['arms'][a]
    P, W, F, C = x['probe'], x['probe_within_stale'], x['refit'], x['fixed_point']
    rows6.append([s, lab] + [n(m6(P, k), 3) for k in ['linear', 'knn', 'linear_control']] + [n(m6(W, k), 3) for k in ['linear', 'knn', 'linear_control']]
                 + [n(sum(x['age_r2_stale']) / 5, 2), n(m6(C, 'radius_median'), 2), n(x['held_sensor0']['k_decode_r2'], 2)])
    rows6r.append([s, lab] + [n(m6(F, k), 3) for k in ['gru_stale', 'own_linear_stale', 'own_quadratic_stale', 'mixed_linear_stale', 'mixed_quadratic_stale']]
                  + [n(E6[s]['window_oracle_mse']['stale'], 3), n(m6(F, 'gru_fresh'), 3), n(E6[s]['window_oracle_mse']['fresh'], 3)])
  i, w = E6[s]['input_ceiling'], E6[s]['input_ceiling_within_stale']
  rows6.append([s, 'input window (upper limit)'] + [n(i[k], 3) for k in ['linear', 'knn', 'linear_control']] + [n(w[k], 3) for k in ['linear', 'knn', 'linear_control']] + ['–'] * 3)
  curve = {a: {c['k']: c for c in E6[s]['arms'][a]['held_sensor0']['curve']} for a, _ in ARM6}
  for lab, a, key in [('Kalman filter', 'scatter/zero', 'kalman_sensitivity'), ('GRU, scatter-trained', 'scatter/zero', 'gru_sensitivity'), ('GRU, mixed-trained', 'mixed/zero', 'gru_sensitivity')]:
    rows6h.append([s, lab] + [n(curve[a][k][key], 2) for k in [0, 1, 2, 3, 4, 6, 8, 12, 16]])
base6 = lambda s, k: m6(E6[s]['arms']['mixed/zero']['refit'], k)
gain6 = {(s, k): (base6(s, 'gru_stale') - base6(s, f'mixed_{k}_stale')) / (base6(s, 'gru_stale') - E6[s]['window_oracle_mse']['stale']) for s in S for k in ['linear', 'quadratic']}
add('## 5. Step 1b: why the GRU does not learn the discount (E6, E7)', f'''
### E6. Is the age in the hidden state? (H5)

Probes read the GRU state at the origin. They are fit on train windows and scored on dev block windows with balanced accuracy (0.5 is guessing). "Old or not" asks for age 3+ against 0 to 2. "How old" asks for age 3+ against 1 to 2, among windows that are not fresh. The second probe was added after the first run. Stale windows: {', '.join(str(E6[s]['n_dev_stale']) for s in S)} dev, {', '.join(str(E6[s]['n_train_stale']) for s in S)} train.

''' + tbl(['Seed', 'GRU', 'Old or not, linear', 'kNN', 'Shuffled', 'How old, linear', 'kNN', 'Shuffled', 'Age R²', 'Jacobian radius', 'Held steps R²'], rows6) + '''

"Jacobian radius" is the largest eigenvalue of one memory step with held inputs (1 would be perfect memory). "Held steps R²" asks how well the number of held steps can be read from the state. A negative R² is worse than a constant guess.

A new readout on the frozen state, MSE on dev block windows:

''' + tbl(['Seed', 'GRU', 'GRU itself, age 3+', 'New linear, own windows', 'New quadratic, own', 'New linear, mixed windows', 'New quadratic, mixed', 'Kalman, age 3+', 'GRU, age 0', 'Kalman, age 0'], rows6r) + f'''

For the mixed-trained GRU the new readout removes at most {share(max(gain6.values()))} of the stale excess, and in {sum(v < 0 for v in gain6.values())} of {len(gain6)} cases it makes it larger.

Trust in sensor 0 after it has been held for k steps (same windows):

''' + tbl(['Seed', 'Model'] + [f'k={k}' for k in [0, 1, 2, 3, 4, 6, 8, 12, 16]], rows6h) + '''

The memory settles in a few steps. It keeps "old or not" and loses most of "how old". H5 is partly right: the registered probe bar (0.75) is reached in 2 of 3 seeds, so that part of H5 fails, while the settling and the readout parts hold in 3 of 3.''')

ARM7 = [('real', 'real targets'), ('teach0.0', 'teacher, no noise'), ('teach0.25', 'teacher, noise 0.25'), ('teach0.5', 'teacher, noise 0.5'), ('teach1.0', 'teacher, noise 1'),
        ('over5', 'real targets, old windows 5x'), ('real_e48', 'real targets, 48 epochs'), ('teach0.0_e48', 'teacher, no noise, 48 epochs')]
rows7 = [[s, lab, n(a['rmse_scatter']['mean']), n(a['rmse_block']['mean']), rg(a['excess_stale'], 3), n(a['excess_fresh']['mean'], 3), n(a['excess_vs_real'], 2)] + bins(a['sensitivity_s0'])
         for s in S for k, lab in ARM7 for a in [E7[s]['arms'][k]]]
v7 = lambda k: [E7[s]['arms'][k]['excess_vs_real'] for s in S]
add(f'''
### E7. Are the targets too noisy to teach the discount? (H6)

The same GRU is trained on mixed masks, but the target is the forecast of the 24-step Kalman filter (a clean teacher), with noise added back in doses. Two more arms: old windows repeated 5 times, and 48 epochs. The teacher is a diagnostic, not a method.

''' + tbl(['Seed', 'Target', 'Scatter RMSE', 'Block RMSE', 'Excess, age 3+', 'Excess, age 0', 'Excess vs real targets'] + [f'Age {b}' for b in BINS], rows7) + f'''

- The clean teacher keeps {ps(v7('teach0.0'))} of the stale excess. H6 needed 0.5 or less. Trust at age 9+ stays {ps([E7[s]['arms']['teach0.0']['sensitivity_s0'][-1]['value'] for s in S])}. H6 is rejected in 3 of 3 seeds.
- Showing old windows 5 times as often lowers the trust at every age, also at age 0. The GRU moves one fixed weight. It does not learn a weight that depends on age.
- At 48 epochs the GRU keeps {ps(v7('real_e48'))} of the excess with real targets and {ps(v7('teach0.0_e48'))} with the clean teacher. Learning the discount is possible but slow.
- Two checks did not work as planned. The noise doses do not raise the excess in every seed (it falls in 942). The teacher with full noise should match real targets but gives {ps(v7('teach1.0'))} of their excess. A likely reason: real errors of neighbouring windows are correlated (lag 1: {ps([E7[s]['residual_autocorr']['lag1'] for s in S])}, lag 3: {ps([E7[s]['residual_autocorr']['lag3'] for s in S])}, lag 6: {ps([E7[s]['residual_autocorr']['lag6'] for s in S])}), and the added noise is not.''')

# step 1c
ARM8 = [('gru_scatter', 'GRU (NumPy), scatter'), ('tgru_scatter', 'GRU (PyTorch, Adam), scatter'), ('tgru_mixed', 'GRU (PyTorch, Adam), mixed'), ('tf_scatter', 'Transformer, scatter'),
        ('tf_mixed', 'Transformer, mixed'), ('tf_scatter_age', 'Transformer, scatter, age input'), ('tf_mixed_teach', 'Transformer, mixed, clean teacher'), ('tf_scatter_e48', 'Transformer, scatter, 48 epochs')]
rows8, rows8p, rows8m, rows8a = [], [], [], []
for s in S:
  for k, lab in ARM8:
    a = E8[s]['arms'][k]
    rows8.append([s, lab, rg(a['rmse_scatter']), rg(a['rmse_block']), n(a['gap']['mean']), n(a['excess_share']['mean'], 2), n(a['excess_stale']['mean'], 3)] + bins(a['trust']))
    rows8m.append([s, lab] + [' / '.join(sg(a['moving'][x][o]) for o in ['0', '8', '16']) for x in ['s0', 'others']] + [sg(a['factorial'][c]) for c in ['s0_block', 'others_block']])
    if 'probe' in a:
      rows8p.append([s, lab] + [n(m6(a[p], q), 2) for p in ['probe', 'probe_within_stale'] for q in ['linear', 'knn', 'linear_control']] + [n(a['held_sensor0']['k_decode_r2'], 2) if 'held_sensor0' in a else '–'])
  for layer in ['layer0', 'layer1']:
    for k, lab in [('on_last_step', 'last step'), ('on_last_real_s0', 'last real sensor-0 step')]:
      rows8a.append([s, int(layer[-1]) + 1, lab] + bins(E8[s]['arms']['tf_scatter']['attention'][layer][k], 3))
tf = lambda k: [E8[s]['arms']['tf_scatter'][k] for s in S]
worse = [E8[s]['arms']['tf_scatter']['rmse_scatter']['mean'] / E8[s]['arms']['gru_scatter']['rmse_scatter']['mean'] - 1 for s in S]
add('## 6. Step 1c: a transformer and real data (E8, E9)', f'''
### E8. A small transformer and a PyTorch GRU (T1 to T4)

The transformer has 2 layers, 2 heads, width 16, feed-forward 32, dropout 0.1, and is trained with AdamW (learning rate 0.001, weight decay 0.01). It was picked once from 8 settings by dev scatter RMSE. The PyTorch GRU has 8 units and the same optimizer. Budget, windows and batch order equal the NumPy GRU. On dev scatter the transformer is {ps(worse, lambda v: pc(v, 1))} against the NumPy GRU in RMSE.

"Failure share" is the mean over starts of (model gap − Kalman gap) / model gap. It is unstable when a start has a small gap, as for the mixed transformer.

''' + tbl(['Seed', 'Model, training', 'Scatter RMSE', 'Block RMSE', 'MSE gap', 'Failure share', 'Excess, age 3+'] + [f'Age {b}' for b in BINS], rows8) + '''

Outage moved through the window (added MSE at 0 / 8 / 16 steps before the origin), and added MSE when only one sensor group has block masks:

''' + tbl(['Seed', 'Model, training', 'On sensor 0', 'On the 5 others', 'Block on sensor 0 only', 'Block on the others only'], rows8m) + '''

Probes on the final representation (as in E6):

''' + tbl(['Seed', 'Model, training', 'Old or not, linear', 'kNN', 'Shuffled', 'How old, linear', 'kNN', 'Shuffled', 'Held steps R²'], rows8p) + '''

Attention of the last step of the scatter-trained transformer, by sensor-0 age (a uniform weight is 1/24 = 0.042):

''' + tbl(['Seed', 'Layer', 'Attention on'] + [f'Age {b}' for b in BINS], rows8a) + f'''

- T1 holds: failure share {ps([x['mean'] for x in tf('excess_share')])}.
- T2 holds in {hits(x[-1]['value'] >= TRUST_BAR for x in tf('trust'))}: trust at age 9+ is {ps([x[-1]['value'] for x in tf('trust')])} (bar 0.15).
- T3 is rejected: the "how old" probe gives {ps([m6(x, 'linear') for x in tf('probe_within_stale')])} (bar 0.85). The transformer also drops the age.
- T4 holds in {hits(E8[s]['arms']['tgru_scatter']['trust'][-1]['value'] >= TRUST_BAR for s in S)}: the Adam GRU keeps trust {ps([E8[s]['arms']['tgru_scatter']['trust'][-1]['value'] for s in S])} at age 9+. The optimizer is not the cause.''')

ARM9 = [('gru_scatter', 'GRU, scatter'), ('gru_mixed', 'GRU, mixed'), ('tf_scatter', 'Transformer, scatter'), ('tf_mixed', 'Transformer, mixed')]
rows9, rows9t, rows9g, rows9x = [], [], [], []
for t in ST:
  o = E9[t]
  r = o['reference']
  rows9x.append([t, o['n_windows'], o['n_stale'], o['distinct_outages_stale'], share(o['stale_share']['scatter']), share(o['stale_share']['block'])])
  rows9.append([t, 'Persistence', n(o['persistence']['rmse_scatter']), n(o['persistence']['rmse_block']), '–', '–', '–', '–'])
  rows9.append([t, 'Ridge reference', n(r['rmse_scatter']), n(r['rmse_block']), n(r['gap']), '–', n(r['mse_stale_block']), '–'])
  rows9t.append([t, 'Ridge reference'] + bins(r['trust']))
  for k, lab in ARM9:
    a = o['arms'][k]
    rows9.append([t, lab, rg(a['rmse_scatter']), rg(a['rmse_block']), n(a['gap']['mean']), n(a['stale_gap_share'], 2), n(a['mse_stale_block']), ' / '.join(sg(a['moving_s0'][x]) for x in ['0', '8', '16'])])
    rows9t.append([t, lab] + bins(a['trust']))
    rows9g.append([t, lab] + bins(a['gap_by_bin'], 3))
over = [E9[t]['arms']['gru_scatter']['mse_stale_block'] / E9[t]['reference']['mse_stale_block'] - 1 for t in ST]
sh9 = [E9[t]['arms']['gru_scatter']['stale_gap_share'] for t in ST]
add('''
### E9. Real data: Beijing PM2.5 (R1, R2)

UCI Beijing Multi-Site Air Quality data. The six "sensors" are log(1 + PM2.5) at Dongsi, Guanyuan, Tiantan, Wanshouxigong, Aotizhongxin and Nongzhanguan, hourly. The first three are target stations in turn and replace the data seeds. Train is 2013-03 to 2015-08, dev is 2015-09 to 2016-08. The months from 2016-09 are never loaded. Scatter and block masks are added on top of the natural gaps. There is no true model here, so the reference is a ridge model with one weight per station and age bin. It is not a lower bound.

''' + tbl(['Station', 'Dev windows', 'Age 3+ under block', 'Distinct outages', 'Age 3+, scatter', 'Age 3+, block'], rows9x) + '''

''' + tbl(['Station', 'Model', 'Scatter RMSE', 'Block RMSE', 'MSE gap', 'Share of gap from age 3+', 'Block MSE, age 3+', 'Moved outage, 0 / 8 / 16'], rows9) + '''

Trust in the target station's last value by its age (for the ridge model, its weight):

''' + tbl(['Station', 'Model'] + [f'Age {b}' for b in BINS], rows9t) + '''

Mean block-minus-scatter MSE by age:

''' + tbl(['Station', 'Model'] + [f'Age {b}' for b in BINS], rows9g) + f'''

R1 holds in {hits((v >= .5 for v in sh9), 'stations')}: old windows carry {', '.join(f'{t} {n(v, 2)}' for t, v in zip(ST, sh9))} of the GRU gap. R2 holds in 3 of 3: the ridge trust falls with age and the GRU trust rises. The cost is small: on old windows the GRU error is {', '.join(f'{t} {pc(v, 1)}' for t, v in zip(ST, over))} above the reference.''')

# step 2
NAME = {'persistence': 'Persistence', 'decayed_persistence': 'Decayed persistence', 'gru': 'Starter GRU', 'gru_age': 'GRU, age input', 'decay0': 'GRU, decay on sensor 0', 'decay': 'GRU, decay on all sensors'}
GRUS = ['gru', 'gru_age', 'decay0', 'decay']
rows10, rows10t, rows10k, rows10a = [], [], [], []
for s in S:
  o = E10[s]
  k = o['kalman']
  for a, lab in NAME.items():
    x = o['arms'][a]
    fm = (lambda v: rg(v)) if a in GRUS else (lambda v: n(v['mean']))
    rows10.append([s, lab, fm(x['rmse_scatter']), fm(x['rmse_block']), sg(x['mse_gap']), n(x['mse_stale_block']), n(x['mse_fresh_block']), n(x['excess_stale']['mean']), n(x['excess_fresh']['mean']), n(x['removed'], 2), n(x['removed_stale_minus_fresh'], 2)])
  rows10.append([s, 'Kalman, 24 steps', n(k['rmse_scatter']), n(k['rmse_block']), sg(k['mse_gap']), n(k['mse_stale_block']), n(k['mse_fresh_block'])] + ['–'] * 4)
  rows10t += [[s, 'Kalman filter'] + bins(k['sensitivity_s0'])] + [[s, NAME[a]] + bins(o['arms'][a]['trust']) for a in GRUS]
  rows10k.append([s, n(k['mse_stale_block']), n(k['mse_stale_block_s0only']), n(k['mse_fresh_block']), n(k['mse_fresh_block_s0only'])])
  rows10a += [[s, j] + [n(o['acf'][f's{j}'][l], 2) for l in ['1', '3', '8', '14']] for j in range(6)]
rem = lambda a: [E10[s]['arms'][a]['removed'] for s in S]
freshshare = [E10[s]['arms']['gru']['excess_fresh']['mean'] / E10[s]['arms']['gru']['excess_stale']['mean'] for s in S]
add('## 7. Step 2: decayed fill (E10)', '''
**Method.** Each held value is pulled toward the training mean:

```
fill = mean + r(age) × (last reading − mean)
```

`r` is the autocorrelation of the same sensor on training readings, up to lag 80. Nothing is learned. At age 0 it equals the starter input. The GRU is trained on scatter windows only, with the starter budget, starts and batch order. The form is the input decay of GRU-D (Che et al. 2018), but the rate is fixed, not learned.

Arms: decay on sensor 0 only (description), decay on all sensors (the method), and decayed persistence, `mean + r(age + 6) × (last − mean)`, with no GRU.

"Removed" is the share of the starter GRU's stale excess that is gone. The last column does the same for stale excess minus fresh excess (added after the first run).

''' + tbl(['Seed', 'Model', 'Scatter RMSE', 'Block RMSE', 'MSE gap', 'Block MSE, age 3+', 'Block MSE, age 0', 'Excess, age 3+', 'Excess, age 0', 'Removed', 'Removed, stale − fresh'], rows10) + '''

Trust by age, dev block windows:

''' + tbl(['Seed', 'Model'] + [f'Age {b}' for b in BINS], rows10t) + '''

Kalman MSE with all sensors and with sensor 0 only (added after the first run):

''' + tbl(['Seed', 'Age 3+, all sensors', 'Age 3+, sensor 0 only', 'Age 0, all sensors', 'Age 0, sensor 0 only'], rows10k) + '''

Training autocorrelation used by the decay:

''' + tbl(['Seed', 'Sensor', 'Lag 1', 'Lag 3', 'Lag 8', 'Lag 14'], rows10a) + f'''

- H7 is rejected. Decayed fill removes {ps(rem('decay'), lambda v: share(v, 0))} of the stale excess. The bar was 50% in 2 of 3 seeds. It still lowers the stale block MSE in {hits(v < 0 for v in dev_chg)} ({ps(dev_chg, pc)}).
- Why it falls short: the starter GRU is also above the Kalman filter on fresh windows. That fresh excess is {ps(freshshare, lambda v: share(v, 0))} of the stale excess, and no fill can remove it.
- H7m holds in 3 of 3 seeds. Trust at age 9+ falls to {ps([E10[s]['arms']['decay']['trust'][-1]['value'] for s in S])} (starter GRU {ps([E10[s]['arms']['gru']['trust'][-1]['value'] for s in S])}).
- Decay on sensor 0 only removes {ps(rem('decay0'), lambda v: share(v, 0))}.
- Decayed persistence has a lower dev scatter RMSE than the starter GRU in {hits(E10[s]['arms']['decayed_persistence']['rmse_scatter']['mean'] < E10[s]['arms']['gru']['rmse_scatter']['mean'] for s in S)}, with no training.''')

ARM11 = [('marginal_scatter', 'one quantile, scatter'), ('marginal_aug', 'one quantile, + outages'), ('age_scatter', 'per age bin, scatter'), ('age_aug', 'per age bin, + outages')]
MOD11 = [('gru', 'starter GRU'), ('decay', 'decayed-fill GRU')]
three = lambda rows: ' / '.join(n(r['mean'], 2) for r in rows)
wid = lambda x: f"{n(x['width'], 2)} ({' / '.join(n(w, 2) for w in x['width_by_group'])})"
rows11, rows11n = [], []
for s in S:
  for m, ml in MOD11:
    for a, al in ARM11:
      x = E11[s]['models'][m][a]
      rows11.append([s, ml, al] + [v for k in ['scatter', 'block'] for v in (n(x[k]['coverage']['mean'], 3), three(x[k]['coverage_by_group']))] + [wid(x['block']), n(x['extra_blocks']['coverage_stale']['mean'], 3)])
  z = E11[s]
  tot = lambda q: ' / '.join(str(q[0][i] + q[1][i]) for i in range(3))
  rows11n.append([s, ' + '.join(map(str, z['n_fold']))] + [tot(z['n_cal'][k]) for k in ['scatter', 'out4', 'out16']] + [tot(z['exposure']['block']), z['exposure']['block_stale']['distinct_outages'], z['exposure']['extra_stale']['distinct_outages']])
wr = {p: [E11[s]['models']['gru']['age_aug']['block'][p] if p == 'width' else E11[s]['models']['gru']['age_aug']['block'][p][2] for s in S] for p in ['width', 'width_by_group']}
wb = {p: [E11[s]['models']['gru']['marginal_scatter']['block'][p] if p == 'width' else E11[s]['models']['gru']['marginal_scatter']['block'][p][2] for s in S] for p in ['width', 'width_by_group']}
add('## 8. Step 2: intervals by data age (E11)', '''
**Method.** Split conformal 90% intervals: forecast ± a quantile of the absolute error of a frozen forecaster. The design is 2 × 2:

- one quantile for all windows, or one per sensor-0 age bin (0, 1-2, 3+);
- calibration on scatter windows only, or also on the same windows with outages of 4 and 16 steps.

The 8-step blocks used for scoring never appear in calibration. Dev is split in two halves by time, each half calibrates the other, and the halves share no reading or target. No model is trained.

Windows per fold, and calibration and evaluation counts by age bin (0 / 1-2 / 3+):

''' + tbl(['Seed', 'Folds', 'Scatter calibration', '4-step outages', '16-step outages', 'Block evaluation', 'Distinct outages, age 3+', 'Same, 10 extra block draws'], rows11n) + '''

Coverage (target 0.90). "By age" lists age 0 / 1-2 / 3+. Width is in sensor units.

''' + tbl(['Seed', 'Forecaster', 'Intervals', 'Scatter, all', 'Scatter, by age', 'Block, all', 'Block, by age', 'Block width (by age)', 'Age 3+, 10 extra draws'], rows11) + f'''

Starter GRU, block mask, age 3+:

- C1 holds in {hits(dcov3(s, 'marginal_scatter', 'block') < COV_OK for s in S)}: one scatter quantile covers {ps([dcov3(s, 'marginal_scatter', 'block') for s in S])} (registered bar: below 0.85).
- C2 holds in 3 of 3: one quantile per age bin with outages covers {ps([dcov3(s, 'age_aug', 'block') for s in S])}. Overall coverage is {span([dcov(s, 'age_aug', k) for s in S for k in ['scatter', 'block']])} over both masks.
- C3 holds in {hits(dcov3(s, 'marginal_aug', 'block') < COV_OK for s in S)}: outages with one quantile cover {ps([dcov3(s, 'marginal_aug', 'block') for s in S])}. The age bins do the work, not the extra data.
- Cost: against one scatter quantile, the intervals change in width by {ps([a / b - 1 for a, b in zip(wr['width'], wb['width'])], pc)} overall and {ps([a / b - 1 for a, b in zip(wr['width_by_group'], wb['width_by_group'])], pc)} at age 3+.''')

# final test
K3 = ['scatter', 'block', 'value']
ft = lambda s, k, a: FT[s]['masks'][k]['arms'][a]
rowsFx, rowsF, rowsFs, rowsFt, rowsFe, rowsFc, rowsFq = [], [], [], [], [], [], []
for s in S:
  for k in K3:
    M = FT[s]['masks'][k]
    x = M['exposure']
    rowsFx.append([s, k, FT[s]['n_windows'], x['n_stale'], share(x['share_stale']), x['distinct_outages'], n(x['age0_mean'], 2), n(x['obs_count_s0_mean'], 1)])
    for lab, q in [('age 1+', 'held'), ('age 3+', 'stale')]:
      e = M['fill_error'][q]
      rowsFe.append([s, k, lab, e['n'], sg(e['forward']['signed'], 2), sg(e['decayed']['signed'], 2), n(e['forward']['mse'], 3), n(e['decayed']['mse'], 3)])
  for a, lab in NAME.items():
    fm = (lambda v: rg(v)) if a in GRUS else (lambda v: n(v['mean']))
    rowsF.append([s, lab] + [fm(ft(s, k, a)['rmse']) for k in K3])
    rowsFs.append([s, lab] + [v for k in K3 for v in (n(ft(s, k, a)['mse_stale']['mean']), n(ft(s, k, a)['mse_fresh']['mean']))] + [n(ft(s, 'block', a)['excess_stale']['mean']), n(ft(s, 'block', a)['excess_fresh']['mean']), n(ft(s, 'block', a)['removed'], 2)])
  kf = {k: FT[s]['masks'][k]['kalman'] for k in K3}
  rowsF.append([s, 'Kalman, 24 steps'] + [n(kf[k]['rmse']) for k in K3])
  rowsFs.append([s, 'Kalman, 24 steps'] + [v for k in K3 for v in (n(kf[k]['mse_stale']), n(kf[k]['mse_fresh']))] + ['–'] * 3)
  for k in ['block', 'value']:
    rowsFt += [[s, k, 'Kalman filter'] + bins(kf[k]['sensitivity_s0'])] + [[s, k, NAME[a]] + bins(ft(s, k, a)['trust']) for a in GRUS]
  for m, ml in MOD11:
    for a, al in ARM11:
      rowsFc.append([s, ml, al] + [v for k in K3 for v in (n(cov(s, m, a, k)['coverage']['mean'], 3), three(cov(s, m, a, k)['coverage_by_group']))] + [n(cov(s, m, a, 'block')['width'], 2)])
      rowsFq.append([s, ml, al] + [n(q, 3) for q in FT[s]['conformal'][m][a]['q']])
nf = len([l for l in (ROOT / 'final/frozen_models.sha256').read_text().split('\n') if l])
drift = max(abs(r['persistence_rmse'] - ft(s, r['condition'], 'persistence')['rmse']['mean']) for s in S for r in FT[s]['starter'])
sc = lambda s: (E10[s]['arms']['gru']['rmse_scatter']['mean'], ft(s, 'scatter', 'gru')['rmse']['mean'])
bias = lambda k, f: [FT[s]['masks'][k]['fill_error']['stale'][f]['signed'] for s in S]
remt = [ft(s, 'block', 'decay')['removed'] for s in S]
add('## 9. Final test', f'''
### 9.1 Protocol

- Frozen on 2026-12-19 (tag `freeze-step2`) before any Step 2 code read the test arrays: decayed fill on all sensors, the age-conditional intervals, the comparison arms, and six predictions.
- `final/final_step2.py` ran once. Nothing was retrained. All {nf} frozen model files matched their SHA-256 hashes before and after the run.
- The course test changes the period and the mask at the same time. So every method also ran with scatter and block masks on the same test period. Scatter and block show the effect of the period, value shows the effect of the mask.
- Check: init 0 of both starter arms and persistence give the same RMSE as `starter.py --final` (largest difference {drift:.0e}).
- For the intervals, all dev windows are the calibration set.
- Stale windows: sensor 0 is 3 or more steps old at the origin.

### 9.2 Exposure

''' + tbl(['Seed', 'Mask', 'Windows', 'Age 3+', 'Share', 'Distinct outages', 'Mean age, sensor 0', 'Sensor-0 readings per window'], rowsFx) + '''

### 9.3 Error of every arm

RMSE on all test windows:

''' + tbl(['Seed', 'Model', 'Scatter', 'Block', 'Value'], rowsF) + '''

MSE on stale (age 3+) and fresh (age 0) windows. The last three columns are for the block mask, against the Kalman filter.

''' + tbl(['Seed', 'Model', 'Scatter, 3+', 'Scatter, 0', 'Block, 3+', 'Block, 0', 'Value, 3+', 'Value, 0', 'Excess, 3+', 'Excess, 0', 'Removed'], rowsFs) + '''

### 9.4 Trust by age

''' + tbl(['Seed', 'Mask', 'Model'] + [f'Age {b}' for b in BINS], rowsFt) + '''

### 9.5 Error of the filled value itself

Filled sensor-0 value at the origin minus the hidden reading, over windows whose reading was hidden by the mask. A negative signed error means the fill is too low.

''' + tbl(['Seed', 'Mask', 'Windows', 'Count', 'Forward fill, signed', 'Decayed fill, signed', 'Forward fill, MSE', 'Decayed fill, MSE'], rowsFe) + f'''

Under the value mask, forward fill is already too low on stale windows ({ps(bias('value', 'forward'), lambda v: sg(v, 2))}), because the mask hides high readings. The decay pulls it toward the mean, lower again ({ps(bias('value', 'decayed'), lambda v: sg(v, 2))}). Under the block mask the decay moves the error toward zero ({ps(bias('block', 'forward'), lambda v: sg(v, 2))} to {ps(bias('block', 'decayed'), lambda v: sg(v, 2))}).

### 9.6 Interval coverage

"By age" lists age 0 / 1-2 / 3+. Target 0.90.

''' + tbl(['Seed', 'Forecaster', 'Intervals', 'Scatter, all', 'By age', 'Block, all', 'By age', 'Value, all', 'By age', 'Width, block'], rowsFc) + '''

Half-widths (quantiles, sensor units) by age bin, calibrated on dev:

''' + tbl(['Seed', 'Forecaster', 'Intervals', 'Age 0', 'Age 1-2', 'Age 3+'], rowsFq) + f'''

### 9.7 Registered predictions

''' + tbl(['ID', 'Prediction', 'Verdict', 'Result (940, 941, 942)'], [
    ['T7', 'Decayed fill lowers the stale MSE under test blocks', f"Holds, {hits(FV[s]['T7'] for s in S)}", f"{', '.join(map(pc, stale_chg['block']))}. Removes {', '.join(share(v, 0) for v in remt)} of the stale excess"],
    ['T7m', 'Trust at age 9+ below 0.15 with decayed fill', f"Holds, {hits(FV[s]['T7m'] for s in S)}", f"{', '.join(n(ft(s, 'block', 'decay')['trust'][-1]['value'], 2) for s in S)} (starter GRU {', '.join(n(ft(s, 'block', 'gru')['trust'][-1]['value'], 2) for s in S)})"],
    ['TC1', 'One scatter quantile covers stale block windows below 0.85', f"Holds, {hits(FV[s]['TC1'] for s in S)}", ', '.join(n(cov3(s, 'marginal_scatter', 'block'), 2) for s in S)],
    ['TC2', 'Age-conditional intervals cover stale block windows at 0.85 or more, and overall 0.87 to 0.93', f"Holds. Stale part {hits(FV[s]['TC2_stale'] for s in S)}, overall part {hits(FV[s]['TC2_overall'] for s in S)}", f"Stale {', '.join(n(cov3(s, 'age_aug', 'block'), 2) for s in S)}. Overall scatter {', '.join(n(cov(s, 'gru', 'age_aug', 'scatter')['coverage']['mean'], 3) for s in S)}, block {', '.join(n(cov(s, 'gru', 'age_aug', 'block')['coverage']['mean'], 3) for s in S)}"],
    ['L1', 'Under the value mask the gain of decayed fill is at most half its block gain', f"Holds, {hits(FV[s]['L1'] for s in S)}", f"The gain changes sign: stale MSE {', '.join(map(pc, stale_chg['value']))}. Gain ratio {', '.join(n(FV[s]['L1_ratio'], 2) for s in S)}"],
    ['L2', 'Under the value mask age-conditional stale coverage falls below 0.85, and under blocks it does not', f"Rejected, {hits(FV[s]['L2'] for s in S)}", f"Value {', '.join(n(cov3(s, 'age_aug', 'value'), 2) for s in S)}. One quantile gives {', '.join(n(cov3(s, 'marginal_scatter', 'value'), 2) for s in S)}"],
]) + f'''

Coverage in seed 941 is low overall for every interval. The later period is harder there, not the mask: the starter GRU scatter RMSE goes from {n(sc(941)[0], 3)} on dev to {n(sc(941)[1], 3)} on test (940: {n(sc(940)[0], 3)} to {n(sc(940)[1], 3)}, 942: {n(sc(942)[0], 3)} to {n(sc(942)[1], 3)}).''')

# gaia
ci = lambda c: f'{sg(c["pct"], 1)}% [{sg(c["lo"], 1)}, {sg(c["hi"], 1)}]'
A3 = [('e0', 'GRU, scatter-trained'), ('e5_mixed', 'GRU, mixed-trained'), ('pipeline', 'Fill-then-forecast')]
rg1 = [[s, n(o['e0']['rmse_scatter']), n(o['e0']['rmse_block']), sg(o['e0']['gap_age']), sg(o['e0']['gap_zero']), sg(o['e0']['gap_persistence'])] for s, o in G.items()]
rg2 = [[s, sg(o['e2']['s0_recent']), sg(o['e2']['others_recent_max']), f"{o['e2']['early_max_abs']:.1e}", share(o['e3']['gap_closed'], 0)] for s, o in G.items()]
rg4 = [[s, k] + [n(v, 4) for v in G[s]['e4'][f'mse_{k}']] for s in S for k in ['scatter', 'block']]
rg5 = [[s, o['e5']['n_all'], sg(o['e5']['gap_all']), o['e5']['n_matched'], sg(o['e5']['gap_matched'])] + [n(o['e5']['block_mse'][k]) for k in ['scatter', 'block', 'mixed']] for s, o in G.items()]
rgf = [[s, o['f1']['stale_n'], n(o['f1']['stale_filler'], 3), n(o['f1']['stale_forward'], 3), f"{o['f1']['stale_inits_better']} of 5", n(o['f1']['ratio_age1']['scatter'], 2), n(o['f1']['ratio_age1']['block'], 2)] for s, o in G.items()]
rg3 = [[s, lab] + [n(G[s]['f3']['rmse'][a][k]) for k in ['scatter', 'block']] + ([ci(G[s]['f3']['change'][k][a]) for k in ['scatter', 'block']] if a != 'e0' else ['–', '–']) for s in S for a, lab in A3]
rgt = [[s, lab] + [n(G[s]['f4']['rmse'][a][k]) for k in K3] + ([ci(G[s]['f4']['change'][k][a]) for k in K3] if a != 'e0' else ['–'] * 3) for s in S for a, lab in A3]
rgb = [[s, sg(o['f4']['fill_bias_value']['forward'], 2), sg(o['f4']['fill_bias_value']['filler'], 2)] + [n(o['f4']['fill_mse'][k][m], 3) for k in ['block', 'value'] for m in ['forward', 'filler']] for s, o in G.items()]
rga = [[lab, s] + [f"{c['n']}: {n(c['e0'], 3)} → {n(c['pipeline'], 3)}" for c in G[s]['by_age'][p].values()] for p, lab in [('dev_block', 'dev, block'), ('test_block', 'test, block'), ('test_value', 'test, value')] for s in S]
rg6 = [[s, k, f"{sg(G[s]['f5'][k]['pct_600'], 1)}%", f"{sg(G[s]['f5'][k]['pct_1200'], 1)}% [{sg(G[s]['f5'][k]['lo_1200'], 1)}, {sg(G[s]['f5'][k]['hi_1200'], 1)}]"] for s in S for k in ['scatter', 'block']]
DV, PV = GJ['dev_verdicts'], GJ['final_predictions']
PP = by_seed(PV['per_seed'])
assert not DV['h_f2_supported'] and DV['falsifier_2_tradeoff'] and all(PV[f'P{i}_falsified'] for i in (1, 2, 3))
add('## 10. Gaia\'s work: fill-then-forecast', '''
Gaia worked on her own branch (`step1_gaia`) with her own exploration, method, predictions and single test run. Her numbers are copied from her saved files by `final/gaia_summary.py`. Nothing was rerun. Tables use her primary arm (age input). Brackets are 95% paired moving-block bootstrap intervals (block 48, 2000 draws).

### 10.1 Exploration E0 to E5 (dev, starter GRU, 600 updates)

E0, baseline:

''' + tbl(['Seed', 'GRU scatter RMSE', 'GRU block RMSE', 'MSE gap, age input', 'MSE gap, ages zeroed', 'MSE gap, persistence'], rg1) + '''

E1 groups the error by the age of the latest reading. Its values are in her result file and are not copied here.

E2 (one added 8-step outage, recent or early) and E3 (the last 4 steps of the block window replaced by scatter-style steps):

''' + tbl(['Seed', 'Recent outage, sensor 0', 'Recent outage, worst other sensor', 'Early outage, largest change', 'Gap closed by the 4-step swap'], rg2) + '''

E4, separate GRUs for each history length, MSE:

''' + tbl(['Seed', 'Mask'] + [f'{k} steps' for k in G[940]['e4']['lengths']], rg4) + '''

E5, training masks and an age-matched subset (sensor 0 has the same age under both masks, the others differ by at most 1 step):

''' + tbl(['Seed', 'All windows', 'MSE gap, all', 'Age-matched windows', 'MSE gap, matched', 'Block MSE, scatter-trained', 'Block-trained', 'Mixed-trained'], rg5) + '''

Gaia reached the same diagnosis on her own: the gap comes from old recent readings, above all on sensor 0, and the age input is not used.

### 10.2 Method

- **Filler.** An 8-unit GRU with 6 outputs reads the 18 features of the window that ends at step t and estimates all six sensors at t. It uses the other sensors at t and no later value. It learns to rebuild readings hidden by artificial masks (16 scatter and 16 block windows per batch, 300 updates).
- **Forecaster.** The starter GRU, 300 updates, on scatter-masked inputs where each missing value is the filler's estimate. The observed flags and ages stay unchanged.
- **Budget.** 300 + 300 updates, the same 600 as the baseline, but about twice the parameters.

### 10.3 Filler quality (F1, dev)

Squared error on hidden readings that are 4 or more steps old under the block mask. The last two columns give filler error / forward-fill error on 1-step gaps.

''' + tbl(['Seed', 'Readings', 'Filler', 'Forward fill', 'Starts better', '1-step gaps, scatter', '1-step gaps, block'], rgf) + '''

### 10.4 Pipeline on dev (F3)

''' + tbl(['Seed', 'Model', 'Scatter RMSE', 'Block RMSE', 'Scatter MSE change', 'Block MSE change'], rg3) + '''

### 10.5 Pipeline on test (F4, single run)

''' + tbl(['Seed', 'Model', 'Scatter RMSE', 'Block RMSE', 'Value RMSE', 'Scatter MSE change', 'Block MSE change', 'Value MSE change'], rgt) + f'''

The block-minus-scatter MSE gap of the scatter-trained GRU on test is {ps([G[s]['f4']['e0_gap_block'] for s in S], lambda v: sg(v, 4))}. Seed 940 has almost no block problem in the test period.

Filled values on test, all sensors (signed error under the value mask, then fill MSE):

''' + tbl(['Seed', 'Forward fill, signed', 'Filler, signed', 'Forward fill, block MSE', 'Filler, block MSE', 'Forward fill, value MSE', 'Filler, value MSE'], rgb) + '''

RMSE by sensor-0 age, as windows: GRU → pipeline:

''' + tbl(['Part', 'Seed', 'Age 0', 'Age 1-2', 'Age 3-5', 'Age 6+'], rga) + '''

### 10.6 Doubled budget (F5, dev, after the freeze)

MSE change of the pipeline against the single GRU, at 600 and at 1200 updates for each:

''' + tbl(['Seed', 'Mask', '600 updates', '1200 updates'], rg6) + '''

The half budget of the forecaster does not explain the scatter cost. The weak 1-step fills are the likelier cause.

### 10.7 Verdicts

''' + tbl(['ID', 'Prediction', 'Verdict', 'Evidence'], [
    ['H-F1 (dev)', 'The filler beats forward fill on readings 4+ steps old', 'Supported', '3 of 3 seeds, 5 of 5 starts each'],
    ['H-F2 (dev)', 'Lower block MSE than the scatter-trained and the mixed-trained GRU, with scatter MSE at most 2% worse', 'Not supported (trade-off)', f"Below the mixed-trained GRU in {hits(r['block_below_e5_mixed'] for r in DV['per_seed'])}. Scatter more than 2% worse in {hits(r['scatter_worse_than_2pct'] for r in DV['per_seed'])}"],
    ['P1 (test)', 'Block MSE below the scatter-trained GRU', 'Falsified', f"True in {hits(PP[s]['P1_block_pipeline_below_e0'] for s in S)}"],
    ['P2 (test)', '(a) Both fills are too low under the value mask. (b) The filler less so', 'Falsified by (b)', f"(a) {hits(PP[s]['P2a_both_fills_biased_low'] for s in S)}, (b) {hits(PP[s]['P2b_filler_bias_smaller'] for s in S)}"],
    ['P3 (test)', '(a) The value mask is harder than blocks. (b) The pipeline beats the GRU under the value mask', 'Falsified by (a)', f"(a) {hits(PP[s]['P3a_value_harder_than_block'] for s in S)}, (b) {hits(PP[s]['P3b_value_pipeline_below_e0'] for s in S)}"],
]))

# team comparison
AC = [('persistence', 'Persistence'), ('decayed_persistence', 'Decayed persistence'), ('gru', 'Starter GRU, ages zeroed'), ('decay', 'Decayed fill'), ('mixed', 'GRU, mixed-trained'), ('pipeline', 'Fill-then-forecast')]
cc = lambda c: f'{pc(c["pct"], 1)} [{sg(100 * c["lo"], 1)}, {sg(100 * c["hi"], 1)}]'
cm = lambda p: [[k, lab] + [cc(CMP[s]['masks'][k]['methods'][a][p]) for s in S] for k in K3 for a, lab in AC]
add('## 11. Team comparison on the test windows', f'''
`final/compare_gaia.py` pairs both frozen runs window by window. The errors of the shared starter GRU agree (largest relative difference {max(CMP[s]['pairing_max_rel_diff'] for s in S):.0e}). The baseline here is the GRU **with** age input, so the decayed-fill values differ slightly from section 9, where the baseline has zeroed ages. Cells: change in MSE with a 95% paired moving-block bootstrap interval, as a description only. The intervals differ slightly from section 10.5 because the bootstrap draws use other random seeds.

Stale windows (age 3+; counts {'; '.join(k + ' ' + ', '.join(str(CMP[s]['masks'][k]['n_stale']) for s in S) for k in K3)}):

''' + tbl(['Mask', 'Method', '940', '941', '942'], cm('stale')) + '''

All windows:

''' + tbl(['Mask', 'Method', '940', '941', '942'], cm('all')) + '''

Neither method wins everywhere. Decayed fill costs nothing on scattered gaps and lowers the error on stale block windows in 3 of 3 seeds, but goes the wrong way under the value mask. Fill-then-forecast helps stale value-mask windows in 2 of 3 seeds, because it reads the other sensors, but it can cost accuracy on scattered gaps. Many intervals include 0.''')

# verdicts
add('## 12. All hypotheses and verdicts', '''
The exact falsifiers are in `research/HYPOTHESES.md` (Hella) and in `research/solution/impute.md` on Gaia's branch.

''' + tbl(['ID', 'Claim', 'Data', 'Verdict', 'Key numbers'], [
    ['H1', 'A stale sensor-0 value at the origin causes the gap', 'dev', 'Trigger, not cause', f"On the same stale windows the GRU loses {', '.join(n(v, 1) for v in ratio)} times as much as the Kalman filter"],
    ['H2', 'Lost history anywhere in the window causes the gap', 'dev', 'Rejected', f'Cost at 8 or 16 steps before the origin: at most {n(far)} MSE'],
    ['H3', 'Scatter training never shows old values', 'dev', 'Half right', f"Model failure {', '.join(share(v, 0) for v in gap_share)} of the gap, but block or mixed training does not fix the trust"],
    ['H4', 'The GRU does not fall back on the other sensors', 'dev', 'Holds, wider', f"Outage on the 5 others costs the GRU {span([e2(s, 'others', 0, 'gru_scatter') for s in S], 3)}, the Kalman filter {span([e2(s, 'others', 0, 'kalman') for s in S], 3)}"],
    ['H5', 'The hidden state forgets the age', 'dev', 'Partly right', f"\"How old\" probe {span([m6(E6[s]['arms'][a]['probe_within_stale'], 'linear') for s in S for a in ['scatter/zero', 'mixed/zero']])}, input {span([E6[s]['input_ceiling_within_stale']['linear'] for s in S])}"],
    ['H6', 'Noisy targets hide the discount', 'dev', 'Rejected', f"Clean teacher keeps {', '.join(n(v, 2) for v in v7('teach0.0'))} of the excess"],
    ['T1', 'A transformer shows the same model failure', 'dev', 'Holds, 3 of 3', f"Share {', '.join(n(x['mean'], 2) for x in tf('excess_share'))}"],
    ['T2', 'Its trust does not fall with age', 'dev', 'Holds, 2 of 3', f"Trust at 9+ {', '.join(n(x[-1]['value'], 2) for x in tf('trust'))}"],
    ['T3', 'It keeps the age but does not use it', 'dev', 'Rejected, 3 of 3', f"Probe {', '.join(n(m6(x, 'linear'), 2) for x in tf('probe_within_stale'))}, bar 0.85"],
    ['T4', 'A GRU with Adam behaves the same', 'dev', 'Holds, 2 of 3', f"Trust at 9+ {', '.join(n(E8[s]['arms']['tgru_scatter']['trust'][-1]['value'], 2) for s in S)}"],
    ['R1', 'Real data: old windows carry at least half of the gap', 'Beijing dev', 'Holds, 2 of 3', ', '.join(n(v, 2) for v in sh9)],
    ['R2', 'Real data: the best linear trust falls, the GRU trust does not', 'Beijing dev', 'Holds, 3 of 3', f"GRU error on old windows {', '.join(pc(v, 0) for v in over)} against the reference"],
    ['H7', 'Decayed fill removes at least half of the stale excess', 'dev', 'Rejected', ', '.join(share(v, 0) for v in rem('decay'))],
    ['H7m', 'With decayed fill, trust falls with age', 'dev', 'Holds, 3 of 3', f"Trust at 9+ {', '.join(n(E10[s]['arms']['decay']['trust'][-1]['value'], 2) for s in S)}"],
    ['C1', 'One quantile undercovers stale block windows', 'dev', 'Holds, 2 of 3', ', '.join(n(dcov3(s, 'marginal_scatter', 'block'), 2) for s in S)],
    ['C2', 'One quantile per age bin, with outages, holds coverage', 'dev', 'Holds, 3 of 3', ', '.join(n(dcov3(s, 'age_aug', 'block'), 2) for s in S)],
    ['C3', 'Outages alone do not fix it', 'dev', 'Holds, 2 of 3', ', '.join(n(dcov3(s, 'marginal_aug', 'block'), 2) for s in S)],
    ['T7, T7m, TC1, TC2, L1', 'Section 9.7', 'test', 'Hold', 'Section 9.7'],
    ['L2', 'Age-conditional coverage breaks under the value mask', 'test', 'Rejected', ', '.join(n(cov3(s, 'age_aug', 'value'), 2) for s in S)],
    ['H-F1 (Gaia)', 'The filler beats forward fill on old readings', 'dev', 'Supported', 'Section 10.3'],
    ['H-F2 (Gaia)', 'The pipeline lowers block error at no scatter cost', 'dev', 'Not supported', 'Section 10.4'],
    ['P1, P2, P3 (Gaia)', 'Section 10.7', 'test', 'Falsified', 'Section 10.7'],
]))

add('## 13. Deviations, late additions and checks that failed', f'''
1. **Transformer size.** T1 was registered with width 32. The models that ran have width 16, with dropout. Width 32 overfitted the training windows, and the size was picked from 8 settings by dev scatter RMSE. `HYPOTHESES.md` does not record this change.
2. **Pilots before Step 2.** Two small pilots on dev came before the Step 2 hypotheses (`HYPOTHESES.md` says so). H7 and C1 to C3 are therefore not blind to dev.
3. **Order of the two test runs.** Gaia's test run and its outcomes are from 2026-12-18, 22:59 (+0100). T7, T7m, TC1 and TC2 were registered on 2026-12-19, 15:27. The Step 2 methods, L1 and L2 are older than Gaia's run (2026-12-18, 17:58 to 18:02).
4. **Analyses added after a first run.** The "how old" probe in E6, the residual correlation in E7, and in E10 the sensor-0-only Kalman filter and the "stale minus fresh" excess. They did not change a falsifier.
5. **Failed checks in E7.** The noise doses have no common trend over seeds, and the teacher with full noise does not match real targets in 2 of 3 seeds.
6. **Fewer starts in E4b.** 3 starts, not 5.
7. **Wording of the age-input effect.** Some pages say the age input changes block RMSE "by at most 0.0003". That is the block-trained GRU ({n(age_effect['block'], 5)}). For the scatter-trained GRU it is {n(age_effect['scatter'], 5)}.
8. **Mean trust over seeds.** Some pages give the GRU trust only as a mean ({n(sum(trust_gru[s][0] for s in S) / 3, 2)} → {n(sum(trust_gru[s][-1] for s in S) / 3, 2)}). Per seed it rises in {hits(trust_gru[s][-1] > trust_gru[s][0] for s in S)} and stays about level in 942.
''')

add('## 14. Limits', '''
- Synthetic data from one linear generator, and three data seeds.
- The stale windows of a seed come from only about 21 to 23 distinct block outages.
- Small models only: an 8-unit GRU, one 32-unit check and a small transformer, at a short training budget.
- The Kalman filter knows the true model. It shows that the information is in the window, not that a learned model can reach its error. Under the value mask it is not a lower bound.
- Decayed fill and the intervals assume that a gap says nothing about the hidden value. The value mask breaks this.
- Windows overlap and the test period is later, so the conformal coverage is measured, not guaranteed.
- Decayed fill and the intervals were not tested on the Beijing data.
- The test has been used. A new method, such as a fill with both the age discount and the other sensors, needs a new test set.
''')

add('## 15. Reports, literature and paper', '''
**Report pages** (each in English and Russian, built from `results/*.json`)

| Page | Content |
|---|---|
| `report/report.html` | Steps 1 to 1c, all charts and per-seed tables |
| `report/step2.html` | Step 2 on dev |
| `report/final.html` | Final test and team comparison |
| `report/summary.html` | All results on one page, with Gaia's work |
| `report/paper.md` | What the 8-page paper must contain (English only) |

**Literature** (`research/LITERATURE.md`, 2026-12-18, not in git). It compares two ideas with earlier work. Idea A, Kalman-state inputs for the GRU, was not built. Idea B, intervals by data age, became E11. Closest earlier work: GRU-D (Che et al. 2018) for the decay, BRITS (Cao et al. 2018) for using other sensors, Zaffran et al. (2023) for conformal prediction with missing values, Huang and Chang (2026) and Chen et al. (2026) for outages in time series.

**Paper** (`text/`). `outline.json` is the plan. In `main.tex` the introduction and related work are written. The problem examination (H1 to H3, E0 to E5) is drafted in Gaia's numbering. The abstract, the network description, the responses, the results, the discussion and the AI use statement are still placeholders. The `.tex`, `.bib` and `.cls` files are not in git.

Figures in `text/Images/` (pdf and jpg, from `report/build_figures.py`):

''' + tbl(['File', 'Title'], [[f"`{x['figure_id']}`", x['title']] for x in FIGS]))

add('## 16. Files and commands', '''
| Path | Content |
|---|---|
| `starter.py`, `check_data.py`, `generate_data.py`, `data/` | Course starter, not edited |
| `research/common.py`, `oracle.py`, `torch_models.py`, `real_data.py` | Shared helpers, Kalman filter, PyTorch models, Beijing data |
| `research/e0_*.py` to `research/e11_*.py` | One script per experiment, one JSON per script in `results/` |
| `research/test_research.py` | Checks: features equal the starter, generator recovery, Kalman filter, `VALIDATION.json`, no test access, decay and outage masks |
| `research/HYPOTHESES.md` | Hypotheses, falsifiers and verdicts |
| `final/` | The single test run, frozen model hashes, team comparison, copy of Gaia's numbers |
| `results/final_errors_*.npz` | Per-window squared test errors |
| `report/`, `text/` | Reports and paper |

```bash
pip install -r requirements.txt
python check_data.py
python research/test_research.py
python research/e0_baseline_exposure.py     # same pattern for e1 to e11
python final/final_step2.py --dry           # the final-test code on dev, must give the E10 numbers
python final/compare_gaia.py                # needs Gaia's saved files
python report/build_project_log.py          # this file
```

Do not run `final/final_step2.py` without `--dry`. The test run is done.
''')

add('## 17. Open items', '''
State on 2026-12-19. The paper and the code zip are due on 2026-12-21, 23:59 Toronto time.

- Téa's method and results are not in this repository.
- Gaia's branch `step1_gaia` and her tag `freeze-gaia` are not on the remote. They exist only in a local clone, and the team comparison reads her files from there.
- The paper sections listed in section 15 as placeholders, the group number and the student IDs on the cover sheet.
- The AI use statement is mandatory.
- The full text of Chen et al. (2026, ACP-TSM) has not been read. Check it before any novelty claim about the intervals.
''')

text = '\n\n'.join(p.strip('\n') for p in out) + '\n'
(ROOT / 'report/project_log.md').write_text(text)
print('wrote report/project_log.md', len(text))
