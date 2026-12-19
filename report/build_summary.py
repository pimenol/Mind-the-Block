"""Build report/summary.html and summary_ru.html (every result on one page) and
report/paper.md (what the 8-page paper text must contain).

Reuses the slots of the three page builders: importing them rebuilds their own
pages (the output must not change, check with git diff). Gaia's numbers come
from results/gaia_summary.json (final/gaia_summary.py). Slots are named
S1.* (Steps 1 to 1c), S2.* (Step 2, dev), S3.* (final test), G.* (Gaia).
Run: python report/build_summary.py"""
import json
import re
from pathlib import Path

import build_report as P1
import build_step2 as P2
import build_final as P3
from charts import COL, NAME, SEEDS, dot_groups, f, per_seed
from i18n_ru_summary import tr

ROOT = Path(__file__).resolve().parent.parent
GJ = json.loads((ROOT / 'results/gaia_summary.json').read_text())
G = {o['seed']: o for o in GJ['per_seed']}
SCATTER_LIMIT = 2  # Gaia's H-F2 falsifier 2: scatter MSE more than 2% worse than E0


def g(path):
  out = []
  for s in SEEDS:
    o = G[s]
    for k in path.split('.'):
      o = o[k]
    out.append(o)
  return out


def pc(v, d=1):
  return f'{v:+.{d}f}%'


def ci(c):
  return f'{pc(c["pct"])} [{c["lo"]:+.1f}, {c["hi"]:+.1f}]'


def arrows(pairs, d=3):
  return ', '.join(f'{s}: {a:.{d}f} → {b:.{d}f}' for s, (a, b) in zip(SEEDS, pairs))


def span(vals, fmt):
  return f'{fmt(min(vals))} to {fmt(max(vals))}'


# Gaia, exploration (dev)
e0_gap = g('e0.gap_age')
e0_age = max(abs(a - b) for a, b in zip(g('e0.gap_age'), g('e0.gap_zero')))
e2_s0, e2_early = g('e2.s0_recent'), g('e2.early_max_abs')
e3 = g('e3.gap_closed')
e4_short, e4_full = [b[0] for b in g('e4.mse_block')], [b[-1] for b in g('e4.mse_block')]
e4_hits = sum(a < b for a, b in zip(e4_short, e4_full))
e5_all, e5_m = g('e5.gap_all'), g('e5.gap_matched')
e5_small = sum(abs(m) < .25 * a for a, m in zip(e5_all, e5_m))
e5_mix = [b['mixed'] for b in g('e5.block_mse')]
e5_sc = [b['scatter'] for b in g('e5.block_mse')]
assert min(e3) > .95 and max(e2_early) < .001 and e4_hits == 2 and e5_small == 2

# Gaia, solution: dev (H-F1, H-F2), test (P1 to P3), doubled budget (F5)
f1_fil, f1_fwd = g('f1.stale_filler'), g('f1.stale_forward')
f1_age1 = [v for r in g('f1.ratio_age1') for v in r.values()]
assert all(a < b for a, b in zip(f1_fil, f1_fwd)) and all(n == 5 for n in g('f1.stale_inits_better')) and min(f1_age1) > 1
dev = {k: [c[k]['pipeline'] for c in g('f3.change')] for k in ['scatter', 'block']}
dev_mix = [c['block']['e5_mixed']['pct'] for c in g('f3.change')]
mix_hits = sum(p['pct'] < 0 and p['pct'] < m for p, m in zip(dev['block'], dev_mix))
sc_fail = sum(c['pct'] > SCATTER_LIMIT for c in dev['scatter'])
DV = GJ['dev_verdicts']
assert not DV['h_f2_supported'] and DV['falsifier_2_tradeoff'] and not DV['falsifier_1_exposure']
assert sc_fail >= 2 and mix_hits >= 2 and all(c['pct'] < 0 for c in dev['block'])
test = {k: [c[k]['pipeline'] for c in g('f4.change')] for k in ['scatter', 'block', 'value']}
PV, PP = GJ['final_predictions'], {r['seed']: r for r in GJ['final_predictions']['per_seed']}
assert PV['P1_falsified'] and PV['P2_falsified'] and PV['P3_falsified']
p1_hits = sum(PP[s]['P1_block_pipeline_below_e0'] for s in SEEDS)
p2a_hits, p2b_hits = (sum(PP[s][k] for s in SEEDS) for k in ['P2a_both_fills_biased_low', 'P2b_filler_bias_smaller'])
p3a_hits, p3b_hits = (sum(PP[s][k] for s in SEEDS) for k in ['P3a_value_harder_than_block', 'P3b_value_pipeline_below_e0'])
assert p1_hits == 1 and p2a_hits == 3 and p2b_hits == 1 and p3a_hits == 1 and p3b_hits == 2
fill_mse = {k: [(m[k]['forward'], m[k]['filler']) for m in g('f4.fill_mse')] for k in ['block', 'value']}
assert all(b < a for k in fill_mse for a, b in fill_mse[k])  # "the filler replicates on test"
bias_fwd, bias_fil = [b['forward'] for b in g('f4.fill_bias_value')], [b['filler'] for b in g('f4.fill_bias_value')]
gap940 = (G[940]['e0']['gap_age'], G[940]['f4']['e0_gap_block'])
assert gap940[1] < .2 * gap940[0]
age = {(part, b): [(o[part][b]['e0'], o[part][b]['pipeline']) for o in g('by_age')]
       for part in ['dev_block', 'test_block', 'test_value'] for b in ['0', '6+']}
age_n = {part: span([o[part]['6+']['n'] for o in g('by_age')], str) for part in ['dev_block', 'test_block', 'test_value']}
# "the gain is concentrated on old windows": all 3 seeds on dev, 941 and 942 on test block; 942 loses on fresh test windows
assert all(b < a for a, b in age['dev_block', '6+'])
assert [b < a for a, b in age['test_block', '6+']] == [False, True, True] and age['test_block', '0'][2][1] > age['test_block', '0'][2][0]
f5 = {k: ([r[k]['pct_600'] for r in g('f5')], [r[k]['pct_1200'] for r in g('f5')]) for k in ['scatter', 'block']}
assert sum(b > a for a, b in zip(*f5['scatter'])) == 3  # the scatter cost grows with budget in 3 of 3 seeds

# Gaia chart: change in MSE against the scatter-trained age-aware GRU, dev and test
COL.update({'g940': 'var(--s1)', 'g941': 'var(--s3)', 'g942': 'var(--s2)'})
NAME.update({f'g{s}': f'seed {s}' for s in SEEDS})
rows = [('dev, scatter', dev['scatter']), ('dev, block', dev['block']),
        ('test, scatter', test['scatter']), ('test, block', test['block']), ('test, value', test['value'])]
lo = min(c['lo'] for _, cs in rows for c in cs)
hi = max(c['hi'] for _, cs in rows for c in cs)
gaia_chart = dot_groups('gaia', "Fill-then-forecast against the scatter-trained age-aware GRU: change in MSE, all windows",
                        [(lab, {f'g{s}': {'mean': c['pct'], 'min': c['lo'], 'max': c['hi']} for s, c in zip(SEEDS, cs)}) for lab, cs in rows],
                        [f'g{s}' for s in SEEDS], '% change in MSE (negative = better)', lo - 1, hi + 1, [(0, 'no change')],
                        span='95% interval', whisker='line = 95% block-bootstrap interval')

gaia = {
    'E0_GAP': per_seed(e0_gap, lambda v: f(v, 4)), 'E0_AGE': f(e0_age, 4),
    'E2_S0': per_seed(e2_s0, lambda v: f(v, 3)), 'E2_EARLY': f(max(e2_early), 4),
    'E3': per_seed(e3, lambda v: f'{100 * v:.0f}%'),
    'E4': ', '.join(f'{s}: {a:.3f} → {b:.3f}' for s, a, b in zip(SEEDS, e4_short, e4_full)), 'E4_HITS': str(e4_hits),
    'E5_N': span(g('e5.n_matched'), str), 'E5_ALL': per_seed(e5_all, lambda v: f(v, 4)),
    'E5_M': per_seed(e5_m, lambda v: f'{v:+.4f}'), 'E5_SMALL': str(e5_small),
    'E5_MIX': ', '.join(f'{s}: {a:.3f} → {b:.3f}' for s, a, b in zip(SEEDS, e5_sc, e5_mix)),
    'F1': ', '.join(f'{s}: {a:.3f} vs {b:.3f}' for s, a, b in zip(SEEDS, f1_fil, f1_fwd)),
    'F1_AGE1': span(f1_age1, lambda v: f(v, 1)),
    'F3_B': per_seed(dev['block'], ci), 'F3_S': per_seed(dev['scatter'], ci), 'F3_MIX_HITS': str(mix_hits),
    'SC_FAIL': str(sc_fail),
    'F4_S': per_seed(test['scatter'], ci), 'F4_B': per_seed(test['block'], ci), 'F4_V': per_seed(test['value'], ci),
    'P1_HITS': str(p1_hits), 'P2B_HITS': str(p2b_hits), 'P3A_HITS': str(p3a_hits), 'P3B_HITS': str(p3b_hits),
    'BIAS': ', '.join(f'{s}: {a:+.2f} vs {b:+.2f}' for s, a, b in zip(SEEDS, bias_fwd, bias_fil)),
    'FILL_B': ', '.join(f'{s}: {b:.2f} vs {a:.2f}' for s, (a, b) in zip(SEEDS, fill_mse['block'])),
    'FILL_V': ', '.join(f'{s}: {b:.2f} vs {a:.2f}' for s, (a, b) in zip(SEEDS, fill_mse['value'])),
    'GAP940': f'{gap940[1]:+.4f} on test, {gap940[0]:+.4f} on dev',
    'F5_S': ', '.join(f'{s}: {pc(a)} → {pc(b)}' for s, a, b in zip(SEEDS, *f5['scatter'])),
    'F5_B': ', '.join(f'{s}: {pc(a)} → {pc(b)}' for s, a, b in zip(SEEDS, *f5['block'])),
    'AGE6_DEV': arrows(age['dev_block', '6+']), 'AGE6_TB': arrows(age['test_block', '6+']),
    'AGE6_TV': arrows(age['test_value', '6+']), 'AGE0_TB': arrows(age['test_block', '0']),
    'AGE6_N_DEV': age_n['dev_block'], 'AGE6_N_TB': age_n['test_block'], 'AGE6_N_TV': age_n['test_value'],
    'CHART': gaia_chart,
}

V = {f'S1.{k}': v for k, v in P1.subs.items()}
V.update({f'S2.{k}': v for k, v in P2.subs.items()})
V.update({f'S3.{k}': v for k, v in P3.subs.items()})
V.update({f'G.{k}': v for k, v in gaia.items()})
RU = {f'S1.{k}': P1.tr(v) for k, v in P1.subs.items()}
RU.update({f'S2.{k}': P2.tr(v) for k, v in P2.subs.items()})
RU.update({f'S3.{k}': P3.tr(v) for k, v in P3.subs.items()})
RU.update({f'G.{k}': tr(v) for k, v in gaia.items()})


def render(template, values, out):
  text = (ROOT / 'report' / template).read_text()
  for k in re.findall(r'\{\{([A-Z0-9_.]+)\}\}', text):
    text = text.replace('{{' + k + '}}', values[k])
  assert '{{' not in text, text[text.index('{{'):text.index('{{') + 40]
  ids = re.findall(r'<figure class="chart" id="([a-z_0-9]+)"', text)
  assert len(ids) == len(set(ids)), ids
  (ROOT / 'report' / out).write_text(text)
  print('wrote report/' + out, len(text), 'bytes')


render('template_summary.html', V, 'summary.html')
render('template_summary_ru.html', RU, 'summary_ru.html')
render('template_paper.md', V, 'paper.md')
