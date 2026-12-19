"""Number formats and SVG charts shared by build_step2.py and build_final.py.
Each build script fills COL (series color), NAME (legend name) and OPACITY."""
import numpy as np

SEEDS = [940, 941, 942]
COL, NAME, OPACITY = {}, {}, {}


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


def hbar_groups(cid, title, groups, keys, xlab, w=640, row=22, signed=False, fmt=None):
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
      out.append(f'<text class="dlabel" x="{max(X(v), X(0)) + 6:.1f}" y="{y + row / 2 + 1:.1f}">{fmt(v) if fmt else fs(v) if signed else f(v)}</text>')
  out.append(f'<text class="axis" x="{(pl + w - pr) / 2}" y="{h - 4}" text-anchor="middle">{xlab}</text></svg></div>')
  out.append('<div class="legend">' + ''.join(
      f'<span><i style="background:{COL[k]};opacity:{OPACITY.get(k, 1)}"></i>{NAME[k]}</span>' for k in keys)
      + '</div></figure>')
  return ''.join(out)


def dot_groups(cid, title, groups, keys, xlab, lo, hi, refs, w=640, row=20, span='inits',
               whisker='line = range over the 5 inits'):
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
                 f'data-tip="{lab} | {NAME[k]}: {sm["mean"]:.3f} ({span} {sm["min"]:.3f} to {sm["max"]:.3f})"/>')
  out.append(f'<text class="axis" x="{(pl + w - pr) / 2}" y="{h - 4}" text-anchor="middle">{xlab}</text></svg></div>')
  out.append('<div class="legend">' + ''.join(f'<span><i style="background:{COL[k]}"></i>{NAME[k]}</span>' for k in keys)
             + f'<span>{whisker}</span></div></figure>')
  return ''.join(out)
