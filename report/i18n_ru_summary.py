"""Russian strings for the values that build_summary.py makes itself (Gaia's
section). Values taken from the other builders use their own tr()."""
from i18n_ru import RANGE
from i18n_ru_final import TR as FINAL

TR = dict(FINAL)
TR.update({
    "Fill-then-forecast against the scatter-trained age-aware GRU: change in MSE, all windows":
        'Fill-then-forecast против GRU со входом возраста, обученной на scatter: изменение MSE, все окна',
    '% change in MSE (negative = better)': '% изменения MSE (меньше нуля — лучше)',
    'dev, scatter': 'dev, scatter', 'dev, block': 'dev, block',
    'test, scatter': 'тест, scatter', 'test, block': 'тест, block', 'test, value': 'тест, value',
    'seed ': 'сид ',
    ' on dev': ' на dev',
})


def tr(s):
  for k in sorted(TR, key=len, reverse=True):
    s = s.replace(k, TR[k])
  return RANGE.sub(r'от \1 до \2', s)
