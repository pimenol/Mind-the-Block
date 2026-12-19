"""Russian strings for the chart and table HTML that build_final.py makes.

Same scheme as i18n_ru_step2.py: longest phrases first, then "a to b" ranges.
"""
from i18n_ru import RANGE
from i18n_ru_step2 import TR as STEP2

TR = dict(STEP2)
TR.update({
    '% change in MSE against the age-aware starter GRU': '% изменения MSE относительно исходной GRU со входом возраста',
    '% change in MSE on stale windows (negative = better)': '% изменения MSE на старых окнах (меньше нуля — лучше)',
    'All windows: change in MSE against the age-aware starter GRU':
        'Все окна: изменение MSE относительно исходной GRU со входом возраста',
    'Stale windows (age 3+): change in MSE against the age-aware starter GRU':
        'Старые окна (возраст 3+): изменение MSE относительно исходной GRU со входом возраста',
    'Coverage on stale windows (age 3+) on the test period, starter GRU':
        'Покрытие на старых окнах (возраст 3+) в тестовом периоде, исходная GRU',
    'Decayed fill against the starter GRU: change in stale-window MSE (age 3+)':
        'Затухающее заполнение против исходной GRU: изменение MSE на старых окнах (возраст 3+)',
    'Error of the held sensor-0 value at the origin, stale windows (fill minus the hidden reading)':
        'Ошибка удерживаемого значения сенсора 0 в точке прогноза, старые окна (заполнение минус скрытое показание)',
    'T7m: trust in the last real sensor-0 reading by its age, test block mask (mean of 3 seeds)':
        'T7m: доверие к последнему настоящему показанию сенсора 0 по его возрасту, тестовая маска block (среднее по 3 сидам)',
    'mean signed error in sensor units (negative = too low)': 'средняя ошибка со знаком в единицах сенсора (меньше нуля — слишком низко)',
    'line = 95% block-bootstrap interval': 'линия = 95% интервал блочного бутстрепа',
    'Decayed fill, block mask': 'Затухающее заполнение, маска block',
    'Decayed fill, value mask': 'Затухающее заполнение, маска value',
    'Forward fill, block mask': 'Forward fill, маска block',
    'Forward fill, value mask': 'Forward fill, маска value',
    'Decayed persistence (no training)': 'Затухающий persistence (без обучения)',
    'GRU, mixed-mask training': 'GRU, обучение на смешанной маске',
    'GRU, decayed fill': 'GRU, затухающее заполнение',
    'GRU, starter': 'GRU, исходная',
    'Kalman filter': 'Фильтр Калмана',
    'T7m limit (0.15)': 'порог T7m (0.15)',
    'dev, block mask': 'dev, маска block',
    'test, block mask': 'тест, маска block',
    'test, value mask': 'тест, маска value',
    '>no change<': '>нет изменения<',
    '(95% interval ': '(95% интервал ',
    ' on dev, ': ' на dev, ', ' on test': ' на тесте',
})


def tr(s):
  for k in sorted(TR, key=len, reverse=True):
    s = s.replace(k, TR[k])
  return RANGE.sub(r'от \1 до \2', s)
