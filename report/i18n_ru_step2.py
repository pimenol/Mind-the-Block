"""Russian strings for the chart and table HTML that build_step2.py makes.

Same scheme as i18n_ru.py: longest phrases first, then "a to b" ranges.
"""
from i18n_ru import RANGE

TR = {
    # series and legend names (build_step2.NAME, line-chart labels)
    'Kalman filter (best possible)': 'Фильтр Калмана (лучший возможный)',
    'GRU, starter (forward fill)': 'GRU, исходная (forward fill)',
    'GRU with age input': 'GRU со входом возраста',
    'GRU, decayed fill on sensor 0 only': 'GRU, затухающее заполнение только сенсора 0',
    'GRU, decayed fill on all sensors': 'GRU, затухающее заполнение всех сенсоров',
    'Starter GRU, fresh windows (age 0)': 'Исходная GRU, свежие окна (возраст 0)',
    'Starter GRU, stale windows (age 3+)': 'Исходная GRU, старые окна (возраст 3+)',
    'Decayed fill, fresh windows': 'Затухающее заполнение, свежие окна',
    'Decayed fill, stale windows': 'Затухающее заполнение, старые окна',
    'Decayed fill, sensor 0': 'Затухающее заполнение, сенсор 0',
    'Decayed fill, all sensors': 'Затухающее заполнение, все сенсоры',
    'One quantile, scatter calibration': 'Один квантиль, калибровка scatter',
    'One quantile, + synthetic outages': 'Один квантиль, + синтетические пропуски',
    'Per age bin, scatter calibration': 'По интервалам возраста, калибровка scatter',
    'Per age bin, + synthetic outages': 'По интервалам возраста, + синтетические пропуски',
    'one quantile, scatter calibration': 'один квантиль, калибровка scatter',
    'one quantile, + synthetic outages': 'один квантиль, + синтетические пропуски',
    'per age bin, scatter calibration': 'по интервалам возраста, калибровка scatter',
    'per age bin, + synthetic outages': 'по интервалам возраста, + синтетические пропуски',
    'seed 9': 'сид 9',
    # chart titles, axes, reference lines
    'H7: extra error on stale windows (age 3+), above the Kalman filter, block mask (MSE)':
        'H7: лишняя ошибка на старых окнах (возраст 3+) сверх фильтра Калмана, маска block (MSE)',
    'MSE above the Kalman filter on the same windows (mean of 5 inits)':
        'MSE сверх фильтра Калмана на тех же окнах (среднее по 5 инициализациям)',
    'Post-hoc: how much of the stale excess is also there on fresh windows (MSE above the Kalman filter)':
        'Post-hoc: какая часть лишней ошибки старых окон есть и на свежих окнах (MSE сверх фильтра Калмана)',
    'MSE above the Kalman filter (mean of 5 inits)': 'MSE сверх фильтра Калмана (среднее по 5 инициализациям)',
    'H7m: trust in the last real sensor-0 reading, by its age (mean of 3 seeds)':
        'H7m: доверие к последнему настоящему показанию сенсора 0 по его возрасту (среднее по 3 сидам)',
    'age of the sensor-0 value at the forecast origin (steps)': 'возраст значения сенсора 0 в точке прогноза (шаги)',
    'trust (forecast change per unit)': 'доверие (изменение прогноза на единицу)',
    'H7m limit (0.15)': 'порог H7m (0.15)',
    'Coverage by sensor-0 age at the origin, block mask, starter GRU (mean of 3 seeds)':
        'Покрытие по возрасту сенсора 0 в точке прогноза, маска block, исходная GRU (среднее по 3 сидам)',
    'sensor-0 age at the forecast origin (steps)': 'возраст сенсора 0 в точке прогноза (шаги)',
    'share of targets inside the 90% interval': 'доля таргетов внутри 90% интервала',
    'share of targets inside the interval': 'доля таргетов внутри интервала',
    'dashed line: target coverage': 'пунктир: целевое покрытие',
    'C1 to C3: coverage on stale windows (age 3+), block mask, starter GRU':
        'C1–C3: покрытие на старых окнах (возраст 3+), маска block, исходная GRU',
    'The same, pooled over 10 more block-mask draws (more distinct outages)':
        'То же, по 10 дополнительным выборкам маски block (больше разных пропусков)',
    'line = range over the 5 inits': 'линия = разброс по 5 инициализациям',
    '>limit<': '>порог<', '>target<': '>цель<',
    '(inits ': '(инициализации ',
    # table rows
    'Kalman filter (reference)': 'Фильтр Калмана (ориентир)',
    'Decayed persistence': 'Затухающий persistence',
    'GRU, decayed fill, sensor 0': 'GRU, затухающее заполнение, сенсор 0',
    'GRU, decayed fill, all sensors': 'GRU, затухающее заполнение, все сенсоры',
    'GRU, age input': 'GRU, вход с возрастом',
    'GRU, starter': 'GRU, исходная',
    'starter GRU, ': 'исходная GRU, ',
    'decayed fill, ': 'затухающее заполнение, ',
    # words inside text values
    ' vs ': ' против ',
}


def tr(s):
  for en in sorted(TR, key=len, reverse=True):
    s = s.replace(en, TR[en])
  return RANGE.sub(r'от \1 до \2', s)
