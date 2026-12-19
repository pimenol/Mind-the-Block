# Mind the Block (Project 04): full project log

This file records everything done in the project up to 2026-12-19: the question, the set-up, every experiment, every result with its per-seed numbers, the failed checks and the open items. `report/build_project_log.py` writes it from `results/*.json`. Do not edit the numbers by hand.

**How to read the numbers**

- Three data seeds: 940, 941, 942. The seed is the unit of replication. Where a cell lists three values, the order is 940, 941, 942.
- Each GRU result is a mean over 5 initializations inside a seed. `a [b, c]` means the mean, then the lowest and the highest initialization.
- RMSE and MSE are in original sensor units. Lower is better. Seed 942 has a larger error scale (MSE about 3.6 times that of 940), so a mean over seeds mostly shows 942.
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

## 1. Short version

**Question.** A forecaster is trained on scattered missing readings. The same share of readings is then removed in 8-step outages ("blocks"). The error goes up. Why?

**Diagnosis (dev).**

- 52% to 90% of the GRU's extra error under blocks is model failure, not lost information (940: 52%, 941: 82%, 942: 90%). The reference is a Kalman filter that knows the true generator and sees the same 24 steps.
- The trigger is an old value at the forecast origin. Forward fill repeats the last reading, and the GRU does not discount it by its age. From age 0 to age 9+, the GRU's trust in the last sensor-0 reading goes 940: 0.23 → 0.34, 941: 0.22 → 0.32, 942: 0.18 → 0.17. The Kalman filter goes 940: 0.30 → 0.02, 941: 0.26 → 0.01, 942: 0.39 → 0.01.
- Lost history is not the cause. An outage that ends 8 or 16 steps before the origin costs about nothing.
- More training, more units, block training, a clean target, Adam and a small transformer do not remove the error. Real Beijing PM2.5 data shows the same trust curve, but the cost there is small.

**Responses.**

- *Decayed fill* pulls an old value toward the sensor mean. On test blocks it lowers the stale-window MSE in 3 of 3 seeds (940: -5%, 941: -11%, 942: -18%). When high values are more likely to be hidden, it raises it in 3 of 3 seeds (940: +3%, 941: +11%, 942: +2%).
- *Intervals by data age* use one conformal quantile per age bin. On test blocks they cover stale windows at 940: 0.94, 941: 0.86, 942: 0.88 (target 0.90). One quantile for all windows gives 940: 0.92, 941: 0.80, 942: 0.80.
- *Fill-then-forecast* (Gaia) estimates missing readings from the other sensors. On stale test windows under the value mask it lowers the MSE in 2 of 3 seeds (940: -16%, 941: -15%, 942: +2%). It can cost accuracy on scattered gaps (up to +4.4%). All three of its registered test predictions were falsified.

**What was rejected.** H2 (lost history), H6 (noisy targets), T3 (the transformer keeps the age), H7 (decayed fill removes at least half of the stale excess) and L2 (age-conditional coverage breaks under the value mask). Section 12 lists all verdicts.

## 2. Task, data and baseline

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

## 3. Rules, measures and timeline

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

## 4. Step 1: what causes the gap (E0 to E5)

All of Step 1 is on dev. Hypotheses: H1 stale value at the origin, H2 lost history, H3 scatter training never shows old values, H4 the GRU does not use the other sensors.

### E0. Baseline and exposure

Five starts per seed, plus an arm that sees only the filled values. Init 0 gives the numbers in `VALIDATION.json`.

| Seed | Model | Scatter RMSE | Block RMSE | Gap |
| --- | --- | --- | --- | --- |
| 940 | GRU, ages zeroed | 0.4621 [0.4604, 0.4641] | 0.4797 [0.4762, 0.4830] | +0.0176 |
| 940 | GRU, age input | 0.4621 [0.4604, 0.4641] | 0.4800 [0.4764, 0.4835] | +0.0179 |
| 940 | GRU, fills only | 0.4622 [0.4603, 0.4644] | 0.4793 [0.4773, 0.4822] | +0.0171 |
| 940 | Persistence | 0.5518 | 0.5899 | +0.0381 |
| 940 | Kalman, full history | 0.4453 | 0.4541 | +0.0088 |
| 940 | Kalman, sensor 0 only | 0.4559 | 0.4606 | +0.0047 |
| 941 | GRU, ages zeroed | 0.5200 [0.5151, 0.5248] | 0.5278 [0.5237, 0.5298] | +0.0078 |
| 941 | GRU, age input | 0.5200 [0.5151, 0.5248] | 0.5274 [0.5238, 0.5296] | +0.0074 |
| 941 | GRU, fills only | 0.5230 [0.5200, 0.5276] | 0.5295 [0.5260, 0.5317] | +0.0066 |
| 941 | Persistence | 0.5800 | 0.5953 | +0.0153 |
| 941 | Kalman, full history | 0.4447 | 0.4463 | +0.0017 |
| 941 | Kalman, sensor 0 only | 0.4493 | 0.4499 | +0.0006 |
| 942 | GRU, ages zeroed | 0.8725 [0.8615, 0.8782] | 0.9078 [0.8918, 0.9149] | +0.0353 |
| 942 | GRU, age input | 0.8724 [0.8614, 0.8781] | 0.9076 [0.8916, 0.9152] | +0.0352 |
| 942 | GRU, fills only | 0.8772 [0.8606, 0.8853] | 0.9108 [0.8910, 0.9182] | +0.0336 |
| 942 | Persistence | 1.0241 | 1.0890 | +0.0649 |
| 942 | Kalman, full history | 0.7056 | 0.7098 | +0.0042 |
| 942 | Kalman, sensor 0 only | 0.7089 | 0.7310 | +0.0221 |

The age input changes the block RMSE by at most 0.00036 for the scatter-trained GRU, 0.00026 for the block-trained and 0.00029 for the mixed-trained GRU. The GRU does not use it.

Exposure: equal counts do not give equal ages.

| Seed | Mask | Windows | Mean age, sensor 0 | Age 3+ | Mean age, all | Sensors not fresh at origin | Sensor-0 readings per window | Lowest | Mean sensor-0 gap | Longest | Sensor 0 and another missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter | 932 | 0.40 | 2.1% | 0.38 | 1.66 | 17.2 | 12 | 1.4 | 6 | 21.7% |
| 940 | block | 932 | 1.73 | 20.7% | 1.75 | 1.67 | 17.1 | 6 | 5.8 | 17 | 23.0% |
| 941 | scatter | 939 | 0.36 | 1.4% | 0.37 | 1.66 | 17.5 | 11 | 1.4 | 4 | 21.8% |
| 941 | block | 939 | 2.24 | 21.3% | 2.01 | 1.66 | 17.3 | 0 | 5.9 | 33 | 22.2% |
| 942 | scatter | 936 | 0.39 | 2.0% | 0.39 | 1.68 | 17.3 | 12 | 1.4 | 6 | 22.9% |
| 942 | block | 936 | 1.50 | 19.0% | 1.60 | 1.67 | 17.5 | 7 | 5.2 | 16 | 21.8% |

### E1. Error by the age of sensor 0

Each window is scored under both masks. The table shows block MSE minus scatter MSE, for windows where sensor 0 is fresh under scatter, grouped by its age under block.

| Seed | Age under block | Windows | GRU | Kalman | Kalman, sensor 0 only | Persistence |
| --- | --- | --- | --- | --- | --- | --- |
| 940 | 0 | 504 | +0.002 | +0.002 | +0.000 | +0.000 |
| 940 | 1 | 16 | +0.010 | -0.005 | -0.024 | -0.019 |
| 940 | 2 | 14 | +0.007 | +0.006 | -0.029 | +0.026 |
| 940 | 3-4 | 30 | +0.057 | +0.035 | +0.055 | +0.242 |
| 940 | 5-8 | 61 | +0.107 | +0.055 | +0.062 | +0.307 |
| 940 | 9+ | 40 | +0.091 | -0.004 | +0.010 | +0.259 |
| 941 | 0 | 515 | +0.010 | +0.001 | +0.000 | +0.000 |
| 941 | 1 | 11 | -0.011 | +0.000 | +0.004 | -0.003 |
| 941 | 2 | 17 | +0.011 | +0.015 | +0.051 | +0.060 |
| 941 | 3-4 | 33 | -0.034 | +0.003 | +0.004 | -0.055 |
| 941 | 5-8 | 51 | -0.004 | -0.003 | +0.001 | +0.114 |
| 941 | 9+ | 59 | +0.059 | +0.004 | +0.003 | +0.253 |
| 942 | 0 | 502 | +0.031 | +0.000 | +0.000 | +0.000 |
| 942 | 1 | 17 | +0.041 | +0.019 | -0.038 | -0.044 |
| 942 | 2 | 19 | +0.001 | +0.008 | +0.030 | +0.057 |
| 942 | 3-4 | 25 | +0.100 | +0.077 | +0.078 | +0.281 |
| 942 | 5-8 | 72 | +0.125 | +0.031 | +0.095 | +0.345 |
| 942 | 9+ | 40 | +0.596 | +0.030 | +0.503 | +2.246 |

Split of the whole MSE gap. "Composition" is the part from having more old origins. "Within age" is the part at equal age. "Fresh origins" compares all age-0 windows of each mask. "Fresh under both" uses the same windows.

| Seed | Model | MSE gap | Composition | Within age | Fresh origins | Fresh under both |
| --- | --- | --- | --- | --- | --- | --- |
| 940 | GRU | +0.0166 | -0.0046 | +0.0212 | +0.0034 | +0.0020 |
| 940 | Persistence | +0.0435 | +0.0044 | +0.0391 | +0.0029 | +0.0000 |
| 940 | Kalman | +0.0079 | -0.0129 | +0.0208 | -0.0028 | +0.0016 |
| 940 | Kalman, sensor 0 only | +0.0043 | -0.0037 | +0.0079 | -0.0038 | +0.0000 |
| 941 | GRU | +0.0081 | +0.0013 | +0.0068 | +0.0212 | +0.0099 |
| 941 | Persistence | +0.0180 | -0.0107 | +0.0287 | +0.0124 | +0.0000 |
| 941 | Kalman | +0.0015 | +0.0066 | -0.0052 | +0.0093 | +0.0009 |
| 941 | Kalman, sensor 0 only | +0.0005 | +0.0077 | -0.0071 | +0.0087 | +0.0002 |
| 942 | GRU | +0.0629 | +0.0253 | +0.0376 | +0.0421 | +0.0312 |
| 942 | Persistence | +0.1371 | +0.0327 | +0.1044 | +0.1481 | +0.0000 |
| 942 | Kalman | +0.0060 | +0.0699 | -0.0639 | -0.0041 | -0.0001 |
| 942 | Kalman, sensor 0 only | +0.0319 | +0.0657 | -0.0338 | -0.0038 | -0.0003 |

Windows that are fresh under both masks, by the number of sensor-0 steps missing inside the block window (a check of H2 on the real masks):

| Seed | Missing sensor-0 steps | Windows | GRU | Kalman |
| --- | --- | --- | --- | --- |
| 940 | 0-2 | 229 | -0.0022 | +0.0012 |
| 940 | 3-5 | 32 | +0.0135 | +0.0068 |
| 940 | 6-8 | 90 | +0.0072 | +0.0022 |
| 940 | 9-24 | 153 | +0.0028 | +0.0006 |
| 941 | 0-2 | 256 | +0.0099 | +0.0003 |
| 941 | 3-5 | 24 | +0.0112 | +0.0018 |
| 941 | 6-8 | 113 | +0.0057 | -0.0002 |
| 941 | 9-24 | 122 | +0.0133 | +0.0030 |
| 942 | 0-2 | 207 | +0.0488 | +0.0005 |
| 942 | 3-5 | 35 | +0.0423 | -0.0051 |
| 942 | 6-8 | 107 | +0.0206 | +0.0001 |
| 942 | 9-24 | 153 | +0.0124 | +0.0002 |

Persistence loses nothing when sensor 0 is fresh. The GRU loses most on old windows, where the Kalman filter loses much less. Bins for ages 1 to 4 hold few windows and are noisy.

### E2. One 8-step outage moved through the window

Start from the scatter windows. Add one 8-step outage that ends 0, 4, 8 or 16 steps before the origin. Cells show the added MSE in that order. Windows per seed: 907, 914, 912.

| Seed | Outage on | GRU | Kalman | Kalman, sensor 0 only | Persistence |
| --- | --- | --- | --- | --- | --- |
| 940 | sensor 0 | +0.0494 / +0.0001 / +0.0000 / +0.0000 | +0.0008 / -0.0003 / +0.0000 / +0.0000 | +0.0336 / +0.0001 / +0.0000 / +0.0000 | +0.1699 / +0.0009 / +0.0000 / +0.0000 |
| 940 | 5 others | +0.0129 / -0.0004 / +0.0000 / +0.0000 | +0.0098 / +0.0001 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| 940 | all six | +0.0784 / -0.0002 / +0.0000 / +0.0000 | +0.0427 / +0.0000 / +0.0000 / +0.0000 | +0.0336 / +0.0001 / +0.0000 / +0.0000 | +0.1699 / +0.0009 / +0.0000 / +0.0000 |
| 941 | sensor 0 | +0.0695 / +0.0007 / +0.0000 / +0.0000 | +0.0028 / +0.0000 / +0.0000 / +0.0000 | +0.0340 / +0.0000 / +0.0000 / +0.0000 | +0.2605 / +0.0001 / +0.0000 / +0.0000 |
| 941 | 5 others | +0.0587 / +0.0037 / +0.0002 / +0.0000 | +0.0044 / +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| 941 | all six | +0.1589 / +0.0044 / +0.0002 / +0.0000 | +0.0382 / +0.0000 / +0.0000 / +0.0000 | +0.0340 / +0.0000 / +0.0000 / +0.0000 | +0.2605 / +0.0001 / +0.0000 / +0.0000 |
| 942 | sensor 0 | +0.1631 / -0.0019 / +0.0022 / +0.0002 | +0.0102 / +0.0000 / +0.0000 / +0.0000 | +0.0826 / -0.0002 / +0.0000 / +0.0000 | +1.0940 / +0.0110 / +0.0000 / +0.0000 |
| 942 | 5 others | +0.1896 / -0.0066 / +0.0008 / +0.0003 | +0.0051 / +0.0003 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| 942 | all six | +0.4306 / -0.0065 / +0.0035 / +0.0005 | +0.0851 / +0.0002 / +0.0000 / +0.0000 | +0.0826 / -0.0002 / +0.0000 / +0.0000 | +1.0940 / +0.0110 / +0.0000 / +0.0000 |

Only an outage that reaches the origin costs error. At 8 or 16 steps the GRU cost is at most 0.0035 in size. On sensor 0 at the origin the GRU loses 0.049 to 0.163 and the Kalman filter 0.001 to 0.010. This is the cleanest test, because only the position changes. H2 is rejected.

### E3. Information lost or model failure

The Kalman filter restarts on each 24-step window, so it sees only what the GRU sees. Its block-minus-scatter gap is the information the mask removes. The rest of the GRU gap is model failure. "Stale" here means age 0 under scatter and 5 or more under block.

| Seed | GRU MSE gap | Kalman gap, 24 steps | Kalman gap, full history | Model failure | GRU, stale | Kalman, stale | GRU, fresh | Kalman, fresh | Kalman scatter RMSE | Kalman block RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | 0.0164 | 0.0079 | 0.0079 | 52% | +0.100 | +0.032 | +0.002 | +0.002 | 0.4455 | 0.4543 |
| 941 | 0.0081 | 0.0015 | 0.0015 | 82% | +0.030 | +0.001 | +0.010 | +0.001 | 0.4448 | 0.4465 |
| 942 | 0.0629 | 0.0060 | 0.0060 | 90% | +0.293 | +0.031 | +0.031 | +0.000 | 0.7058 | 0.7100 |

On the same stale windows the GRU loses 940: 3.2, 941: 47.6, 942: 9.5 times as much as the Kalman filter. The 24-step and the full-history filter give almost the same gap, so the information sits inside the window.

Many windows share one outage. Windows / distinct sensor-0 outages under block:

| Seed | Age 3+ | Age 5+ | Age 9+ |
| --- | --- | --- | --- |
| 940 | 193 / 23 | 152 / 23 | 65 / 11 |
| 941 | 200 / 21 | 158 / 21 | 78 / 5 |
| 942 | 178 / 23 | 133 / 23 | 48 / 7 |

### E4. Training on scatter, block or mixed masks

Same budget, start and batch order. "Mixed" takes scatter or block for each window, 50/50. The last six columns give the trust in the last sensor-0 reading by its age at the origin, on dev block windows.

| Seed | Trained on | Age slots | Scatter RMSE | Block RMSE | Gap | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter | zeros | 0.4621 [0.4604, 0.4641] | 0.4797 [0.4762, 0.4830] | +0.0176 | 0.23 | 0.30 | 0.33 | 0.35 | 0.36 | 0.34 |
| 940 | block | zeros | 0.4556 [0.4542, 0.4570] | 0.4752 [0.4744, 0.4763] | +0.0196 | 0.15 | 0.20 | 0.22 | 0.23 | 0.24 | 0.24 |
| 940 | mixed | zeros | 0.4578 [0.4563, 0.4590] | 0.4739 [0.4716, 0.4765] | +0.0161 | 0.20 | 0.26 | 0.29 | 0.30 | 0.31 | 0.30 |
| 940 | scatter | ages | 0.4621 [0.4604, 0.4641] | 0.4800 [0.4764, 0.4835] | +0.0179 | 0.23 | 0.30 | 0.33 | 0.35 | 0.36 | 0.34 |
| 940 | block | ages | 0.4556 [0.4541, 0.4571] | 0.4754 [0.4741, 0.4768] | +0.0199 | 0.15 | 0.20 | 0.22 | 0.23 | 0.24 | 0.23 |
| 940 | mixed | ages | 0.4578 [0.4563, 0.4589] | 0.4741 [0.4715, 0.4769] | +0.0163 | 0.20 | 0.26 | 0.28 | 0.30 | 0.31 | 0.30 |
| 940 | Kalman filter | – | – | – | – | 0.30 | 0.19 | 0.12 | 0.10 | 0.07 | 0.02 |
| 941 | scatter | zeros | 0.5200 [0.5151, 0.5248] | 0.5278 [0.5237, 0.5298] | +0.0078 | 0.22 | 0.29 | 0.30 | 0.31 | 0.32 | 0.32 |
| 941 | block | zeros | 0.5230 [0.5192, 0.5267] | 0.5245 [0.5209, 0.5264] | +0.0015 | 0.16 | 0.20 | 0.21 | 0.21 | 0.22 | 0.22 |
| 941 | mixed | zeros | 0.5214 [0.5182, 0.5247] | 0.5210 [0.5188, 0.5229] | -0.0004 | 0.17 | 0.23 | 0.23 | 0.24 | 0.25 | 0.26 |
| 941 | scatter | ages | 0.5200 [0.5151, 0.5248] | 0.5274 [0.5238, 0.5296] | +0.0074 | 0.22 | 0.29 | 0.30 | 0.31 | 0.32 | 0.32 |
| 941 | block | ages | 0.5228 [0.5190, 0.5266] | 0.5244 [0.5206, 0.5267] | +0.0016 | 0.16 | 0.20 | 0.21 | 0.21 | 0.22 | 0.23 |
| 941 | mixed | ages | 0.5213 [0.5180, 0.5246] | 0.5207 [0.5183, 0.5227] | -0.0006 | 0.17 | 0.23 | 0.23 | 0.24 | 0.25 | 0.26 |
| 941 | Kalman filter | – | – | – | – | 0.26 | 0.12 | 0.08 | 0.06 | 0.04 | 0.01 |
| 942 | scatter | zeros | 0.8725 [0.8615, 0.8782] | 0.9078 [0.8918, 0.9149] | +0.0353 | 0.18 | 0.21 | 0.22 | 0.20 | 0.19 | 0.17 |
| 942 | block | zeros | 0.8865 [0.8736, 0.8968] | 0.9129 [0.8952, 0.9239] | +0.0264 | 0.20 | 0.23 | 0.23 | 0.22 | 0.21 | 0.19 |
| 942 | mixed | zeros | 0.8789 [0.8637, 0.8876] | 0.9086 [0.8872, 0.9194] | +0.0297 | 0.20 | 0.24 | 0.25 | 0.24 | 0.23 | 0.21 |
| 942 | scatter | ages | 0.8724 [0.8614, 0.8781] | 0.9076 [0.8916, 0.9152] | +0.0352 | 0.18 | 0.21 | 0.22 | 0.20 | 0.19 | 0.17 |
| 942 | block | ages | 0.8865 [0.8735, 0.8984] | 0.9126 [0.8947, 0.9234] | +0.0261 | 0.20 | 0.23 | 0.23 | 0.22 | 0.20 | 0.19 |
| 942 | mixed | ages | 0.8788 [0.8636, 0.8879] | 0.9083 [0.8868, 0.9193] | +0.0295 | 0.20 | 0.24 | 0.25 | 0.24 | 0.22 | 0.21 |
| 942 | Kalman filter | – | – | – | – | 0.39 | 0.20 | 0.11 | 0.09 | 0.06 | 0.01 |

Added MSE of an 8-step outage that ends at the origin (E2 design), for each training mask:

| Seed | Outage on | Scatter-trained | Block-trained | Mixed-trained | Kalman |
| --- | --- | --- | --- | --- | --- |
| 940 | sensor 0 | +0.0494 | +0.0301 | +0.0407 | +0.0008 |
| 940 | 5 others | +0.0129 | +0.0306 | +0.0206 | +0.0098 |
| 940 | all six | +0.0784 | +0.0806 | +0.0804 | +0.0427 |
| 941 | sensor 0 | +0.0695 | +0.0479 | +0.0535 | +0.0028 |
| 941 | 5 others | +0.0587 | +0.0595 | +0.0603 | +0.0044 |
| 941 | all six | +0.1589 | +0.1341 | +0.1453 | +0.0382 |
| 942 | sensor 0 | +0.1631 | +0.1606 | +0.1810 | +0.0102 |
| 942 | 5 others | +0.1896 | +0.1177 | +0.1398 | +0.0051 |
| 942 | all six | +0.4306 | +0.3609 | +0.4006 | +0.0851 |

Block training lowers the trust curve in 940 and 941 but not in 942, and in no seed does trust fall to the level of the Kalman filter. The gap closes in seed 941 only. So the fault is in the model, but showing it blocks at this budget does not teach the discount.

### E4b. More training and more units

Age input on, 3 starts per setting. "Stale" is the paired block-minus-scatter MSE at age 5 or more.

| Seed | Trained on | Epochs | Units | Scatter RMSE | Block RMSE | Gap | Stale | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter | 12 | 8 | 0.4625 | 0.4823 | +0.0198 | +0.109 | 0.24 | 0.32 | 0.35 | 0.36 | 0.37 | 0.35 |
| 940 | scatter | 48 | 8 | 0.4615 | 0.4854 | +0.0238 | +0.106 | 0.34 | 0.40 | 0.41 | 0.41 | 0.39 | 0.36 |
| 940 | scatter | 12 | 32 | 0.4594 | 0.4828 | +0.0234 | +0.111 | 0.28 | 0.37 | 0.40 | 0.41 | 0.39 | 0.38 |
| 940 | scatter | 48 | 32 | 0.4687 | 0.5152 | +0.0465 | +0.135 | 0.23 | 0.32 | 0.36 | 0.39 | 0.39 | 0.38 |
| 940 | block | 12 | 8 | 0.4549 | 0.4757 | +0.0208 | +0.069 | 0.16 | 0.20 | 0.22 | 0.23 | 0.24 | 0.24 |
| 940 | block | 48 | 8 | 0.4447 | 0.4660 | +0.0213 | +0.048 | 0.23 | 0.25 | 0.24 | 0.21 | 0.17 | 0.17 |
| 940 | block | 12 | 32 | 0.4509 | 0.4716 | +0.0206 | +0.057 | 0.20 | 0.26 | 0.27 | 0.25 | 0.22 | 0.21 |
| 940 | block | 48 | 32 | 0.4528 | 0.4739 | +0.0211 | +0.039 | 0.18 | 0.23 | 0.24 | 0.21 | 0.17 | 0.14 |
| 941 | scatter | 12 | 8 | 0.5213 | 0.5282 | +0.0069 | +0.037 | 0.24 | 0.31 | 0.32 | 0.33 | 0.34 | 0.34 |
| 941 | scatter | 48 | 8 | 0.4997 | 0.5135 | +0.0139 | +0.028 | 0.34 | 0.40 | 0.36 | 0.34 | 0.33 | 0.29 |
| 941 | scatter | 12 | 32 | 0.5096 | 0.5240 | +0.0144 | +0.037 | 0.28 | 0.38 | 0.38 | 0.37 | 0.35 | 0.34 |
| 941 | scatter | 48 | 32 | 0.4931 | 0.5157 | +0.0225 | +0.037 | 0.29 | 0.38 | 0.35 | 0.34 | 0.30 | 0.21 |
| 941 | block | 12 | 8 | 0.5231 | 0.5253 | +0.0022 | +0.038 | 0.17 | 0.21 | 0.22 | 0.22 | 0.23 | 0.24 |
| 941 | block | 48 | 8 | 0.5046 | 0.5166 | +0.0120 | +0.036 | 0.22 | 0.27 | 0.26 | 0.25 | 0.23 | 0.22 |
| 941 | block | 12 | 32 | 0.5136 | 0.5216 | +0.0080 | +0.051 | 0.23 | 0.28 | 0.27 | 0.25 | 0.21 | 0.19 |
| 941 | block | 48 | 32 | 0.4976 | 0.5364 | +0.0388 | +0.090 | 0.23 | 0.28 | 0.25 | 0.23 | 0.20 | 0.13 |
| 942 | scatter | 12 | 8 | 0.8755 | 0.9124 | +0.0369 | +0.318 | 0.18 | 0.21 | 0.22 | 0.20 | 0.20 | 0.18 |
| 942 | scatter | 48 | 8 | 0.8762 | 0.9140 | +0.0378 | +0.183 | 0.20 | 0.23 | 0.22 | 0.20 | 0.18 | 0.10 |
| 942 | scatter | 12 | 32 | 0.8625 | 0.8916 | +0.0290 | +0.295 | 0.23 | 0.29 | 0.29 | 0.25 | 0.20 | 0.14 |
| 942 | scatter | 48 | 32 | 0.8845 | 0.9204 | +0.0359 | +0.092 | 0.16 | 0.20 | 0.21 | 0.19 | 0.18 | 0.11 |
| 942 | block | 12 | 8 | 0.8925 | 0.9199 | +0.0274 | +0.308 | 0.19 | 0.22 | 0.23 | 0.23 | 0.22 | 0.21 |
| 942 | block | 48 | 8 | 0.8705 | 0.9089 | +0.0384 | +0.214 | 0.27 | 0.30 | 0.29 | 0.24 | 0.18 | 0.08 |
| 942 | block | 12 | 32 | 0.8684 | 0.8935 | +0.0251 | +0.254 | 0.27 | 0.33 | 0.33 | 0.27 | 0.20 | 0.13 |
| 942 | block | 48 | 32 | 0.9056 | 0.9506 | +0.0451 | +0.206 | 0.22 | 0.28 | 0.30 | 0.28 | 0.21 | 0.04 |

With 4 times more training the trust curve starts to bend down at high age, most clearly for block training. Some 48-epoch, 32-unit models overfit, so read this table for trust, not for RMSE.

### E5. Which sensors' outages cost error

Sensor 0 and the five other sensors get their mask separately. RMSE per cell. The ridge model is a simple learned reference with value × age terms (penalty 1, not tuned).

| Seed | Mask cell | GRU, scatter-trained | GRU, block-trained | Ridge, scatter-trained | Ridge, block-trained | Persistence | Kalman | Kalman, sensor 0 only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | S0 scatter / others scatter | 0.4621 | 0.4556 | 0.4543 | 0.4677 | 0.5518 | 0.4453 | 0.4559 |
| 940 | S0 block / others scatter | 0.4739 | 0.4602 | 0.4652 | 0.4760 | 0.5899 | 0.4465 | 0.4606 |
| 940 | S0 scatter / others block | 0.4675 | 0.4692 | 0.5689 | 0.4829 | 0.5518 | 0.4482 | 0.4559 |
| 940 | S0 block / others block | 0.4797 | 0.4752 | 0.5808 | 0.4906 | 0.5899 | 0.4541 | 0.4606 |
| 941 | S0 scatter / others scatter | 0.5201 | 0.5230 | 0.5277 | 0.5399 | 0.5800 | 0.4447 | 0.4493 |
| 941 | S0 block / others scatter | 0.5239 | 0.5237 | 0.5839 | 0.5504 | 0.5953 | 0.4460 | 0.4499 |
| 941 | S0 scatter / others block | 0.5241 | 0.5227 | 0.7305 | 0.5692 | 0.5800 | 0.4469 | 0.4493 |
| 941 | S0 block / others block | 0.5278 | 0.5245 | 0.7798 | 0.5856 | 0.5953 | 0.4463 | 0.4499 |
| 942 | S0 scatter / others scatter | 0.8725 | 0.8865 | 0.8203 | 0.8470 | 1.0241 | 0.7056 | 0.7089 |
| 942 | S0 block / others scatter | 0.8887 | 0.9039 | 0.8905 | 0.8656 | 1.0890 | 0.7107 | 0.7310 |
| 942 | S0 scatter / others block | 0.8921 | 0.8960 | 0.8860 | 0.8518 | 1.0241 | 0.7044 | 0.7089 |
| 942 | S0 block / others block | 0.9078 | 0.9129 | 0.9261 | 0.8698 | 1.0890 | 0.7098 | 0.7310 |

Paired block minus scatter MSE (stale: age 5+ under block, windows 101, 110, 112; fresh under both: 504, 515, 502):

| Seed | Model | Stale | Fresh | All |
| --- | --- | --- | --- | --- |
| 940 | GRU, scatter-trained | +0.1007 | +0.0020 | +0.0166 |
| 940 | GRU, block-trained | +0.0677 | +0.0077 | +0.0183 |
| 940 | Ridge, scatter-trained | +0.3159 | +0.0984 | +0.1309 |
| 940 | Ridge, block-trained | +0.0458 | +0.0150 | +0.0219 |
| 940 | Persistence | +0.2880 | +0.0000 | +0.0435 |
| 940 | Kalman | +0.0314 | +0.0016 | +0.0079 |
| 940 | Kalman, sensor 0 only | +0.0415 | +0.0000 | +0.0043 |
| 941 | GRU, scatter-trained | +0.0298 | +0.0099 | +0.0081 |
| 941 | GRU, block-trained | +0.0329 | -0.0015 | +0.0016 |
| 941 | Ridge, scatter-trained | +0.4397 | +0.3417 | +0.3295 |
| 941 | Ridge, block-trained | +0.2331 | +0.0125 | +0.0514 |
| 941 | Persistence | +0.1886 | +0.0000 | +0.0180 |
| 941 | Kalman | +0.0006 | +0.0009 | +0.0015 |
| 941 | Kalman, sensor 0 only | +0.0017 | +0.0002 | +0.0005 |
| 942 | GRU, scatter-trained | +0.2928 | +0.0312 | +0.0629 |
| 942 | GRU, block-trained | +0.2941 | +0.0106 | +0.0476 |
| 942 | Ridge, scatter-trained | +0.0846 | +0.2537 | +0.1847 |
| 942 | Ridge, block-trained | +0.2558 | +0.0195 | +0.0391 |
| 942 | Persistence | +1.0238 | +0.0000 | +0.1371 |
| 942 | Kalman | +0.0309 | -0.0001 | +0.0060 |
| 942 | Kalman, sensor 0 only | +0.2406 | -0.0003 | +0.0319 |

For the scatter-trained GRU, each part alone (sensor 0, or the five others) gives 31% to 67% of the full RMSE gap. The GRU trusts the held value of every sensor, so H4 holds and is wider than expected.

## 5. Step 1b: why the GRU does not learn the discount (E6, E7)

### E6. Is the age in the hidden state? (H5)

Probes read the GRU state at the origin. They are fit on train windows and scored on dev block windows with balanced accuracy (0.5 is guessing). "Old or not" asks for age 3+ against 0 to 2. "How old" asks for age 3+ against 1 to 2, among windows that are not fresh. The second probe was added after the first run. Stale windows: 192, 200, 178 dev, 286, 309, 281 train.

| Seed | GRU | Old or not, linear | kNN | Shuffled | How old, linear | kNN | Shuffled | Age R² | Jacobian radius | Held steps R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter-trained | 0.809 | 0.761 | 0.500 | 0.685 | 0.592 | 0.502 | -0.42 | 0.60 | 0.15 |
| 940 | mixed-trained | 0.809 | 0.750 | 0.500 | 0.693 | 0.583 | 0.515 | -0.38 | 0.59 | 0.13 |
| 940 | scatter-trained, age input | 0.833 | 0.777 | 0.500 | 0.710 | 0.595 | 0.529 | -0.31 | 0.60 | 0.38 |
| 940 | input window (upper limit) | 0.989 | 0.835 | 0.521 | 0.993 | 0.640 | 0.544 | – | – | – |
| 941 | scatter-trained | 0.694 | 0.610 | 0.500 | 0.671 | 0.571 | 0.515 | -0.35 | 0.60 | 0.08 |
| 941 | mixed-trained | 0.711 | 0.605 | 0.500 | 0.678 | 0.580 | 0.513 | -0.32 | 0.60 | 0.12 |
| 941 | scatter-trained, age input | 0.677 | 0.603 | 0.500 | 0.632 | 0.581 | 0.533 | -0.42 | 0.60 | 0.11 |
| 941 | input window (upper limit) | 0.985 | 0.859 | 0.516 | 1.000 | 0.578 | 0.623 | – | – | – |
| 942 | scatter-trained | 0.761 | 0.632 | 0.500 | 0.654 | 0.539 | 0.515 | -0.26 | 0.65 | 0.08 |
| 942 | mixed-trained | 0.754 | 0.626 | 0.500 | 0.642 | 0.530 | 0.502 | -0.27 | 0.65 | 0.07 |
| 942 | scatter-trained, age input | 0.776 | 0.651 | 0.500 | 0.674 | 0.549 | 0.526 | -0.15 | 0.65 | 0.17 |
| 942 | input window (upper limit) | 0.983 | 0.810 | 0.507 | 1.000 | 0.545 | 0.492 | – | – | – |

"Jacobian radius" is the largest eigenvalue of one memory step with held inputs (1 would be perfect memory). "Held steps R²" asks how well the number of held steps can be read from the state. A negative R² is worse than a constant guess.

A new readout on the frozen state, MSE on dev block windows:

| Seed | GRU | GRU itself, age 3+ | New linear, own windows | New quadratic, own | New linear, mixed windows | New quadratic, mixed | Kalman, age 3+ | GRU, age 0 | Kalman, age 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter-trained | 0.300 | 0.319 | 0.344 | 0.293 | 0.287 | 0.225 | 0.211 | 0.199 |
| 940 | mixed-trained | 0.280 | 0.282 | 0.279 | 0.282 | 0.279 | 0.225 | 0.209 | 0.199 |
| 940 | scatter-trained, age input | 0.301 | 0.327 | 0.352 | 0.298 | 0.287 | 0.225 | 0.212 | 0.199 |
| 941 | scatter-trained | 0.297 | 0.314 | 0.301 | 0.307 | 0.298 | 0.199 | 0.276 | 0.202 |
| 941 | mixed-trained | 0.296 | 0.309 | 0.297 | 0.309 | 0.297 | 0.199 | 0.268 | 0.202 |
| 941 | scatter-trained, age input | 0.296 | 0.311 | 0.300 | 0.307 | 0.300 | 0.199 | 0.276 | 0.202 |
| 942 | scatter-trained | 1.018 | 1.033 | 0.977 | 1.043 | 1.025 | 0.544 | 0.782 | 0.491 |
| 942 | mixed-trained | 1.057 | 1.078 | 1.083 | 1.078 | 1.083 | 0.544 | 0.773 | 0.491 |
| 942 | scatter-trained, age input | 1.021 | 1.034 | 0.974 | 1.039 | 1.028 | 0.544 | 0.781 | 0.491 |

For the mixed-trained GRU the new readout removes at most 1.5% of the stale excess, and in 5 of 6 cases it makes it larger.

Trust in sensor 0 after it has been held for k steps (same windows):

| Seed | Model | k=0 | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 | k=12 | k=16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | Kalman filter | 0.31 | 0.15 | 0.09 | 0.06 | 0.05 | 0.03 | 0.02 | 0.01 | 0.00 |
| 940 | GRU, scatter-trained | 0.22 | 0.31 | 0.34 | 0.35 | 0.35 | 0.36 | 0.36 | 0.36 | 0.36 |
| 940 | GRU, mixed-trained | 0.20 | 0.26 | 0.29 | 0.30 | 0.30 | 0.30 | 0.30 | 0.31 | 0.31 |
| 941 | Kalman filter | 0.26 | 0.08 | 0.03 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| 941 | GRU, scatter-trained | 0.22 | 0.28 | 0.30 | 0.31 | 0.31 | 0.32 | 0.32 | 0.32 | 0.33 |
| 941 | GRU, mixed-trained | 0.17 | 0.22 | 0.23 | 0.24 | 0.24 | 0.24 | 0.25 | 0.25 | 0.25 |
| 942 | Kalman filter | 0.39 | 0.17 | 0.08 | 0.04 | 0.02 | 0.01 | 0.00 | 0.00 | 0.00 |
| 942 | GRU, scatter-trained | 0.18 | 0.21 | 0.21 | 0.20 | 0.19 | 0.19 | 0.18 | 0.18 | 0.19 |
| 942 | GRU, mixed-trained | 0.20 | 0.24 | 0.24 | 0.24 | 0.23 | 0.22 | 0.22 | 0.22 | 0.22 |

The memory settles in a few steps. It keeps "old or not" and loses most of "how old". H5 is partly right: the registered probe bar (0.75) is reached in 2 of 3 seeds, so that part of H5 fails, while the settling and the readout parts hold in 3 of 3.

### E7. Are the targets too noisy to teach the discount? (H6)

The same GRU is trained on mixed masks, but the target is the forecast of the 24-step Kalman filter (a clean teacher), with noise added back in doses. Two more arms: old windows repeated 5 times, and 48 epochs. The teacher is a diagnostic, not a method.

| Seed | Target | Scatter RMSE | Block RMSE | Excess, age 3+ | Excess, age 0 | Excess vs real targets | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | real targets | 0.4578 | 0.4739 | 0.054 [0.045, 0.063] | 0.010 | 1.00 | 0.20 | 0.26 | 0.29 | 0.30 | 0.31 | 0.30 |
| 940 | teacher, no noise | 0.4574 | 0.4741 | 0.058 [0.052, 0.062] | 0.010 | 1.07 | 0.20 | 0.27 | 0.29 | 0.30 | 0.31 | 0.31 |
| 940 | teacher, noise 0.25 | 0.4579 | 0.4755 | 0.063 [0.057, 0.067] | 0.010 | 1.17 | 0.21 | 0.28 | 0.30 | 0.31 | 0.32 | 0.31 |
| 940 | teacher, noise 0.5 | 0.4585 | 0.4771 | 0.069 [0.062, 0.072] | 0.010 | 1.28 | 0.22 | 0.28 | 0.31 | 0.32 | 0.32 | 0.32 |
| 940 | teacher, noise 1 | 0.4604 | 0.4807 | 0.081 [0.072, 0.089] | 0.012 | 1.49 | 0.23 | 0.30 | 0.32 | 0.33 | 0.34 | 0.34 |
| 940 | real targets, old windows 5x | 0.4535 | 0.4686 | 0.015 [0.010, 0.021] | 0.014 | 0.27 | 0.08 | 0.11 | 0.12 | 0.13 | 0.13 | 0.14 |
| 940 | real targets, 48 epochs | 0.4516 | 0.4656 | 0.031 [0.020, 0.047] | 0.006 | 0.58 | 0.29 | 0.32 | 0.31 | 0.29 | 0.26 | 0.24 |
| 940 | teacher, no noise, 48 epochs | 0.4491 | 0.4631 | 0.036 [0.028, 0.041] | 0.002 | 0.67 | 0.32 | 0.34 | 0.33 | 0.29 | 0.27 | 0.27 |
| 941 | real targets | 0.5214 | 0.5210 | 0.098 [0.078, 0.116] | 0.066 | 1.00 | 0.17 | 0.23 | 0.23 | 0.24 | 0.25 | 0.26 |
| 941 | teacher, no noise | 0.5152 | 0.5166 | 0.087 [0.076, 0.098] | 0.064 | 0.89 | 0.19 | 0.25 | 0.27 | 0.28 | 0.29 | 0.29 |
| 941 | teacher, noise 0.25 | 0.5164 | 0.5173 | 0.087 [0.077, 0.099] | 0.065 | 0.89 | 0.19 | 0.25 | 0.26 | 0.27 | 0.28 | 0.29 |
| 941 | teacher, noise 0.5 | 0.5177 | 0.5182 | 0.088 [0.079, 0.102] | 0.066 | 0.90 | 0.19 | 0.25 | 0.26 | 0.27 | 0.28 | 0.28 |
| 941 | teacher, noise 1 | 0.5209 | 0.5207 | 0.091 [0.084, 0.109] | 0.068 | 0.93 | 0.18 | 0.24 | 0.25 | 0.26 | 0.27 | 0.27 |
| 941 | real targets, old windows 5x | 0.5249 | 0.5269 | 0.092 [0.080, 0.103] | 0.076 | 0.94 | 0.03 | 0.03 | 0.02 | 0.02 | 0.01 | 0.01 |
| 941 | real targets, 48 epochs | 0.5058 | 0.5105 | 0.081 [0.052, 0.093] | 0.059 | 0.82 | 0.25 | 0.29 | 0.25 | 0.23 | 0.21 | 0.16 |
| 941 | teacher, no noise, 48 epochs | 0.5010 | 0.5016 | 0.059 [0.039, 0.080] | 0.054 | 0.60 | 0.28 | 0.31 | 0.30 | 0.30 | 0.29 | 0.27 |
| 942 | real targets | 0.8789 | 0.9086 | 0.513 [0.482, 0.557] | 0.283 | 1.00 | 0.20 | 0.24 | 0.25 | 0.24 | 0.23 | 0.21 |
| 942 | teacher, no noise | 0.8614 | 0.8923 | 0.415 [0.388, 0.438] | 0.268 | 0.81 | 0.23 | 0.27 | 0.28 | 0.27 | 0.26 | 0.25 |
| 942 | teacher, noise 0.25 | 0.8601 | 0.8908 | 0.401 [0.377, 0.424] | 0.268 | 0.78 | 0.22 | 0.26 | 0.27 | 0.26 | 0.25 | 0.23 |
| 942 | teacher, noise 0.5 | 0.8594 | 0.8899 | 0.388 [0.365, 0.410] | 0.269 | 0.76 | 0.21 | 0.25 | 0.26 | 0.24 | 0.23 | 0.22 |
| 942 | teacher, noise 1 | 0.8596 | 0.8899 | 0.366 [0.344, 0.384] | 0.275 | 0.71 | 0.19 | 0.23 | 0.23 | 0.22 | 0.21 | 0.20 |
| 942 | real targets, old windows 5x | 0.8846 | 0.9120 | 0.390 [0.369, 0.410] | 0.323 | 0.76 | 0.09 | 0.10 | 0.10 | 0.09 | 0.08 | 0.08 |
| 942 | real targets, 48 epochs | 0.8616 | 0.8922 | 0.462 [0.414, 0.509] | 0.247 | 0.90 | 0.25 | 0.28 | 0.27 | 0.24 | 0.20 | 0.13 |
| 942 | teacher, no noise, 48 epochs | 0.8258 | 0.8534 | 0.357 [0.330, 0.404] | 0.189 | 0.70 | 0.28 | 0.34 | 0.34 | 0.32 | 0.30 | 0.25 |

- The clean teacher keeps 940: 1.07, 941: 0.89, 942: 0.81 of the stale excess. H6 needed 0.5 or less. Trust at age 9+ stays 940: 0.31, 941: 0.29, 942: 0.25. H6 is rejected in 3 of 3 seeds.
- Showing old windows 5 times as often lowers the trust at every age, also at age 0. The GRU moves one fixed weight. It does not learn a weight that depends on age.
- At 48 epochs the GRU keeps 940: 0.58, 941: 0.82, 942: 0.90 of the excess with real targets and 940: 0.67, 941: 0.60, 942: 0.70 with the clean teacher. Learning the discount is possible but slow.
- Two checks did not work as planned. The noise doses do not raise the excess in every seed (it falls in 942). The teacher with full noise should match real targets but gives 940: 1.49, 941: 0.93, 942: 0.71 of their excess. A likely reason: real errors of neighbouring windows are correlated (lag 1: 940: 0.74, 941: 0.76, 942: 0.80, lag 3: 940: 0.41, 941: 0.42, 942: 0.45, lag 6: 940: -0.01, 941: -0.05, 942: -0.01), and the added noise is not.

## 6. Step 1c: a transformer and real data (E8, E9)

### E8. A small transformer and a PyTorch GRU (T1 to T4)

The transformer has 2 layers, 2 heads, width 16, feed-forward 32, dropout 0.1, and is trained with AdamW (learning rate 0.001, weight decay 0.01). It was picked once from 8 settings by dev scatter RMSE. The PyTorch GRU has 8 units and the same optimizer. Budget, windows and batch order equal the NumPy GRU. On dev scatter the transformer is 940: +6.8%, 941: +0.1%, 942: +6.4% against the NumPy GRU in RMSE.

"Failure share" is the mean over starts of (model gap − Kalman gap) / model gap. It is unstable when a start has a small gap, as for the mixed transformer.

| Seed | Model, training | Scatter RMSE | Block RMSE | MSE gap | Failure share | Excess, age 3+ | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | GRU (NumPy), scatter | 0.4623 [0.4606, 0.4643] | 0.4798 [0.4763, 0.4830] | 0.0164 | 0.51 | 0.075 | 0.23 | 0.30 | 0.33 | 0.35 | 0.36 | 0.34 |
| 940 | GRU (PyTorch, Adam), scatter | 0.4559 [0.4531, 0.4640] | 0.4709 [0.4643, 0.4777] | 0.0139 | 0.40 | 0.049 | 0.22 | 0.27 | 0.28 | 0.29 | 0.28 | 0.26 |
| 940 | GRU (PyTorch, Adam), mixed | 0.4510 [0.4470, 0.4559] | 0.4656 [0.4586, 0.4680] | 0.0133 | 0.39 | 0.033 | 0.21 | 0.26 | 0.26 | 0.26 | 0.24 | 0.22 |
| 940 | Transformer, scatter | 0.4938 [0.4851, 0.5012] | 0.5252 [0.5066, 0.5491] | 0.0321 | 0.70 | 0.109 | 0.25 | 0.24 | 0.21 | 0.24 | 0.26 | 0.27 |
| 940 | Transformer, mixed | 0.4750 [0.4626, 0.4857] | 0.4851 [0.4755, 0.5017] | 0.0097 | 0.97 | 0.039 | 0.27 | 0.25 | 0.22 | 0.22 | 0.21 | 0.19 |
| 940 | Transformer, scatter, age input | 0.4940 [0.4877, 0.5026] | 0.5282 [0.5103, 0.5489] | 0.0351 | 0.74 | 0.114 | 0.25 | 0.24 | 0.21 | 0.24 | 0.27 | 0.27 |
| 940 | Transformer, mixed, clean teacher | 0.4492 [0.4445, 0.4550] | 0.4588 [0.4531, 0.4648] | 0.0087 | -0.01 | 0.022 | 0.31 | 0.30 | 0.30 | 0.30 | 0.28 | 0.22 |
| 940 | Transformer, scatter, 48 epochs | 0.5487 [0.5029, 0.5808] | 0.5932 [0.5486, 0.6237] | 0.0508 | 0.76 | 0.197 | 0.17 | 0.18 | 0.16 | 0.17 | 0.17 | 0.22 |
| 941 | GRU (NumPy), scatter | 0.5202 [0.5153, 0.5250] | 0.5279 [0.5238, 0.5300] | 0.0081 | 0.80 | 0.098 | 0.22 | 0.29 | 0.30 | 0.31 | 0.32 | 0.32 |
| 941 | GRU (PyTorch, Adam), scatter | 0.5119 [0.4999, 0.5218] | 0.5191 [0.5078, 0.5295] | 0.0075 | 0.80 | 0.070 | 0.16 | 0.20 | 0.18 | 0.18 | 0.18 | 0.16 |
| 941 | GRU (PyTorch, Adam), mixed | 0.5089 [0.4940, 0.5192] | 0.5125 [0.5032, 0.5228] | 0.0036 | 0.10 | 0.079 | 0.17 | 0.20 | 0.18 | 0.18 | 0.17 | 0.15 |
| 941 | Transformer, scatter | 0.5207 [0.5087, 0.5362] | 0.5391 [0.5291, 0.5516] | 0.0195 | 0.92 | 0.094 | 0.27 | 0.27 | 0.26 | 0.25 | 0.25 | 0.21 |
| 941 | Transformer, mixed | 0.5252 [0.4985, 0.5410] | 0.5308 [0.5042, 0.5483] | 0.0059 | 0.95 | 0.097 | 0.25 | 0.23 | 0.23 | 0.22 | 0.20 | 0.08 |
| 941 | Transformer, scatter, age input | 0.5205 [0.5084, 0.5363] | 0.5389 [0.5295, 0.5479] | 0.0194 | 0.91 | 0.095 | 0.27 | 0.27 | 0.25 | 0.24 | 0.24 | 0.20 |
| 941 | Transformer, mixed, clean teacher | 0.4868 [0.4787, 0.4932] | 0.4975 [0.4907, 0.5009] | 0.0105 | 0.85 | 0.059 | 0.28 | 0.26 | 0.26 | 0.26 | 0.27 | 0.21 |
| 941 | Transformer, scatter, 48 epochs | 0.5723 [0.5408, 0.5946] | 0.6126 [0.5814, 0.6448] | 0.0480 | 0.93 | 0.183 | 0.19 | 0.18 | 0.18 | 0.18 | 0.18 | 0.09 |
| 942 | GRU (NumPy), scatter | 0.8729 [0.8619, 0.8786] | 0.9082 [0.8922, 0.9153] | 0.0629 | 0.90 | 0.475 | 0.18 | 0.21 | 0.22 | 0.20 | 0.19 | 0.17 |
| 942 | GRU (PyTorch, Adam), scatter | 0.8598 [0.8480, 0.8761] | 0.8973 [0.8743, 0.9103] | 0.0659 | 0.90 | 0.509 | 0.21 | 0.25 | 0.25 | 0.24 | 0.21 | 0.11 |
| 942 | GRU (PyTorch, Adam), mixed | 0.8564 [0.8427, 0.8729] | 0.8904 [0.8801, 0.9060] | 0.0592 | 0.89 | 0.513 | 0.23 | 0.27 | 0.27 | 0.24 | 0.21 | 0.11 |
| 942 | Transformer, scatter | 0.9290 [0.8815, 0.9928] | 0.9506 [0.8993, 1.0021] | 0.0407 | 0.70 | 0.646 | 0.21 | 0.21 | 0.21 | 0.21 | 0.23 | 0.12 |
| 942 | Transformer, mixed | 0.8975 [0.8520, 0.9541] | 0.9098 [0.8582, 0.9782] | 0.0228 | 0.84 | 0.620 | 0.27 | 0.27 | 0.27 | 0.26 | 0.23 | 0.10 |
| 942 | Transformer, scatter, age input | 0.9308 [0.8823, 0.9944] | 0.9546 [0.9041, 1.0043] | 0.0450 | 0.76 | 0.662 | 0.21 | 0.21 | 0.19 | 0.21 | 0.23 | 0.13 |
| 942 | Transformer, mixed, clean teacher | 0.8145 [0.8064, 0.8244] | 0.8447 [0.8263, 0.8577] | 0.0502 | 0.87 | 0.398 | 0.30 | 0.30 | 0.30 | 0.30 | 0.30 | 0.18 |
| 942 | Transformer, scatter, 48 epochs | 1.0336 [0.9893, 1.0808] | 1.0443 [0.9979, 1.1060] | 0.0227 | 1.00 | 0.870 | 0.17 | 0.17 | 0.18 | 0.21 | 0.22 | 0.07 |

Outage moved through the window (added MSE at 0 / 8 / 16 steps before the origin), and added MSE when only one sensor group has block masks:

| Seed | Model, training | On sensor 0 | On the 5 others | Block on sensor 0 only | Block on the others only |
| --- | --- | --- | --- | --- | --- |
| 940 | GRU (NumPy), scatter | +0.0494 / +0.0000 / +0.0000 | +0.0129 / +0.0000 / +0.0000 | +0.0109 | +0.0050 |
| 940 | GRU (PyTorch, Adam), scatter | +0.0337 / +0.0000 / +0.0001 | +0.0213 / -0.0007 / +0.0000 | +0.0067 | +0.0064 |
| 940 | GRU (PyTorch, Adam), mixed | +0.0263 / -0.0001 / +0.0003 | +0.0261 / -0.0009 / +0.0000 | +0.0042 | +0.0074 |
| 940 | Transformer, scatter | +0.0349 / +0.0037 / +0.0058 | +0.0232 / +0.0078 / +0.0177 | +0.0102 | +0.0237 |
| 940 | Transformer, mixed | +0.0190 / +0.0000 / +0.0074 | +0.0231 / +0.0094 / +0.0093 | +0.0048 | +0.0033 |
| 940 | Transformer, scatter, age input | +0.0355 / +0.0043 / +0.0064 | +0.0170 / +0.0090 / +0.0191 | +0.0107 | +0.0259 |
| 940 | Transformer, mixed, clean teacher | +0.0223 / -0.0017 / +0.0007 | +0.0179 / +0.0026 / +0.0064 | +0.0037 | +0.0040 |
| 940 | Transformer, scatter, 48 epochs | +0.0334 / +0.0016 / +0.0031 | +0.0400 / +0.0264 / +0.0336 | +0.0018 | +0.0407 |
| 941 | GRU (NumPy), scatter | +0.0695 / +0.0000 / +0.0000 | +0.0587 / +0.0002 / +0.0000 | +0.0040 | +0.0042 |
| 941 | GRU (PyTorch, Adam), scatter | +0.0296 / +0.0003 / +0.0004 | +0.1123 / +0.0029 / +0.0006 | +0.0012 | +0.0053 |
| 941 | GRU (PyTorch, Adam), mixed | +0.0313 / +0.0004 / +0.0006 | +0.0936 / +0.0032 / +0.0002 | +0.0009 | +0.0010 |
| 941 | Transformer, scatter | +0.0423 / +0.0091 / +0.0076 | +0.0349 / +0.0111 / +0.0088 | +0.0058 | +0.0137 |
| 941 | Transformer, mixed | +0.0195 / +0.0041 / +0.0042 | +0.0403 / +0.0110 / +0.0080 | +0.0041 | +0.0015 |
| 941 | Transformer, scatter, age input | +0.0377 / +0.0089 / +0.0075 | +0.0274 / +0.0128 / +0.0122 | +0.0053 | +0.0158 |
| 941 | Transformer, mixed, clean teacher | +0.0209 / +0.0011 / +0.0031 | +0.0402 / +0.0078 / +0.0063 | +0.0019 | +0.0051 |
| 941 | Transformer, scatter, 48 epochs | +0.0462 / +0.0246 / +0.0279 | +0.0540 / +0.0182 / +0.0192 | +0.0229 | +0.0350 |
| 942 | GRU (NumPy), scatter | +0.1631 / +0.0022 / +0.0002 | +0.1896 / +0.0008 / +0.0003 | +0.0286 | +0.0345 |
| 942 | GRU (PyTorch, Adam), scatter | +0.1432 / +0.0115 / +0.0084 | +0.1581 / +0.0132 / +0.0224 | +0.0429 | +0.0274 |
| 942 | GRU (PyTorch, Adam), mixed | +0.1350 / +0.0115 / +0.0076 | +0.1344 / +0.0095 / +0.0169 | +0.0396 | +0.0235 |
| 942 | Transformer, scatter | +0.1159 / -0.0206 / -0.0086 | +0.1200 / +0.0547 / +0.0399 | +0.0669 | -0.0181 |
| 942 | Transformer, mixed | +0.1291 / -0.0090 / -0.0042 | +0.0456 / +0.0499 / +0.0294 | +0.0635 | -0.0219 |
| 942 | Transformer, scatter, age input | +0.1145 / -0.0234 / -0.0107 | +0.1330 / +0.0501 / +0.0394 | +0.0694 | -0.0179 |
| 942 | Transformer, mixed, clean teacher | +0.1235 / +0.0021 / -0.0017 | +0.0874 / +0.0584 / -0.0021 | +0.0364 | +0.0148 |
| 942 | Transformer, scatter, 48 epochs | +0.0895 / -0.0234 / +0.0109 | +0.0890 / +0.0628 / +0.0345 | +0.0298 | -0.0342 |

Probes on the final representation (as in E6):

| Seed | Model, training | Old or not, linear | kNN | Shuffled | How old, linear | kNN | Shuffled | Held steps R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | GRU (PyTorch, Adam), scatter | 0.70 | 0.67 | 0.50 | 0.61 | 0.55 | 0.47 | 0.07 |
| 940 | GRU (PyTorch, Adam), mixed | 0.68 | 0.69 | 0.50 | 0.62 | 0.57 | 0.50 | – |
| 940 | Transformer, scatter | 0.73 | 0.64 | 0.50 | 0.57 | 0.56 | 0.46 | 0.07 |
| 940 | Transformer, mixed | 0.75 | 0.69 | 0.50 | 0.59 | 0.59 | 0.50 | 0.05 |
| 940 | Transformer, scatter, age input | 0.72 | 0.64 | 0.50 | 0.57 | 0.55 | 0.50 | – |
| 940 | Transformer, mixed, clean teacher | 0.79 | 0.74 | 0.50 | 0.57 | 0.54 | 0.47 | – |
| 940 | Transformer, scatter, 48 epochs | 0.66 | 0.61 | 0.50 | 0.57 | 0.54 | 0.49 | – |
| 941 | GRU (PyTorch, Adam), scatter | 0.63 | 0.60 | 0.50 | 0.60 | 0.57 | 0.54 | 0.06 |
| 941 | GRU (PyTorch, Adam), mixed | 0.64 | 0.63 | 0.50 | 0.59 | 0.58 | 0.53 | – |
| 941 | Transformer, scatter | 0.70 | 0.61 | 0.50 | 0.57 | 0.49 | 0.49 | 0.04 |
| 941 | Transformer, mixed | 0.73 | 0.63 | 0.50 | 0.54 | 0.52 | 0.50 | 0.08 |
| 941 | Transformer, scatter, age input | 0.74 | 0.62 | 0.50 | 0.61 | 0.51 | 0.48 | – |
| 941 | Transformer, mixed, clean teacher | 0.76 | 0.62 | 0.50 | 0.55 | 0.53 | 0.51 | – |
| 941 | Transformer, scatter, 48 epochs | 0.60 | 0.55 | 0.50 | 0.54 | 0.51 | 0.46 | – |
| 942 | GRU (PyTorch, Adam), scatter | 0.70 | 0.68 | 0.50 | 0.63 | 0.55 | 0.54 | 0.04 |
| 942 | GRU (PyTorch, Adam), mixed | 0.70 | 0.67 | 0.50 | 0.61 | 0.56 | 0.50 | – |
| 942 | Transformer, scatter | 0.66 | 0.63 | 0.50 | 0.56 | 0.54 | 0.49 | 0.07 |
| 942 | Transformer, mixed | 0.63 | 0.61 | 0.50 | 0.53 | 0.54 | 0.51 | 0.06 |
| 942 | Transformer, scatter, age input | 0.67 | 0.64 | 0.50 | 0.59 | 0.55 | 0.51 | – |
| 942 | Transformer, mixed, clean teacher | 0.66 | 0.65 | 0.50 | 0.55 | 0.55 | 0.52 | – |
| 942 | Transformer, scatter, 48 epochs | 0.60 | 0.55 | 0.50 | 0.53 | 0.53 | 0.53 | – |

Attention of the last step of the scatter-trained transformer, by sensor-0 age (a uniform weight is 1/24 = 0.042):

| Seed | Layer | Attention on | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | 1 | last step | 0.040 | 0.041 | 0.043 | 0.041 | 0.038 | 0.041 |
| 940 | 1 | last real sensor-0 step | 0.040 | 0.038 | 0.041 | 0.040 | 0.042 | 0.045 |
| 940 | 2 | last step | 0.046 | 0.045 | 0.047 | 0.044 | 0.043 | 0.040 |
| 940 | 2 | last real sensor-0 step | 0.046 | 0.045 | 0.048 | 0.050 | 0.049 | 0.045 |
| 941 | 1 | last step | 0.045 | 0.046 | 0.047 | 0.044 | 0.042 | 0.040 |
| 941 | 1 | last real sensor-0 step | 0.045 | 0.040 | 0.044 | 0.042 | 0.040 | 0.050 |
| 941 | 2 | last step | 0.050 | 0.048 | 0.046 | 0.045 | 0.048 | 0.038 |
| 941 | 2 | last real sensor-0 step | 0.050 | 0.039 | 0.037 | 0.037 | 0.038 | 0.050 |
| 942 | 1 | last step | 0.055 | 0.056 | 0.059 | 0.054 | 0.047 | 0.045 |
| 942 | 1 | last real sensor-0 step | 0.055 | 0.052 | 0.056 | 0.049 | 0.049 | 0.045 |
| 942 | 2 | last step | 0.045 | 0.048 | 0.052 | 0.047 | 0.048 | 0.045 |
| 942 | 2 | last real sensor-0 step | 0.045 | 0.040 | 0.041 | 0.041 | 0.041 | 0.041 |

- T1 holds: failure share 940: 0.70, 941: 0.92, 942: 0.70.
- T2 holds in 2 of 3 seeds: trust at age 9+ is 940: 0.27, 941: 0.21, 942: 0.12 (bar 0.15).
- T3 is rejected: the "how old" probe gives 940: 0.57, 941: 0.57, 942: 0.56 (bar 0.85). The transformer also drops the age.
- T4 holds in 2 of 3 seeds: the Adam GRU keeps trust 940: 0.26, 941: 0.16, 942: 0.11 at age 9+. The optimizer is not the cause.

### E9. Real data: Beijing PM2.5 (R1, R2)

UCI Beijing Multi-Site Air Quality data. The six "sensors" are log(1 + PM2.5) at Dongsi, Guanyuan, Tiantan, Wanshouxigong, Aotizhongxin and Nongzhanguan, hourly. The first three are target stations in turn and replace the data seeds. Train is 2013-03 to 2015-08, dev is 2015-09 to 2016-08. The months from 2016-09 are never loaded. Scatter and block masks are added on top of the natural gaps. There is no true model here, so the reference is a ridge model with one weight per station and age bin. It is not a lower bound.

| Station | Dev windows | Age 3+ under block | Distinct outages | Age 3+, scatter | Age 3+, block |
| --- | --- | --- | --- | --- | --- |
| Dongsi | 8446 | 1733 | 216 | 2.5% | 20.5% |
| Guanyuan | 8626 | 1773 | 214 | 2.3% | 20.6% |
| Tiantan | 8630 | 1784 | 214 | 2.0% | 20.7% |

| Station | Model | Scatter RMSE | Block RMSE | MSE gap | Share of gap from age 3+ | Block MSE, age 3+ | Moved outage, 0 / 8 / 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dongsi | Persistence | 0.7289 | 0.7821 | – | – | – | – |
| Dongsi | Ridge reference | 0.6746 | 0.6879 | 0.0181 | – | 0.5528 | – |
| Dongsi | GRU, scatter | 0.6883 [0.6822, 0.6980] | 0.7068 [0.7005, 0.7165] | 0.0259 | 0.66 | 0.5600 | +0.0532 / +0.0007 / +0.0000 |
| Dongsi | GRU, mixed | 0.6870 [0.6819, 0.6966] | 0.7040 [0.6980, 0.7140] | 0.0238 | 0.67 | 0.5518 | +0.0474 / +0.0006 / +0.0000 |
| Dongsi | Transformer, scatter | 0.6802 [0.6696, 0.6998] | 0.6958 [0.6841, 0.7094] | 0.0214 | 0.59 | 0.5350 | +0.0391 / -0.0011 / +0.0013 |
| Dongsi | Transformer, mixed | 0.6796 [0.6684, 0.6990] | 0.6915 [0.6798, 0.7072] | 0.0162 | 0.60 | 0.5180 | +0.0235 / -0.0009 / +0.0012 |
| Guanyuan | Persistence | 0.6927 | 0.7802 | – | – | – | – |
| Guanyuan | Ridge reference | 0.6475 | 0.6673 | 0.0260 | – | 0.4990 | – |
| Guanyuan | GRU, scatter | 0.6656 [0.6608, 0.6703] | 0.6847 [0.6796, 0.6910] | 0.0258 | 0.74 | 0.5043 | +0.0423 / +0.0000 / +0.0000 |
| Guanyuan | GRU, mixed | 0.6644 [0.6603, 0.6685] | 0.6832 [0.6781, 0.6869] | 0.0254 | 0.76 | 0.5013 | +0.0409 / +0.0000 / +0.0000 |
| Guanyuan | Transformer, scatter | 0.6516 [0.6466, 0.6606] | 0.6712 [0.6651, 0.6771] | 0.0259 | 0.72 | 0.4815 | +0.0381 / -0.0001 / +0.0006 |
| Guanyuan | Transformer, mixed | 0.6524 [0.6490, 0.6578] | 0.6692 [0.6659, 0.6711] | 0.0222 | 0.77 | 0.4721 | +0.0325 / +0.0010 / +0.0008 |
| Tiantan | Persistence | 0.7367 | 0.8078 | – | – | – | – |
| Tiantan | Ridge reference | 0.6704 | 0.6884 | 0.0244 | – | 0.4637 | – |
| Tiantan | GRU, scatter | 0.6874 [0.6817, 0.6924] | 0.7096 [0.7048, 0.7133] | 0.0310 | 0.48 | 0.5158 | +0.0309 / +0.0000 / +0.0000 |
| Tiantan | GRU, mixed | 0.6868 [0.6812, 0.6912] | 0.7099 [0.7049, 0.7137] | 0.0322 | 0.41 | 0.5086 | +0.0247 / +0.0000 / +0.0000 |
| Tiantan | Transformer, scatter | 0.6781 [0.6688, 0.6841] | 0.6947 [0.6854, 0.6998] | 0.0229 | 0.37 | 0.4714 | +0.0123 / -0.0021 / -0.0009 |
| Tiantan | Transformer, mixed | 0.6792 [0.6706, 0.6894] | 0.6926 [0.6846, 0.7029] | 0.0184 | 0.31 | 0.4618 | +0.0076 / -0.0016 / -0.0014 |

Trust in the target station's last value by its age (for the ridge model, its weight):

| Station | Model | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dongsi | Ridge reference | 0.31 | 0.28 | 0.26 | 0.24 | 0.21 | 0.02 |
| Dongsi | GRU, scatter | 0.16 | 0.20 | 0.22 | 0.23 | 0.23 | 0.24 |
| Dongsi | GRU, mixed | 0.15 | 0.19 | 0.21 | 0.22 | 0.22 | 0.22 |
| Dongsi | Transformer, scatter | 0.18 | 0.19 | 0.19 | 0.20 | 0.21 | 0.25 |
| Dongsi | Transformer, mixed | 0.17 | 0.18 | 0.18 | 0.19 | 0.20 | 0.22 |
| Guanyuan | Ridge reference | 0.26 | 0.22 | 0.15 | 0.19 | 0.18 | 0.11 |
| Guanyuan | GRU, scatter | 0.13 | 0.17 | 0.19 | 0.19 | 0.20 | 0.20 |
| Guanyuan | GRU, mixed | 0.13 | 0.17 | 0.18 | 0.19 | 0.19 | 0.19 |
| Guanyuan | Transformer, scatter | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 | 0.22 |
| Guanyuan | Transformer, mixed | 0.18 | 0.18 | 0.18 | 0.18 | 0.19 | 0.19 |
| Tiantan | Ridge reference | 0.16 | 0.14 | 0.15 | 0.14 | 0.13 | 0.00 |
| Tiantan | GRU, scatter | 0.11 | 0.15 | 0.16 | 0.16 | 0.16 | 0.17 |
| Tiantan | GRU, mixed | 0.10 | 0.13 | 0.14 | 0.14 | 0.15 | 0.15 |
| Tiantan | Transformer, scatter | 0.12 | 0.12 | 0.12 | 0.12 | 0.13 | 0.14 |
| Tiantan | Transformer, mixed | 0.13 | 0.13 | 0.13 | 0.13 | 0.13 | 0.13 |

Mean block-minus-scatter MSE by age:

| Station | Model | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dongsi | GRU, scatter | 0.009 | 0.036 | 0.038 | 0.051 | 0.078 | 0.118 |
| Dongsi | GRU, mixed | 0.008 | 0.037 | 0.039 | 0.050 | 0.073 | 0.106 |
| Dongsi | Transformer, scatter | 0.008 | 0.050 | 0.038 | 0.040 | 0.058 | 0.085 |
| Dongsi | Transformer, mixed | 0.006 | 0.048 | 0.037 | 0.032 | 0.044 | 0.064 |
| Guanyuan | GRU, scatter | 0.007 | 0.004 | 0.039 | 0.065 | 0.094 | 0.115 |
| Guanyuan | GRU, mixed | 0.007 | 0.002 | 0.041 | 0.066 | 0.093 | 0.116 |
| Guanyuan | Transformer, scatter | 0.008 | -0.001 | 0.046 | 0.066 | 0.092 | 0.107 |
| Guanyuan | Transformer, mixed | 0.006 | -0.003 | 0.043 | 0.065 | 0.087 | 0.091 |
| Tiantan | GRU, scatter | 0.020 | 0.026 | 0.025 | 0.028 | 0.070 | 0.106 |
| Tiantan | GRU, mixed | 0.024 | 0.025 | 0.026 | 0.026 | 0.063 | 0.095 |
| Tiantan | Transformer, scatter | 0.018 | 0.031 | 0.020 | 0.012 | 0.045 | 0.056 |
| Tiantan | Transformer, mixed | 0.016 | 0.031 | 0.014 | 0.007 | 0.032 | 0.037 |

R1 holds in 2 of 3 stations: old windows carry Dongsi 0.66, Guanyuan 0.74, Tiantan 0.48 of the GRU gap. R2 holds in 3 of 3: the ridge trust falls with age and the GRU trust rises. The cost is small: on old windows the GRU error is Dongsi +1.3%, Guanyuan +1.1%, Tiantan +11.2% above the reference.

## 7. Step 2: decayed fill (E10)

**Method.** Each held value is pulled toward the training mean:

```
fill = mean + r(age) × (last reading − mean)
```

`r` is the autocorrelation of the same sensor on training readings, up to lag 80. Nothing is learned. At age 0 it equals the starter input. The GRU is trained on scatter windows only, with the starter budget, starts and batch order. The form is the input decay of GRU-D (Che et al. 2018), but the rate is fixed, not learned.

Arms: decay on sensor 0 only (description), decay on all sensors (the method), and decayed persistence, `mean + r(age + 6) × (last − mean)`, with no GRU.

"Removed" is the share of the starter GRU's stale excess that is gone. The last column does the same for stale excess minus fresh excess (added after the first run).

| Seed | Model | Scatter RMSE | Block RMSE | MSE gap | Block MSE, age 3+ | Block MSE, age 0 | Excess, age 3+ | Excess, age 0 | Removed | Removed, stale − fresh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | Persistence | 0.5518 | 0.5899 | +0.0432 | 0.5548 | 0.2909 | 0.3293 | 0.0918 | -3.41 | -2.81 |
| 940 | Decayed persistence | 0.4569 | 0.4591 | +0.0020 | 0.2424 | 0.2027 | 0.0169 | 0.0036 | 0.77 | 0.79 |
| 940 | Starter GRU | 0.4621 [0.4604, 0.4641] | 0.4797 [0.4762, 0.4830] | +0.0164 | 0.3001 | 0.2114 | 0.0747 | 0.0123 | 0.00 | 0.00 |
| 940 | GRU, age input | 0.4621 [0.4604, 0.4641] | 0.4800 [0.4764, 0.4835] | +0.0168 | 0.3010 | 0.2116 | 0.0755 | 0.0125 | -0.01 | -0.01 |
| 940 | GRU, decay on sensor 0 | 0.4614 [0.4597, 0.4632] | 0.4692 [0.4666, 0.4717] | +0.0072 | 0.2532 | 0.2115 | 0.0277 | 0.0123 | 0.63 | 0.75 |
| 940 | GRU, decay on all sensors | 0.4604 [0.4588, 0.4618] | 0.4686 [0.4650, 0.4718] | +0.0075 | 0.2475 | 0.2120 | 0.0221 | 0.0128 | 0.70 | 0.85 |
| 940 | Kalman, 24 steps | 0.4455 | 0.4543 | +0.0079 | 0.2254 | 0.1991 | – | – | – | – |
| 941 | Persistence | 0.5800 | 0.5953 | +0.0180 | 0.4964 | 0.3242 | 0.2977 | 0.1224 | -2.03 | -6.41 |
| 941 | Decayed persistence | 0.5195 | 0.5362 | +0.0176 | 0.4102 | 0.2563 | 0.2116 | 0.0544 | -1.15 | -5.64 |
| 941 | Starter GRU | 0.5200 [0.5151, 0.5248] | 0.5278 [0.5237, 0.5298] | +0.0081 | 0.2968 | 0.2764 | 0.0982 | 0.0746 | 0.00 | 0.00 |
| 941 | GRU, age input | 0.5200 [0.5151, 0.5248] | 0.5274 [0.5238, 0.5296] | +0.0077 | 0.2959 | 0.2763 | 0.0973 | 0.0744 | 0.01 | 0.03 |
| 941 | GRU, decay on sensor 0 | 0.5193 [0.5147, 0.5240] | 0.5251 [0.5212, 0.5275] | +0.0060 | 0.2859 | 0.2756 | 0.0873 | 0.0738 | 0.11 | 0.43 |
| 941 | GRU, decay on all sensors | 0.5197 [0.5149, 0.5243] | 0.5252 [0.5217, 0.5275] | +0.0057 | 0.2928 | 0.2742 | 0.0942 | 0.0724 | 0.04 | 0.08 |
| 941 | Kalman, 24 steps | 0.4448 | 0.4465 | +0.0015 | 0.1986 | 0.2018 | – | – | – | – |
| 942 | Persistence | 1.0241 | 1.0890 | +0.1373 | 1.6616 | 1.0776 | 1.1177 | 0.5867 | -1.36 | -1.90 |
| 942 | Decayed persistence | 0.8647 | 0.8988 | +0.0602 | 0.9848 | 0.7652 | 0.4409 | 0.2744 | 0.07 | 0.09 |
| 942 | Starter GRU | 0.8725 [0.8615, 0.8782] | 0.9078 [0.8918, 0.9149] | +0.0629 | 1.0184 | 0.7823 | 0.4745 | 0.2914 | 0.00 | 0.00 |
| 942 | GRU, age input | 0.8724 [0.8614, 0.8781] | 0.9076 [0.8916, 0.9152] | +0.0627 | 1.0211 | 0.7813 | 0.4772 | 0.2904 | -0.01 | -0.02 |
| 942 | GRU, decay on sensor 0 | 0.8716 [0.8603, 0.8769] | 0.9039 [0.8880, 0.9104] | +0.0574 | 0.9848 | 0.7813 | 0.4410 | 0.2905 | 0.07 | 0.18 |
| 942 | GRU, decay on all sensors | 0.8701 [0.8592, 0.8749] | 0.8906 [0.8778, 0.8969] | +0.0362 | 0.9461 | 0.7610 | 0.4022 | 0.2702 | 0.15 | 0.28 |
| 942 | Kalman, 24 steps | 0.7058 | 0.7100 | +0.0060 | 0.5439 | 0.4908 | – | – | – | – |

Trust by age, dev block windows:

| Seed | Model | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | Kalman filter | 0.30 | 0.19 | 0.12 | 0.10 | 0.07 | 0.02 |
| 940 | Starter GRU | 0.23 | 0.30 | 0.33 | 0.35 | 0.36 | 0.34 |
| 940 | GRU, age input | 0.23 | 0.30 | 0.33 | 0.35 | 0.36 | 0.34 |
| 940 | GRU, decay on sensor 0 | 0.23 | 0.29 | 0.28 | 0.25 | 0.18 | 0.07 |
| 940 | GRU, decay on all sensors | 0.23 | 0.28 | 0.28 | 0.25 | 0.18 | 0.06 |
| 941 | Kalman filter | 0.26 | 0.12 | 0.08 | 0.06 | 0.04 | 0.01 |
| 941 | Starter GRU | 0.22 | 0.29 | 0.30 | 0.31 | 0.32 | 0.32 |
| 941 | GRU, age input | 0.22 | 0.29 | 0.30 | 0.31 | 0.32 | 0.32 |
| 941 | GRU, decay on sensor 0 | 0.23 | 0.29 | 0.27 | 0.26 | 0.20 | 0.05 |
| 941 | GRU, decay on all sensors | 0.23 | 0.28 | 0.27 | 0.26 | 0.20 | 0.05 |
| 942 | Kalman filter | 0.39 | 0.20 | 0.11 | 0.09 | 0.06 | 0.01 |
| 942 | Starter GRU | 0.18 | 0.21 | 0.22 | 0.20 | 0.19 | 0.17 |
| 942 | GRU, age input | 0.18 | 0.21 | 0.22 | 0.20 | 0.19 | 0.17 |
| 942 | GRU, decay on sensor 0 | 0.19 | 0.21 | 0.20 | 0.15 | 0.09 | 0.00 |
| 942 | GRU, decay on all sensors | 0.18 | 0.20 | 0.18 | 0.14 | 0.08 | 0.00 |

Kalman MSE with all sensors and with sensor 0 only (added after the first run):

| Seed | Age 3+, all sensors | Age 3+, sensor 0 only | Age 0, all sensors | Age 0, sensor 0 only |
| --- | --- | --- | --- | --- |
| 940 | 0.2254 | 0.2619 | 0.1991 | 0.1989 |
| 941 | 0.1986 | 0.2086 | 0.2018 | 0.2016 |
| 942 | 0.5439 | 0.6993 | 0.4908 | 0.4912 |

Training autocorrelation used by the decay:

| Seed | Sensor | Lag 1 | Lag 3 | Lag 8 | Lag 14 |
| --- | --- | --- | --- | --- | --- |
| 940 | 0 | 0.84 | 0.65 | 0.32 | 0.07 |
| 940 | 1 | 0.91 | 0.77 | 0.48 | 0.21 |
| 940 | 2 | 0.84 | 0.64 | 0.33 | 0.15 |
| 940 | 3 | 0.87 | 0.70 | 0.37 | 0.18 |
| 940 | 4 | 0.94 | 0.83 | 0.56 | 0.25 |
| 940 | 5 | 0.91 | 0.77 | 0.50 | 0.28 |
| 941 | 0 | 0.90 | 0.76 | 0.45 | 0.18 |
| 941 | 1 | 0.94 | 0.84 | 0.65 | 0.43 |
| 941 | 2 | 0.89 | 0.73 | 0.41 | 0.08 |
| 941 | 3 | 0.84 | 0.63 | 0.28 | 0.06 |
| 941 | 4 | 0.91 | 0.76 | 0.41 | 0.03 |
| 941 | 5 | 0.89 | 0.74 | 0.39 | 0.11 |
| 942 | 0 | 0.90 | 0.73 | 0.31 | -0.04 |
| 942 | 1 | 0.84 | 0.65 | 0.34 | 0.14 |
| 942 | 2 | 0.91 | 0.76 | 0.52 | 0.30 |
| 942 | 3 | 0.88 | 0.69 | 0.41 | 0.22 |
| 942 | 4 | 0.88 | 0.71 | 0.29 | -0.11 |
| 942 | 5 | 0.81 | 0.70 | 0.44 | 0.20 |

- H7 is rejected. Decayed fill removes 940: 70%, 941: 4%, 942: 15% of the stale excess. The bar was 50% in 2 of 3 seeds. It still lowers the stale block MSE in 3 of 3 seeds (940: -18%, 941: -1%, 942: -7%).
- Why it falls short: the starter GRU is also above the Kalman filter on fresh windows. That fresh excess is 940: 16%, 941: 76%, 942: 61% of the stale excess, and no fill can remove it.
- H7m holds in 3 of 3 seeds. Trust at age 9+ falls to 940: 0.06, 941: 0.05, 942: 0.00 (starter GRU 940: 0.34, 941: 0.32, 942: 0.17).
- Decay on sensor 0 only removes 940: 63%, 941: 11%, 942: 7%.
- Decayed persistence has a lower dev scatter RMSE than the starter GRU in 3 of 3 seeds, with no training.

## 8. Step 2: intervals by data age (E11)

**Method.** Split conformal 90% intervals: forecast ± a quantile of the absolute error of a frozen forecaster. The design is 2 × 2:

- one quantile for all windows, or one per sensor-0 age bin (0, 1-2, 3+);
- calibration on scatter windows only, or also on the same windows with outages of 4 and 16 steps.

The 8-step blocks used for scoring never appear in calibration. Dev is split in two halves by time, each half calibrates the other, and the halves share no reading or target. No model is trained.

Windows per fold, and calibration and evaluation counts by age bin (0 / 1-2 / 3+):

| Seed | Folds | Scatter calibration | 4-step outages | 16-step outages | Block evaluation | Distinct outages, age 3+ | Same, 10 extra block draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | 452 + 452 | 646 / 238 / 20 | 647 / 107 / 150 | 656 / 48 / 200 | 649 / 65 / 190 | 23 | 228 |
| 941 | 458 + 452 | 660 / 237 / 13 | 649 / 117 / 144 | 654 / 45 / 211 | 648 / 64 / 198 | 21 | 232 |
| 942 | 457 + 452 | 658 / 233 / 18 | 652 / 114 / 143 | 658 / 46 / 205 | 663 / 73 / 173 | 22 | 235 |

Coverage (target 0.90). "By age" lists age 0 / 1-2 / 3+. Width is in sensor units.

| Seed | Forecaster | Intervals | Scatter, all | Scatter, by age | Block, all | Block, by age | Block width (by age) | Age 3+, 10 extra draws |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | starter GRU | one quantile, scatter | 0.891 | 0.90 / 0.87 / 0.90 | 0.874 | 0.90 / 0.85 / 0.80 | 1.46 (1.46 / 1.45 / 1.46) | 0.868 |
| 940 | starter GRU | one quantile, + outages | 0.891 | 0.90 / 0.87 / 0.91 | 0.873 | 0.90 / 0.86 / 0.79 | 1.46 (1.46 / 1.45 / 1.45) | 0.866 |
| 940 | starter GRU | per age bin, scatter | 0.898 | 0.89 / 0.91 / 0.95 | 0.892 | 0.89 / 0.89 / 0.90 | 1.50 (1.43 / 1.55 / 1.75) | 0.925 |
| 940 | starter GRU | per age bin, + outages | 0.895 | 0.88 / 0.92 / 0.95 | 0.879 | 0.88 / 0.91 / 0.85 | 1.47 (1.39 / 1.61 / 1.68) | 0.895 |
| 940 | decayed-fill GRU | one quantile, scatter | 0.897 | 0.90 / 0.88 / 0.90 | 0.889 | 0.90 / 0.87 / 0.86 | 1.47 (1.47 / 1.46 / 1.46) | 0.881 |
| 940 | decayed-fill GRU | one quantile, + outages | 0.889 | 0.90 / 0.86 / 0.90 | 0.882 | 0.89 / 0.86 / 0.85 | 1.45 (1.45 / 1.44 / 1.44) | 0.875 |
| 940 | decayed-fill GRU | per age bin, scatter | 0.900 | 0.89 / 0.91 / 0.95 | 0.899 | 0.89 / 0.90 / 0.93 | 1.50 (1.44 / 1.54 / 1.69) | 0.924 |
| 940 | decayed-fill GRU | per age bin, + outages | 0.894 | 0.88 / 0.92 / 0.94 | 0.879 | 0.88 / 0.90 / 0.87 | 1.45 (1.39 / 1.61 / 1.62) | 0.892 |
| 941 | starter GRU | one quantile, scatter | 0.903 | 0.92 / 0.87 / 0.89 | 0.889 | 0.89 / 0.90 / 0.88 | 1.73 (1.73 / 1.73 / 1.72) | 0.872 |
| 941 | starter GRU | one quantile, + outages | 0.910 | 0.92 / 0.88 / 0.94 | 0.896 | 0.90 / 0.91 / 0.89 | 1.76 (1.76 / 1.76 / 1.75) | 0.877 |
| 941 | starter GRU | per age bin, scatter | 0.907 | 0.90 / 0.91 / 1.00 | 0.909 | 0.88 / 0.96 / 0.98 | 1.73 (1.67 / 1.94 / 1.96) | 0.943 |
| 941 | starter GRU | per age bin, + outages | 0.907 | 0.91 / 0.89 / 1.00 | 0.908 | 0.89 / 0.96 / 0.96 | 1.79 (1.69 / 1.88 / 2.10) | 0.919 |
| 941 | decayed-fill GRU | one quantile, scatter | 0.903 | 0.92 / 0.86 / 0.91 | 0.894 | 0.89 / 0.91 / 0.89 | 1.72 (1.72 / 1.72 / 1.72) | 0.886 |
| 941 | decayed-fill GRU | one quantile, + outages | 0.908 | 0.92 / 0.87 / 0.94 | 0.898 | 0.90 / 0.92 / 0.89 | 1.74 (1.74 / 1.74 / 1.73) | 0.890 |
| 941 | decayed-fill GRU | per age bin, scatter | 0.908 | 0.91 / 0.91 / 1.00 | 0.911 | 0.89 / 0.97 / 0.98 | 1.72 (1.66 / 1.94 / 1.92) | 0.955 |
| 941 | decayed-fill GRU | per age bin, + outages | 0.907 | 0.91 / 0.90 / 1.00 | 0.907 | 0.89 / 0.96 / 0.95 | 1.76 (1.67 / 1.87 / 2.00) | 0.927 |
| 942 | starter GRU | one quantile, scatter | 0.901 | 0.90 / 0.91 / 0.86 | 0.890 | 0.90 / 0.93 / 0.83 | 2.90 (2.90 / 2.90 / 2.90) | 0.844 |
| 942 | starter GRU | one quantile, + outages | 0.915 | 0.91 / 0.92 / 0.88 | 0.898 | 0.91 / 0.94 / 0.84 | 2.98 (2.98 / 2.98 / 2.97) | 0.855 |
| 942 | starter GRU | per age bin, scatter | 0.905 | 0.90 / 0.90 / 1.00 | 0.924 | 0.90 / 0.92 / 1.00 | 3.21 (2.93 / 2.87 / 5.49) | 0.998 |
| 942 | starter GRU | per age bin, + outages | 0.906 | 0.90 / 0.92 / 0.90 | 0.904 | 0.90 / 0.94 / 0.91 | 3.02 (2.90 / 2.99 / 3.48) | 0.914 |
| 942 | decayed-fill GRU | one quantile, scatter | 0.903 | 0.90 / 0.91 / 0.88 | 0.899 | 0.91 / 0.94 / 0.85 | 2.90 (2.90 / 2.90 / 2.89) | 0.865 |
| 942 | decayed-fill GRU | one quantile, + outages | 0.906 | 0.90 / 0.92 / 0.88 | 0.904 | 0.91 / 0.94 / 0.86 | 2.93 (2.93 / 2.93 / 2.92) | 0.869 |
| 942 | decayed-fill GRU | per age bin, scatter | 0.904 | 0.90 / 0.90 / 1.00 | 0.929 | 0.91 / 0.93 / 1.00 | 3.21 (2.93 / 2.86 / 5.53) | 0.999 |
| 942 | decayed-fill GRU | per age bin, + outages | 0.901 | 0.90 / 0.92 / 0.90 | 0.906 | 0.90 / 0.95 / 0.90 | 2.96 (2.88 / 2.94 / 3.28) | 0.912 |

Starter GRU, block mask, age 3+:

- C1 holds in 2 of 3 seeds: one scatter quantile covers 940: 0.80, 941: 0.88, 942: 0.83 (registered bar: below 0.85).
- C2 holds in 3 of 3: one quantile per age bin with outages covers 940: 0.85, 941: 0.96, 942: 0.91. Overall coverage is 0.88 to 0.91 over both masks.
- C3 holds in 2 of 3 seeds: outages with one quantile cover 940: 0.79, 941: 0.89, 942: 0.84. The age bins do the work, not the extra data.
- Cost: against one scatter quantile, the intervals change in width by 940: +1%, 941: +4%, 942: +4% overall and 940: +15%, 941: +22%, 942: +20% at age 3+.

## 9. Final test

### 9.1 Protocol

- Frozen on 2026-12-19 (tag `freeze-step2`) before any Step 2 code read the test arrays: decayed fill on all sensors, the age-conditional intervals, the comparison arms, and six predictions.
- `final/final_step2.py` ran once. Nothing was retrained. All 60 frozen model files matched their SHA-256 hashes before and after the run.
- The course test changes the period and the mask at the same time. So every method also ran with scatter and block masks on the same test period. Scatter and block show the effect of the period, value shows the effect of the mask.
- Check: init 0 of both starter arms and persistence give the same RMSE as `starter.py --final` (largest difference 6e-08).
- For the intervals, all dev windows are the calibration set.
- Stale windows: sensor 0 is 3 or more steps old at the origin.

### 9.2 Exposure

| Seed | Mask | Windows | Age 3+ | Share | Distinct outages | Mean age, sensor 0 | Sensor-0 readings per window |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter | 938 | 28 | 3.0% | 16 | 0.40 | 17.5 |
| 940 | block | 938 | 195 | 20.8% | 22 | 1.72 | 17.3 |
| 940 | value | 938 | 83 | 8.9% | 23 | 0.82 | 17.3 |
| 941 | scatter | 941 | 17 | 1.8% | 15 | 0.37 | 17.5 |
| 941 | block | 941 | 202 | 21.5% | 21 | 2.26 | 17.4 |
| 941 | value | 941 | 142 | 15.1% | 22 | 1.46 | 17.3 |
| 942 | scatter | 933 | 26 | 2.8% | 13 | 0.42 | 17.3 |
| 942 | block | 933 | 183 | 19.6% | 23 | 1.55 | 17.4 |
| 942 | value | 933 | 121 | 13.0% | 27 | 1.08 | 17.2 |

### 9.3 Error of every arm

RMSE on all test windows:

| Seed | Model | Scatter | Block | Value |
| --- | --- | --- | --- | --- |
| 940 | Persistence | 0.5445 | 0.5385 | 0.5242 |
| 940 | Decayed persistence | 0.4484 | 0.4483 | 0.4642 |
| 940 | Starter GRU | 0.4562 [0.4553, 0.4572] | 0.4580 [0.4567, 0.4588] | 0.4609 [0.4595, 0.4635] |
| 940 | GRU, age input | 0.4562 [0.4552, 0.4573] | 0.4577 [0.4558, 0.4593] | 0.4609 [0.4596, 0.4635] |
| 940 | GRU, decay on sensor 0 | 0.4549 [0.4540, 0.4559] | 0.4553 [0.4540, 0.4561] | 0.4623 [0.4603, 0.4656] |
| 940 | GRU, decay on all sensors | 0.4548 [0.4539, 0.4559] | 0.4546 [0.4534, 0.4555] | 0.4606 [0.4592, 0.4637] |
| 940 | Kalman, 24 steps | 0.4291 | 0.4312 | 0.4286 |
| 941 | Persistence | 0.6356 | 0.6838 | 0.6441 |
| 941 | Decayed persistence | 0.5718 | 0.6020 | 0.6368 |
| 941 | Starter GRU | 0.5784 [0.5759, 0.5804] | 0.6104 [0.6064, 0.6129] | 0.6136 [0.6030, 0.6207] |
| 941 | GRU, age input | 0.5784 [0.5759, 0.5804] | 0.6107 [0.6068, 0.6130] | 0.6136 [0.6017, 0.6206] |
| 941 | GRU, decay on sensor 0 | 0.5784 [0.5759, 0.5803] | 0.6033 [0.5991, 0.6061] | 0.6183 [0.6055, 0.6264] |
| 941 | GRU, decay on all sensors | 0.5778 [0.5754, 0.5792] | 0.6026 [0.5991, 0.6049] | 0.6221 [0.6090, 0.6306] |
| 941 | Kalman, 24 steps | 0.4770 | 0.4769 | 0.4773 |
| 942 | Persistence | 0.9932 | 1.1873 | 0.9406 |
| 942 | Decayed persistence | 0.8450 | 0.8479 | 0.8645 |
| 942 | Starter GRU | 0.8446 [0.8226, 0.8533] | 0.8711 [0.8460, 0.8905] | 0.8600 [0.8429, 0.8651] |
| 942 | GRU, age input | 0.8445 [0.8226, 0.8534] | 0.8712 [0.8460, 0.8913] | 0.8609 [0.8441, 0.8666] |
| 942 | GRU, decay on sensor 0 | 0.8447 [0.8224, 0.8533] | 0.8520 [0.8269, 0.8644] | 0.8599 [0.8429, 0.8653] |
| 942 | GRU, decay on all sensors | 0.8443 [0.8233, 0.8526] | 0.8541 [0.8333, 0.8657] | 0.8613 [0.8469, 0.8664] |
| 942 | Kalman, 24 steps | 0.7178 | 0.7150 | 0.7238 |

MSE on stale (age 3+) and fresh (age 0) windows. The last three columns are for the block mask, against the Kalman filter.

| Seed | Model | Scatter, 3+ | Scatter, 0 | Block, 3+ | Block, 0 | Value, 3+ | Value, 0 | Excess, 3+ | Excess, 0 | Removed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | Persistence | 0.3452 | 0.2758 | 0.2899 | 0.2976 | 0.2995 | 0.2615 | 0.1272 | 0.1030 | -3.76 |
| 940 | Decayed persistence | 0.1821 | 0.1980 | 0.1760 | 0.2138 | 0.3252 | 0.1891 | 0.0133 | 0.0192 | 0.50 |
| 940 | Starter GRU | 0.1900 | 0.2052 | 0.1895 | 0.2223 | 0.2659 | 0.1924 | 0.0268 | 0.0277 | 0.00 |
| 940 | GRU, age input | 0.1900 | 0.2052 | 0.1895 | 0.2219 | 0.2660 | 0.1924 | 0.0268 | 0.0273 | 0.00 |
| 940 | GRU, decay on sensor 0 | 0.1787 | 0.2049 | 0.1786 | 0.2220 | 0.2805 | 0.1923 | 0.0159 | 0.0274 | 0.41 |
| 940 | GRU, decay on all sensors | 0.1790 | 0.2048 | 0.1795 | 0.2208 | 0.2736 | 0.1914 | 0.0168 | 0.0262 | 0.37 |
| 940 | Kalman, 24 steps | 0.2228 | 0.1782 | 0.1627 | 0.1946 | 0.1591 | 0.1730 | – | – | – |
| 941 | Persistence | 0.2809 | 0.4061 | 0.6723 | 0.4163 | 0.6058 | 0.3633 | 0.4845 | 0.1741 | -0.93 |
| 941 | Decayed persistence | 0.2459 | 0.3313 | 0.4632 | 0.3343 | 0.7699 | 0.3130 | 0.2753 | 0.0921 | -0.10 |
| 941 | Starter GRU | 0.2816 | 0.3484 | 0.4385 | 0.3569 | 0.5815 | 0.3192 | 0.2506 | 0.1148 | 0.00 |
| 941 | GRU, age input | 0.2816 | 0.3484 | 0.4392 | 0.3572 | 0.5822 | 0.3191 | 0.2513 | 0.1151 | 0.00 |
| 941 | GRU, decay on sensor 0 | 0.2835 | 0.3477 | 0.4003 | 0.3560 | 0.6180 | 0.3191 | 0.2125 | 0.1139 | 0.15 |
| 941 | GRU, decay on all sensors | 0.2847 | 0.3472 | 0.3895 | 0.3580 | 0.6461 | 0.3195 | 0.2016 | 0.1158 | 0.20 |
| 941 | Kalman, 24 steps | 0.2018 | 0.2308 | 0.1879 | 0.2421 | 0.2278 | 0.2218 | – | – | – |
| 942 | Persistence | 0.6463 | 0.9559 | 3.3683 | 0.8904 | 1.1236 | 0.8654 | 2.7182 | 0.4013 | -4.51 |
| 942 | Decayed persistence | 0.6143 | 0.6974 | 0.9783 | 0.6547 | 1.1924 | 0.6806 | 0.3281 | 0.1656 | 0.33 |
| 942 | Starter GRU | 0.6470 | 0.7125 | 1.1433 | 0.6694 | 1.0887 | 0.6988 | 0.4931 | 0.1803 | 0.00 |
| 942 | GRU, age input | 0.6450 | 0.7125 | 1.1448 | 0.6692 | 1.0976 | 0.6989 | 0.4947 | 0.1801 | 0.00 |
| 942 | GRU, decay on sensor 0 | 0.6526 | 0.7121 | 0.9744 | 0.6701 | 1.0862 | 0.6985 | 0.3242 | 0.1811 | 0.34 |
| 942 | GRU, decay on all sensors | 0.6528 | 0.7126 | 0.9415 | 0.6853 | 1.1062 | 0.6968 | 0.2913 | 0.1962 | 0.41 |
| 942 | Kalman, 24 steps | 0.5693 | 0.5122 | 0.6501 | 0.4891 | 0.7055 | 0.5083 | – | – | – |

### 9.4 Trust by age

| Seed | Mask | Model | Age 0 | Age 1 | Age 2 | Age 3-4 | Age 5-8 | Age 9+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | block | Kalman filter | 0.30 | 0.18 | 0.12 | 0.10 | 0.07 | 0.02 |
| 940 | block | Starter GRU | 0.23 | 0.32 | 0.34 | 0.36 | 0.37 | 0.39 |
| 940 | block | GRU, age input | 0.23 | 0.32 | 0.34 | 0.36 | 0.37 | 0.39 |
| 940 | block | GRU, decay on sensor 0 | 0.23 | 0.30 | 0.29 | 0.26 | 0.18 | 0.07 |
| 940 | block | GRU, decay on all sensors | 0.23 | 0.29 | 0.28 | 0.25 | 0.18 | 0.07 |
| 940 | value | Kalman filter | 0.32 | 0.15 | 0.09 | 0.07 | 0.03 | 0.01 |
| 940 | value | Starter GRU | 0.23 | 0.33 | 0.35 | 0.36 | 0.37 | 0.35 |
| 940 | value | GRU, age input | 0.23 | 0.33 | 0.35 | 0.36 | 0.37 | 0.35 |
| 940 | value | GRU, decay on sensor 0 | 0.24 | 0.31 | 0.30 | 0.26 | 0.19 | 0.06 |
| 940 | value | GRU, decay on all sensors | 0.24 | 0.30 | 0.29 | 0.25 | 0.18 | 0.06 |
| 941 | block | Kalman filter | 0.26 | 0.13 | 0.09 | 0.07 | 0.04 | 0.01 |
| 941 | block | Starter GRU | 0.21 | 0.27 | 0.32 | 0.33 | 0.33 | 0.34 |
| 941 | block | GRU, age input | 0.21 | 0.27 | 0.32 | 0.33 | 0.33 | 0.34 |
| 941 | block | GRU, decay on sensor 0 | 0.22 | 0.27 | 0.29 | 0.27 | 0.21 | 0.05 |
| 941 | block | GRU, decay on all sensors | 0.22 | 0.27 | 0.29 | 0.27 | 0.21 | 0.05 |
| 941 | value | Kalman filter | 0.26 | 0.11 | 0.08 | 0.06 | 0.02 | 0.01 |
| 941 | value | Starter GRU | 0.23 | 0.30 | 0.32 | 0.32 | 0.34 | 0.35 |
| 941 | value | GRU, age input | 0.23 | 0.30 | 0.32 | 0.32 | 0.34 | 0.35 |
| 941 | value | GRU, decay on sensor 0 | 0.24 | 0.30 | 0.29 | 0.27 | 0.22 | 0.09 |
| 941 | value | GRU, decay on all sensors | 0.23 | 0.30 | 0.29 | 0.27 | 0.22 | 0.09 |
| 942 | block | Kalman filter | 0.39 | 0.19 | 0.11 | 0.08 | 0.06 | 0.01 |
| 942 | block | Starter GRU | 0.18 | 0.21 | 0.20 | 0.19 | 0.18 | 0.18 |
| 942 | block | GRU, age input | 0.18 | 0.21 | 0.20 | 0.19 | 0.18 | 0.18 |
| 942 | block | GRU, decay on sensor 0 | 0.19 | 0.21 | 0.19 | 0.15 | 0.09 | 0.00 |
| 942 | block | GRU, decay on all sensors | 0.18 | 0.19 | 0.17 | 0.13 | 0.08 | 0.00 |
| 942 | value | Kalman filter | 0.39 | 0.19 | 0.10 | 0.07 | 0.03 | 0.02 |
| 942 | value | Starter GRU | 0.19 | 0.22 | 0.22 | 0.20 | 0.17 | 0.16 |
| 942 | value | GRU, age input | 0.19 | 0.22 | 0.22 | 0.20 | 0.17 | 0.16 |
| 942 | value | GRU, decay on sensor 0 | 0.20 | 0.22 | 0.20 | 0.15 | 0.08 | 0.01 |
| 942 | value | GRU, decay on all sensors | 0.19 | 0.20 | 0.18 | 0.14 | 0.07 | 0.00 |

### 9.5 Error of the filled value itself

Filled sensor-0 value at the origin minus the hidden reading, over windows whose reading was hidden by the mask. A negative signed error means the fill is too low.

| Seed | Mask | Windows | Count | Forward fill, signed | Decayed fill, signed | Forward fill, MSE | Decayed fill, MSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter | age 1+ | 224 | -0.01 | -0.01 | 0.091 | 0.071 |
| 940 | scatter | age 3+ | 22 | -0.07 | -0.04 | 0.088 | 0.054 |
| 940 | block | age 1+ | 221 | -0.07 | -0.02 | 0.164 | 0.112 |
| 940 | block | age 3+ | 183 | -0.07 | -0.01 | 0.179 | 0.118 |
| 940 | value | age 1+ | 229 | -0.29 | -0.38 | 0.197 | 0.259 |
| 940 | value | age 3+ | 79 | -0.44 | -0.63 | 0.354 | 0.524 |
| 941 | scatter | age 1+ | 227 | +0.01 | +0.00 | 0.107 | 0.097 |
| 941 | scatter | age 3+ | 17 | -0.08 | -0.09 | 0.172 | 0.139 |
| 941 | block | age 1+ | 236 | +0.25 | +0.12 | 0.503 | 0.334 |
| 941 | block | age 3+ | 196 | +0.29 | +0.14 | 0.583 | 0.379 |
| 941 | value | age 1+ | 236 | -0.55 | -0.67 | 0.596 | 0.755 |
| 941 | value | age 3+ | 134 | -0.81 | -0.97 | 0.938 | 1.202 |
| 942 | scatter | age 1+ | 228 | +0.05 | +0.05 | 0.241 | 0.234 |
| 942 | scatter | age 3+ | 25 | +0.05 | +0.06 | 0.586 | 0.551 |
| 942 | block | age 1+ | 216 | +0.42 | +0.30 | 1.655 | 0.629 |
| 942 | block | age 3+ | 173 | +0.49 | +0.33 | 1.989 | 0.719 |
| 942 | value | age 1+ | 223 | -0.77 | -0.86 | 0.981 | 1.128 |
| 942 | value | age 3+ | 115 | -1.06 | -1.20 | 1.562 | 1.818 |

Under the value mask, forward fill is already too low on stale windows (940: -0.44, 941: -0.81, 942: -1.06), because the mask hides high readings. The decay pulls it toward the mean, lower again (940: -0.63, 941: -0.97, 942: -1.20). Under the block mask the decay moves the error toward zero (940: -0.07, 941: +0.29, 942: +0.49 to 940: -0.01, 941: +0.14, 942: +0.33).

### 9.6 Interval coverage

"By age" lists age 0 / 1-2 / 3+. Target 0.90.

| Seed | Forecaster | Intervals | Scatter, all | By age | Block, all | By age | Value, all | By age | Width, block |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | starter GRU | one quantile, scatter | 0.894 | 0.90 / 0.88 / 0.86 | 0.888 | 0.87 / 0.97 / 0.92 | 0.888 | 0.90 / 0.87 / 0.84 | 1.50 |
| 940 | starter GRU | one quantile, + outages | 0.897 | 0.90 / 0.89 / 0.86 | 0.891 | 0.88 / 0.98 / 0.92 | 0.891 | 0.90 / 0.87 / 0.84 | 1.51 |
| 940 | starter GRU | per age bin, scatter | 0.899 | 0.89 / 0.90 / 1.00 | 0.897 | 0.87 / 0.99 / 0.96 | 0.897 | 0.90 / 0.88 / 0.94 | 1.59 |
| 940 | starter GRU | per age bin, + outages | 0.895 | 0.89 / 0.91 / 0.91 | 0.888 | 0.86 / 1.00 / 0.94 | 0.893 | 0.89 / 0.90 / 0.90 | 1.51 |
| 940 | decayed-fill GRU | one quantile, scatter | 0.896 | 0.90 / 0.89 / 0.86 | 0.891 | 0.88 / 0.97 / 0.92 | 0.887 | 0.90 / 0.87 / 0.80 | 1.50 |
| 940 | decayed-fill GRU | one quantile, + outages | 0.895 | 0.90 / 0.89 / 0.86 | 0.891 | 0.88 / 0.97 / 0.92 | 0.886 | 0.90 / 0.87 / 0.80 | 1.50 |
| 940 | decayed-fill GRU | per age bin, scatter | 0.898 | 0.89 / 0.90 / 0.98 | 0.896 | 0.87 / 0.98 / 0.96 | 0.895 | 0.90 / 0.89 / 0.91 | 1.57 |
| 940 | decayed-fill GRU | per age bin, + outages | 0.896 | 0.89 / 0.91 / 0.93 | 0.886 | 0.86 / 1.00 / 0.94 | 0.890 | 0.89 / 0.90 / 0.86 | 1.49 |
| 941 | starter GRU | one quantile, scatter | 0.867 | 0.86 / 0.88 / 0.88 | 0.844 | 0.86 / 0.85 / 0.80 | 0.844 | 0.87 / 0.79 / 0.75 | 1.70 |
| 941 | starter GRU | one quantile, + outages | 0.873 | 0.87 / 0.89 / 0.88 | 0.852 | 0.86 / 0.86 / 0.81 | 0.854 | 0.88 / 0.80 / 0.77 | 1.75 |
| 941 | starter GRU | per age bin, scatter | 0.870 | 0.87 / 0.88 / 0.86 | 0.830 | 0.86 / 0.85 / 0.72 | 0.838 | 0.88 / 0.80 / 0.68 | 1.67 |
| 941 | starter GRU | per age bin, + outages | 0.867 | 0.86 / 0.88 / 0.93 | 0.857 | 0.85 / 0.85 / 0.86 | 0.853 | 0.87 / 0.80 / 0.82 | 1.78 |
| 941 | decayed-fill GRU | one quantile, scatter | 0.867 | 0.86 / 0.88 / 0.88 | 0.846 | 0.86 / 0.85 / 0.81 | 0.839 | 0.87 / 0.79 / 0.73 | 1.70 |
| 941 | decayed-fill GRU | one quantile, + outages | 0.869 | 0.86 / 0.88 / 0.88 | 0.849 | 0.86 / 0.85 / 0.82 | 0.842 | 0.87 / 0.79 / 0.73 | 1.72 |
| 941 | decayed-fill GRU | per age bin, scatter | 0.868 | 0.86 / 0.88 / 0.84 | 0.838 | 0.86 / 0.85 / 0.77 | 0.829 | 0.87 / 0.79 / 0.65 | 1.66 |
| 941 | decayed-fill GRU | per age bin, + outages | 0.866 | 0.86 / 0.88 / 0.93 | 0.858 | 0.85 / 0.85 / 0.88 | 0.849 | 0.87 / 0.79 / 0.80 | 1.75 |
| 942 | starter GRU | one quantile, scatter | 0.903 | 0.90 / 0.90 / 0.92 | 0.893 | 0.91 / 0.93 / 0.80 | 0.897 | 0.91 / 0.92 / 0.82 | 2.83 |
| 942 | starter GRU | one quantile, + outages | 0.913 | 0.91 / 0.91 / 0.92 | 0.904 | 0.93 / 0.93 / 0.81 | 0.908 | 0.92 / 0.92 / 0.83 | 2.94 |
| 942 | starter GRU | per age bin, scatter | 0.904 | 0.91 / 0.89 / 0.92 | 0.902 | 0.92 / 0.91 / 0.84 | 0.904 | 0.91 / 0.91 / 0.86 | 2.91 |
| 942 | starter GRU | per age bin, + outages | 0.906 | 0.91 / 0.90 / 0.93 | 0.912 | 0.92 / 0.93 / 0.88 | 0.908 | 0.91 / 0.91 / 0.87 | 2.98 |
| 942 | decayed-fill GRU | one quantile, scatter | 0.903 | 0.90 / 0.90 / 0.92 | 0.899 | 0.91 / 0.93 / 0.84 | 0.899 | 0.91 / 0.92 / 0.82 | 2.83 |
| 942 | decayed-fill GRU | one quantile, + outages | 0.908 | 0.91 / 0.91 / 0.92 | 0.906 | 0.92 / 0.93 / 0.85 | 0.904 | 0.92 / 0.92 / 0.82 | 2.89 |
| 942 | decayed-fill GRU | per age bin, scatter | 0.902 | 0.91 / 0.88 / 0.92 | 0.915 | 0.92 / 0.91 / 0.91 | 0.907 | 0.91 / 0.90 / 0.87 | 2.96 |
| 942 | decayed-fill GRU | per age bin, + outages | 0.900 | 0.90 / 0.89 / 0.92 | 0.912 | 0.91 / 0.93 / 0.90 | 0.904 | 0.91 / 0.91 / 0.86 | 2.92 |

Half-widths (quantiles, sensor units) by age bin, calibrated on dev:

| Seed | Forecaster | Intervals | Age 0 | Age 1-2 | Age 3+ |
| --- | --- | --- | --- | --- | --- |
| 940 | starter GRU | one quantile, scatter | 0.749 | 0.749 | 0.749 |
| 940 | starter GRU | one quantile, + outages | 0.757 | 0.757 | 0.757 |
| 940 | starter GRU | per age bin, scatter | 0.738 | 0.792 | 0.986 |
| 940 | starter GRU | per age bin, + outages | 0.722 | 0.814 | 0.847 |
| 940 | decayed-fill GRU | one quantile, scatter | 0.749 | 0.749 | 0.749 |
| 940 | decayed-fill GRU | one quantile, + outages | 0.750 | 0.750 | 0.750 |
| 940 | decayed-fill GRU | per age bin, scatter | 0.736 | 0.781 | 0.950 |
| 940 | decayed-fill GRU | per age bin, + outages | 0.721 | 0.818 | 0.810 |
| 941 | starter GRU | one quantile, scatter | 0.852 | 0.852 | 0.852 |
| 941 | starter GRU | one quantile, + outages | 0.874 | 0.874 | 0.874 |
| 941 | starter GRU | per age bin, scatter | 0.864 | 0.855 | 0.724 |
| 941 | starter GRU | per age bin, + outages | 0.850 | 0.852 | 1.036 |
| 941 | decayed-fill GRU | one quantile, scatter | 0.851 | 0.851 | 0.851 |
| 941 | decayed-fill GRU | one quantile, + outages | 0.861 | 0.861 | 0.861 |
| 941 | decayed-fill GRU | per age bin, scatter | 0.859 | 0.853 | 0.726 |
| 941 | decayed-fill GRU | per age bin, + outages | 0.843 | 0.851 | 0.999 |
| 942 | starter GRU | one quantile, scatter | 1.414 | 1.414 | 1.414 |
| 942 | starter GRU | one quantile, + outages | 1.468 | 1.468 | 1.468 |
| 942 | starter GRU | per age bin, scatter | 1.438 | 1.334 | 1.555 |
| 942 | starter GRU | per age bin, + outages | 1.438 | 1.382 | 1.724 |
| 942 | decayed-fill GRU | one quantile, scatter | 1.417 | 1.417 | 1.417 |
| 942 | decayed-fill GRU | one quantile, + outages | 1.447 | 1.447 | 1.447 |
| 942 | decayed-fill GRU | per age bin, scatter | 1.439 | 1.338 | 1.676 |
| 942 | decayed-fill GRU | per age bin, + outages | 1.423 | 1.351 | 1.627 |

### 9.7 Registered predictions

| ID | Prediction | Verdict | Result (940, 941, 942) |
| --- | --- | --- | --- |
| T7 | Decayed fill lowers the stale MSE under test blocks | Holds, 3 of 3 seeds | -5%, -11%, -18%. Removes 37%, 20%, 41% of the stale excess |
| T7m | Trust at age 9+ below 0.15 with decayed fill | Holds, 3 of 3 seeds | 0.07, 0.05, 0.00 (starter GRU 0.39, 0.34, 0.18) |
| TC1 | One scatter quantile covers stale block windows below 0.85 | Holds, 2 of 3 seeds | 0.92, 0.80, 0.80 |
| TC2 | Age-conditional intervals cover stale block windows at 0.85 or more, and overall 0.87 to 0.93 | Holds. Stale part 3 of 3 seeds, overall part 2 of 3 seeds | Stale 0.94, 0.86, 0.88. Overall scatter 0.895, 0.867, 0.906, block 0.888, 0.857, 0.912 |
| L1 | Under the value mask the gain of decayed fill is at most half its block gain | Holds, 3 of 3 seeds | The gain changes sign: stale MSE +3%, +11%, +2%. Gain ratio -0.77, -1.32, -0.09 |
| L2 | Under the value mask age-conditional stale coverage falls below 0.85, and under blocks it does not | Rejected, 1 of 3 seeds | Value 0.90, 0.82, 0.87. One quantile gives 0.84, 0.75, 0.82 |

Coverage in seed 941 is low overall for every interval. The later period is harder there, not the mask: the starter GRU scatter RMSE goes from 0.520 on dev to 0.578 on test (940: 0.462 to 0.456, 942: 0.872 to 0.845).

## 10. Gaia's work: fill-then-forecast

Gaia worked on her own branch (`step1_gaia`) with her own exploration, method, predictions and single test run. Her numbers are copied from her saved files by `final/gaia_summary.py`. Nothing was rerun. Tables use her primary arm (age input). Brackets are 95% paired moving-block bootstrap intervals (block 48, 2000 draws).

### 10.1 Exploration E0 to E5 (dev, starter GRU, 600 updates)

E0, baseline:

| Seed | GRU scatter RMSE | GRU block RMSE | MSE gap, age input | MSE gap, ages zeroed | MSE gap, persistence |
| --- | --- | --- | --- | --- | --- |
| 940 | 0.4621 | 0.4800 | +0.0169 | +0.0166 | +0.0435 |
| 941 | 0.5200 | 0.5274 | +0.0078 | +0.0081 | +0.0180 |
| 942 | 0.8725 | 0.9077 | +0.0627 | +0.0629 | +0.1371 |

E1 groups the error by the age of the latest reading. Its values are in her result file and are not copied here.

E2 (one added 8-step outage, recent or early) and E3 (the last 4 steps of the block window replaced by scatter-style steps):

| Seed | Recent outage, sensor 0 | Recent outage, worst other sensor | Early outage, largest change | Gap closed by the 4-step swap |
| --- | --- | --- | --- | --- |
| 940 | +0.0485 | +0.0130 | 9.7e-07 | 97% |
| 941 | +0.0746 | +0.0416 | 2.5e-06 | 96% |
| 942 | +0.1631 | +0.0657 | 2.4e-04 | 102% |

E4, separate GRUs for each history length, MSE:

| Seed | Mask | 2 steps | 4 steps | 8 steps | 12 steps | 24 steps |
| --- | --- | --- | --- | --- | --- | --- |
| 940 | scatter | 0.2070 | 0.2128 | 0.2138 | 0.2136 | 0.2135 |
| 940 | block | 0.2151 | 0.2189 | 0.2201 | 0.2243 | 0.2306 |
| 941 | scatter | 0.2703 | 0.2731 | 0.2712 | 0.2706 | 0.2704 |
| 941 | block | 0.2815 | 0.2833 | 0.2766 | 0.2773 | 0.2800 |
| 942 | scatter | 0.7597 | 0.7802 | 0.7726 | 0.7637 | 0.7612 |
| 942 | block | 0.7886 | 0.8035 | 0.8080 | 0.8126 | 0.8238 |

E5, training masks and an age-matched subset (sensor 0 has the same age under both masks, the others differ by at most 1 step):

| Seed | All windows | MSE gap, all | Age-matched windows | MSE gap, matched | Block MSE, scatter-trained | Block-trained | Mixed-trained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | 932 | +0.0169 | 129 | -0.0011 | 0.2304 | 0.2260 | 0.2260 |
| 941 | 939 | +0.0078 | 108 | +0.0065 | 0.2782 | 0.2750 | 0.2737 |
| 942 | 936 | +0.0627 | 137 | +0.0042 | 0.8239 | 0.8330 | 0.8272 |

Gaia reached the same diagnosis on her own: the gap comes from old recent readings, above all on sensor 0, and the age input is not used.

### 10.2 Method

- **Filler.** An 8-unit GRU with 6 outputs reads the 18 features of the window that ends at step t and estimates all six sensors at t. It uses the other sensors at t and no later value. It learns to rebuild readings hidden by artificial masks (16 scatter and 16 block windows per batch, 300 updates).
- **Forecaster.** The starter GRU, 300 updates, on scatter-masked inputs where each missing value is the filler's estimate. The observed flags and ages stay unchanged.
- **Budget.** 300 + 300 updates, the same 600 as the baseline, but about twice the parameters.

### 10.3 Filler quality (F1, dev)

Squared error on hidden readings that are 4 or more steps old under the block mask. The last two columns give filler error / forward-fill error on 1-step gaps.

| Seed | Readings | Filler | Forward fill | Starts better | 1-step gaps, scatter | 1-step gaps, block |
| --- | --- | --- | --- | --- | --- | --- |
| 940 | 1014 | 0.339 | 0.789 | 5 of 5 | 1.42 | 1.56 |
| 941 | 1048 | 0.389 | 0.802 | 5 of 5 | 1.93 | 1.47 |
| 942 | 996 | 0.336 | 0.669 | 5 of 5 | 1.60 | 1.79 |

### 10.4 Pipeline on dev (F3)

| Seed | Model | Scatter RMSE | Block RMSE | Scatter MSE change | Block MSE change |
| --- | --- | --- | --- | --- | --- |
| 940 | GRU, scatter-trained | 0.4621 | 0.4800 | – | – |
| 940 | GRU, mixed-trained | 0.4575 | 0.4754 | -2.0% [-3.7, -0.2] | -1.9% [-4.3, +0.9] |
| 940 | Fill-then-forecast | 0.4591 | 0.4678 | -1.3% [-3.2, +0.7] | -5.0% [-9.1, -1.1] |
| 941 | GRU, scatter-trained | 0.5200 | 0.5274 | – | – |
| 941 | GRU, mixed-trained | 0.5210 | 0.5231 | +0.4% [-0.7, +1.6] | -1.6% [-3.7, -0.1] |
| 941 | Fill-then-forecast | 0.5278 | 0.5241 | +3.0% [+1.3, +5.1] | -1.3% [-4.8, +1.7] |
| 942 | GRU, scatter-trained | 0.8725 | 0.9077 | – | – |
| 942 | GRU, mixed-trained | 0.8811 | 0.9095 | +2.0% [+0.8, +3.1] | +0.4% [-2.3, +3.1] |
| 942 | Fill-then-forecast | 0.8826 | 0.8989 | +2.4% [-0.8, +6.9] | -1.9% [-5.6, +3.1] |

### 10.5 Pipeline on test (F4, single run)

| Seed | Model | Scatter RMSE | Block RMSE | Value RMSE | Scatter MSE change | Block MSE change | Value MSE change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 940 | GRU, scatter-trained | 0.4562 | 0.4577 | 0.4609 | – | – | – |
| 940 | GRU, mixed-trained | 0.4568 | 0.4579 | 0.4607 | +0.3% [-1.0, +1.2] | +0.1% [-1.8, +1.9] | -0.1% [-1.8, +1.3] |
| 940 | Fill-then-forecast | 0.4553 | 0.4606 | 0.4571 | -0.4% [-2.1, +0.8] | +1.3% [-1.8, +3.9] | -1.6% [-5.5, +1.7] |
| 941 | GRU, scatter-trained | 0.5784 | 0.6107 | 0.6137 | – | – | – |
| 941 | GRU, mixed-trained | 0.5774 | 0.6031 | 0.6165 | -0.4% [-1.9, +1.0] | -2.5% [-6.4, +1.2] | +0.9% [-0.5, +2.4] |
| 941 | Fill-then-forecast | 0.5803 | 0.5983 | 0.6021 | +0.6% [-2.1, +3.0] | -4.0% [-11.4, +2.2] | -3.7% [-7.9, -0.4] |
| 942 | GRU, scatter-trained | 0.8446 | 0.8713 | 0.8609 | – | – | – |
| 942 | GRU, mixed-trained | 0.8485 | 0.8653 | 0.8713 | +0.9% [-0.3, +2.0] | -1.4% [-3.9, +0.6] | +2.4% [+0.8, +3.9] |
| 942 | Fill-then-forecast | 0.8631 | 0.8813 | 0.8731 | +4.4% [+1.2, +8.4] | +2.3% [-1.2, +6.7] | +2.8% [+0.4, +6.9] |

The block-minus-scatter MSE gap of the scatter-trained GRU on test is 940: +0.0014, 941: +0.0384, 942: +0.0458. Seed 940 has almost no block problem in the test period.

Filled values on test, all sensors (signed error under the value mask, then fill MSE):

| Seed | Forward fill, signed | Filler, signed | Forward fill, block MSE | Filler, block MSE | Forward fill, value MSE | Filler, value MSE |
| --- | --- | --- | --- | --- | --- | --- |
| 940 | -0.43 | -0.42 | 0.366 | 0.211 | 0.382 | 0.295 |
| 941 | -0.60 | -0.63 | 0.638 | 0.418 | 0.654 | 0.612 |
| 942 | -0.48 | -0.54 | 0.655 | 0.353 | 0.543 | 0.532 |

RMSE by sensor-0 age, as windows: GRU → pipeline:

| Part | Seed | Age 0 | Age 1-2 | Age 3-5 | Age 6+ |
| --- | --- | --- | --- | --- | --- |
| dev, block | 940 | 671: 0.460 → 0.460 | 68: 0.467 → 0.467 | 63: 0.504 → 0.483 | 130: 0.568 → 0.500 |
| dev, block | 941 | 675: 0.525 → 0.523 | 64: 0.495 → 0.506 | 63: 0.522 → 0.534 | 137: 0.554 → 0.535 |
| dev, block | 942 | 681: 0.883 → 0.889 | 77: 0.868 → 0.865 | 67: 0.874 → 0.846 | 111: 1.085 → 1.006 |
| test, block | 940 | 684: 0.471 → 0.473 | 58: 0.365 → 0.371 | 61: 0.326 → 0.336 | 135: 0.475 → 0.479 |
| test, block | 941 | 675: 0.597 → 0.600 | 64: 0.579 → 0.581 | 61: 0.652 → 0.623 | 141: 0.667 → 0.585 |
| test, block | 942 | 680: 0.817 → 0.840 | 70: 0.796 → 0.819 | 63: 1.044 → 1.032 | 120: 1.083 → 1.045 |
| test, value | 940 | 677: 0.438 → 0.439 | 178: 0.515 → 0.512 | 47: 0.519 → 0.484 | 36: 0.511 → 0.459 |
| test, value | 941 | 675: 0.564 → 0.564 | 124: 0.676 → 0.673 | 56: 0.835 → 0.790 | 86: 0.712 → 0.643 |
| test, value | 942 | 673: 0.835 → 0.842 | 139: 0.800 → 0.840 | 57: 1.055 → 1.077 | 64: 1.041 → 1.045 |

### 10.6 Doubled budget (F5, dev, after the freeze)

MSE change of the pipeline against the single GRU, at 600 and at 1200 updates for each:

| Seed | Mask | 600 updates | 1200 updates |
| --- | --- | --- | --- |
| 940 | scatter | -1.3% | -0.1% [-2.5, +2.3] |
| 940 | block | -5.0% | -4.4% [-8.7, -0.1] |
| 941 | scatter | +3.0% | +5.1% [+1.2, +8.7] |
| 941 | block | -1.3% | -1.5% [-7.4, +3.0] |
| 942 | scatter | +2.4% | +5.9% [-1.2, +16.3] |
| 942 | block | -1.9% | +1.6% [-4.5, +9.8] |

The half budget of the forecaster does not explain the scatter cost. The weak 1-step fills are the likelier cause.

### 10.7 Verdicts

| ID | Prediction | Verdict | Evidence |
| --- | --- | --- | --- |
| H-F1 (dev) | The filler beats forward fill on readings 4+ steps old | Supported | 3 of 3 seeds, 5 of 5 starts each |
| H-F2 (dev) | Lower block MSE than the scatter-trained and the mixed-trained GRU, with scatter MSE at most 2% worse | Not supported (trade-off) | Below the mixed-trained GRU in 2 of 3 seeds. Scatter more than 2% worse in 2 of 3 seeds |
| P1 (test) | Block MSE below the scatter-trained GRU | Falsified | True in 1 of 3 seeds |
| P2 (test) | (a) Both fills are too low under the value mask. (b) The filler less so | Falsified by (b) | (a) 3 of 3 seeds, (b) 1 of 3 seeds |
| P3 (test) | (a) The value mask is harder than blocks. (b) The pipeline beats the GRU under the value mask | Falsified by (a) | (a) 1 of 3 seeds, (b) 2 of 3 seeds |

## 11. Team comparison on the test windows

`final/compare_gaia.py` pairs both frozen runs window by window. The errors of the shared starter GRU agree (largest relative difference 4e-07). The baseline here is the GRU **with** age input, so the decayed-fill values differ slightly from section 9, where the baseline has zeroed ages. Cells: change in MSE with a 95% paired moving-block bootstrap interval, as a description only. The intervals differ slightly from section 10.5 because the bootstrap draws use other random seeds.

Stale windows (age 3+; counts scatter 28, 17, 26; block 195, 202, 183; value 83, 142, 121):

| Mask | Method | 940 | 941 | 942 |
| --- | --- | --- | --- | --- |
| scatter | Persistence | +81.6% [+29.5, +149.6] | -0.2% [-37.9, +36.4] | +0.2% [-31.0, +100.7] |
| scatter | Decayed persistence | -4.2% [-16.3, +9.3] | -12.7% [-36.7, +10.3] | -4.8% [-24.2, +36.2] |
| scatter | Starter GRU, ages zeroed | +0.0% [+0.0, +0.0] | +0.0% [-0.1, +0.1] | +0.3% [-0.1, +0.5] |
| scatter | Decayed fill | -5.8% [-13.1, +3.6] | +1.1% [-2.4, +5.9] | +1.2% [-2.8, +4.6] |
| scatter | GRU, mixed-trained | -3.9% [-10.8, +5.0] | -2.8% [-7.8, +6.6] | +4.5% [+0.4, +16.5] |
| scatter | Fill-then-forecast | -5.3% [-17.0, +8.4] | +6.8% [-2.3, +21.8] | +11.7% [+2.3, +30.7] |
| block | Persistence | +53.0% [+17.4, +114.4] | +53.1% [+3.7, +92.5] | +194.2% [+108.8, +275.7] |
| block | Decayed persistence | -7.1% [-22.1, +11.0] | +5.5% [-29.4, +58.4] | -14.5% [-28.2, +6.3] |
| block | Starter GRU, ages zeroed | +0.0% [-0.3, +0.4] | -0.2% [-0.5, +0.0] | -0.1% [-0.4, +0.3] |
| block | Decayed fill | -5.3% [-16.3, +8.0] | -11.3% [-30.6, +13.7] | -17.8% [-23.9, -9.3] |
| block | GRU, mixed-trained | -0.8% [-6.4, +3.7] | -9.1% [-15.8, +0.9] | -0.4% [-4.6, +2.8] |
| block | Fill-then-forecast | +2.7% [-9.8, +20.5] | -18.9% [-31.1, +2.3] | -5.4% [-11.6, +2.7] |
| value | Persistence | +12.6% [-11.0, +51.9] | +4.0% [-11.7, +18.8] | +2.4% [-13.3, +38.1] |
| value | Decayed persistence | +22.3% [-3.7, +34.4] | +32.2% [+22.3, +48.1] | +8.6% [-12.6, +56.6] |
| value | Starter GRU, ages zeroed | +0.0% [-0.1, +0.0] | -0.1% [-0.3, +0.0] | -0.8% [-1.2, -0.1] |
| value | Decayed fill | +2.9% [-8.0, +10.9] | +11.0% [+6.4, +17.9] | +0.8% [-1.8, +3.3] |
| value | GRU, mixed-trained | -2.0% [-5.8, +2.1] | +4.0% [+1.3, +6.7] | +3.7% [-2.4, +9.8] |
| value | Fill-then-forecast | -15.7% [-26.0, +3.2] | -14.8% [-22.0, -6.3] | +2.4% [-2.2, +12.4] |

All windows:

| Mask | Method | 940 | 941 | 942 |
| --- | --- | --- | --- | --- |
| scatter | Persistence | +42.5% [+31.1, +55.6] | +20.8% [+7.5, +35.3] | +38.3% [+29.0, +53.4] |
| scatter | Decayed persistence | -3.4% [-5.6, -1.6] | -2.3% [-9.4, +6.1] | +0.1% [-4.3, +7.6] |
| scatter | Starter GRU, ages zeroed | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| scatter | Decayed fill | -0.6% [-1.1, -0.1] | -0.2% [-0.6, +0.1] | -0.1% [-0.7, +0.7] |
| scatter | GRU, mixed-trained | +0.3% [-1.0, +1.1] | -0.4% [-1.8, +0.9] | +0.9% [-0.3, +2.0] |
| scatter | Fill-then-forecast | -0.4% [-2.2, +0.8] | +0.6% [-2.0, +3.3] | +4.4% [+1.4, +8.3] |
| block | Persistence | +38.4% [+27.6, +50.6] | +25.4% [+8.4, +46.3] | +85.7% [+56.4, +119.3] |
| block | Decayed persistence | -4.1% [-8.1, -0.6] | -2.8% [-13.6, +7.5] | -5.3% [-13.3, +5.6] |
| block | Starter GRU, ages zeroed | +0.1% [+0.0, +0.2] | -0.1% [-0.2, +0.0] | +0.0% [-0.2, +0.2] |
| block | Decayed fill | -1.3% [-3.9, +1.5] | -2.7% [-11.1, +3.1] | -3.9% [-8.1, +0.3] |
| block | GRU, mixed-trained | +0.1% [-1.7, +1.8] | -2.5% [-6.4, +1.2] | -1.4% [-3.8, +0.4] |
| block | Fill-then-forecast | +1.3% [-1.9, +3.7] | -4.0% [-11.8, +2.3] | +2.3% [-1.4, +6.6] |
| value | Persistence | +29.3% [+19.1, +40.8] | +10.2% [-1.1, +23.1] | +19.4% [+8.7, +33.4] |
| value | Decayed persistence | +1.4% [-2.5, +5.7] | +7.7% [+1.3, +14.6] | +0.8% [-5.6, +10.4] |
| value | Starter GRU, ages zeroed | +0.0% [-0.1, +0.0] | +0.0% [-0.1, +0.1] | -0.2% [-0.5, +0.0] |
| value | Decayed fill | -0.1% [-1.3, +1.0] | +2.8% [+1.1, +4.6] | +0.1% [-0.6, +0.8] |
| value | GRU, mixed-trained | -0.1% [-1.9, +1.3] | +0.9% [-0.6, +2.4] | +2.4% [+0.8, +3.9] |
| value | Fill-then-forecast | -1.6% [-5.5, +1.7] | -3.7% [-7.7, -0.4] | +2.8% [+0.2, +6.6] |

Neither method wins everywhere. Decayed fill costs nothing on scattered gaps and lowers the error on stale block windows in 3 of 3 seeds, but goes the wrong way under the value mask. Fill-then-forecast helps stale value-mask windows in 2 of 3 seeds, because it reads the other sensors, but it can cost accuracy on scattered gaps. Many intervals include 0.

## 12. All hypotheses and verdicts

The exact falsifiers are in `research/HYPOTHESES.md` (Hella) and in `research/solution/impute.md` on Gaia's branch.

| ID | Claim | Data | Verdict | Key numbers |
| --- | --- | --- | --- | --- |
| H1 | A stale sensor-0 value at the origin causes the gap | dev | Trigger, not cause | On the same stale windows the GRU loses 3.2, 47.6, 9.5 times as much as the Kalman filter |
| H2 | Lost history anywhere in the window causes the gap | dev | Rejected | Cost at 8 or 16 steps before the origin: at most 0.0035 MSE |
| H3 | Scatter training never shows old values | dev | Half right | Model failure 52%, 82%, 90% of the gap, but block or mixed training does not fix the trust |
| H4 | The GRU does not fall back on the other sensors | dev | Holds, wider | Outage on the 5 others costs the GRU 0.013 to 0.190, the Kalman filter 0.004 to 0.010 |
| H5 | The hidden state forgets the age | dev | Partly right | "How old" probe 0.64 to 0.69, input 0.99 to 1.00 |
| H6 | Noisy targets hide the discount | dev | Rejected | Clean teacher keeps 1.07, 0.89, 0.81 of the excess |
| T1 | A transformer shows the same model failure | dev | Holds, 3 of 3 | Share 0.70, 0.92, 0.70 |
| T2 | Its trust does not fall with age | dev | Holds, 2 of 3 | Trust at 9+ 0.27, 0.21, 0.12 |
| T3 | It keeps the age but does not use it | dev | Rejected, 3 of 3 | Probe 0.57, 0.57, 0.56, bar 0.85 |
| T4 | A GRU with Adam behaves the same | dev | Holds, 2 of 3 | Trust at 9+ 0.26, 0.16, 0.11 |
| R1 | Real data: old windows carry at least half of the gap | Beijing dev | Holds, 2 of 3 | 0.66, 0.74, 0.48 |
| R2 | Real data: the best linear trust falls, the GRU trust does not | Beijing dev | Holds, 3 of 3 | GRU error on old windows +1%, +1%, +11% against the reference |
| H7 | Decayed fill removes at least half of the stale excess | dev | Rejected | 70%, 4%, 15% |
| H7m | With decayed fill, trust falls with age | dev | Holds, 3 of 3 | Trust at 9+ 0.06, 0.05, 0.00 |
| C1 | One quantile undercovers stale block windows | dev | Holds, 2 of 3 | 0.80, 0.88, 0.83 |
| C2 | One quantile per age bin, with outages, holds coverage | dev | Holds, 3 of 3 | 0.85, 0.96, 0.91 |
| C3 | Outages alone do not fix it | dev | Holds, 2 of 3 | 0.79, 0.89, 0.84 |
| T7, T7m, TC1, TC2, L1 | Section 9.7 | test | Hold | Section 9.7 |
| L2 | Age-conditional coverage breaks under the value mask | test | Rejected | 0.90, 0.82, 0.87 |
| H-F1 (Gaia) | The filler beats forward fill on old readings | dev | Supported | Section 10.3 |
| H-F2 (Gaia) | The pipeline lowers block error at no scatter cost | dev | Not supported | Section 10.4 |
| P1, P2, P3 (Gaia) | Section 10.7 | test | Falsified | Section 10.7 |

## 13. Deviations, late additions and checks that failed

1. **Transformer size.** T1 was registered with width 32. The models that ran have width 16, with dropout. Width 32 overfitted the training windows, and the size was picked from 8 settings by dev scatter RMSE. `HYPOTHESES.md` does not record this change.
2. **Pilots before Step 2.** Two small pilots on dev came before the Step 2 hypotheses (`HYPOTHESES.md` says so). H7 and C1 to C3 are therefore not blind to dev.
3. **Order of the two test runs.** Gaia's test run and its outcomes are from 2026-12-18, 22:59 (+0100). T7, T7m, TC1 and TC2 were registered on 2026-12-19, 15:27. The Step 2 methods, L1 and L2 are older than Gaia's run (2026-12-18, 17:58 to 18:02).
4. **Analyses added after a first run.** The "how old" probe in E6, the residual correlation in E7, and in E10 the sensor-0-only Kalman filter and the "stale minus fresh" excess. They did not change a falsifier.
5. **Failed checks in E7.** The noise doses have no common trend over seeds, and the teacher with full noise does not match real targets in 2 of 3 seeds.
6. **Fewer starts in E4b.** 3 starts, not 5.
7. **Wording of the age-input effect.** Some pages say the age input changes block RMSE "by at most 0.0003". That is the block-trained GRU (0.00026). For the scatter-trained GRU it is 0.00036.
8. **Mean trust over seeds.** Some pages give the GRU trust only as a mean (0.21 → 0.28). Per seed it rises in 2 of 3 seeds and stays about level in 942.

## 14. Limits

- Synthetic data from one linear generator, and three data seeds.
- The stale windows of a seed come from only about 21 to 23 distinct block outages.
- Small models only: an 8-unit GRU, one 32-unit check and a small transformer, at a short training budget.
- The Kalman filter knows the true model. It shows that the information is in the window, not that a learned model can reach its error. Under the value mask it is not a lower bound.
- Decayed fill and the intervals assume that a gap says nothing about the hidden value. The value mask breaks this.
- Windows overlap and the test period is later, so the conformal coverage is measured, not guaranteed.
- Decayed fill and the intervals were not tested on the Beijing data.
- The test has been used. A new method, such as a fill with both the age discount and the other sensors, needs a new test set.

## 15. Reports, literature and paper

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

| File | Title |
| --- | --- |
| `fig_overview_stale_fill_and_responses` | A Stale Fill at the Forecast Origin and Three Ways to Respond |
| `fig_diagnosis_gap_split_outage_position_trust` | Why Blocks Hurt: Gap Split, Outage Position, and Trust by Age |
| `fig_decayed_fill_gain_and_fill_bias` | Decayed Fill Helps Under Random Outages and Hurts When High Values Are Hidden |
| `fig_conformal_stale_window_coverage` | Coverage on Stale Windows by Interval Type |
| `fig_response_comparison_stale_windows` | Decayed Fill and Fill-Then-Forecast on the Same Stale Test Windows |
| `fig_appendix_trust_transformer_and_real_data` | Trust by Age in Other Models and on Real Data |
| `fig_appendix_fill_then_forecast_error_by_age` | Fill-Then-Forecast Gains Sit on Old Windows |

## 16. Files and commands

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

## 17. Open items

State on 2026-12-19. The paper and the code zip are due on 2026-12-21, 23:59 Toronto time.

- Téa's method and results are not in this repository.
- Gaia's branch `step1_gaia` and her tag `freeze-gaia` are not on the remote. They exist only in a local clone, and the team comparison reads her files from there.
- The paper sections listed in section 15 as placeholders, the group number and the student IDs on the cover sheet.
- The AI use statement is mandatory.
- The full text of Chen et al. (2026, ACP-TSM) has not been read. Check it before any novelty claim about the intervals.
