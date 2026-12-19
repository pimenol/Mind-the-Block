# Paper content: what the 8-page report must contain

This file lists everything the paper text needs, section by section: the points to make, draft text, numbers, figures and tables. `report/build_summary.py` builds it from `report/template_paper.md`. Every number comes from `results/*.json`, the same numbers as `report/summary.html`. Do not type numbers into the paper by hand. Copy them from this file or from the summary page.

Course deliverable: a report of at most 8 pages plus a code zip. Team: Gaia, Téa, Hella. Each person tested one solution; the paper compares them.

Conventions for the whole text:

- State the seeds behind each claim ("3 of 3 seeds") and give per-seed values or the range over seeds. Seed 942 has about 3 times the error scale of the others, so never give only a mean over seeds.
- The data seed is the unit of replication. The 5 GRU initializations are averaged inside a seed. Overlapping windows are not independent.
- The Kalman filter is a measuring tool, not a competing forecaster.
- A negative result is reported with the same care as a positive one.
- Write "dev" results and "test" results apart. Only section 6 uses the test period.

## 0. Course requirements and where the paper meets them

| Requirement (course README) | Where in the paper | What to say |
|---|---|---|
| A testable claim beyond "blocks are worse than scattered gaps" | Sections 1, 4 | Stale-fill trust: the GRU does not discount a held value by its age. 52% to 90% of its block gap is model failure (dev, 3 of 3 seeds). |
| Separate at least two candidate explanations and test a competing one | Section 4, Table 1 | H1 stale value at the origin vs H2 lost history vs H3 training support vs H4 cross-sensor failure; then H5 memory vs H6 noisy targets. |
| An age input alone is not a contribution (GRU-D) | Sections 2, 4 | The age input changes block RMSE by at most 0.0003. Cite Che et al. (2018). |
| An age-matched comparison or another intervention, not only matched missing fraction | Section 4 | E2 moves one 8-step outage through the window. Gaia's E5 compares age-matched windows. |
| Build and test one training change, diagnostic or scoped statement | Sections 5, 6 | Decayed fill (fix), age-conditional intervals (diagnostic), fill-then-forecast (Gaia's fix). |
| Include persistence and the age-aware GRU, match budgets, same examples | Sections 3, 5, 6 | All arms use the starter budget (600 updates); the pipeline uses 300 + 300. Every method is scored on the same windows and targets. |
| Unit of replication, per-seed results and uncertainty | Section 3 and every table | Data seed; per-seed values; paired moving-block bootstrap for the team comparison. |
| Freeze before the final run; never tune on final results | Section 6.1 | Tags `freeze-step2` and `freeze-gaia`, model hashes, single run. |
| Evaluate frozen methods also on scatter and block masks on the test period | Section 6 | Done for every method, so the period effect and the mask effect are separate. |
| Evaluate on the withheld condition and say where the conclusion stops applying | Sections 6, 7 | The value mask reverses the decayed-fill gain. Seed 941 shows a period effect on coverage. |

## 1. Title and abstract

Title (proposal): **Stale-Fill Trust: why a small forecaster fails under block outages, and where two fixes stop working**

Abstract (draft, about 170 words):

> The same share of missing readings can come as scattered gaps or as long outages. A small GRU trained on scattered gaps forecasts worse under 8-step outages, even though both masks remove the same number of readings. We split this gap with a Kalman filter that knows the generator: 52% to 90% of it is model failure, not lost information (3 of 3 data seeds). The trigger is a stale value at the forecast origin. The cause is that the GRU does not discount a forward-filled value by its age: its trust goes from 0.21 at age 0 to 0.28 at age 9+, while the Kalman filter goes from 0.32 to 0.01. A small transformer and real PM2.5 data show the same error. We test responses on a frozen, single final run. A decayed fill lowers stale-window error under test block outages (−18% to −5%) but raises it under value-dependent missingness (+2% to +11%). Intervals with one conformal quantile per data age keep stale coverage on test. A fill-then-forecast pipeline that reads the other sensors helps under value-dependent missingness in 2 of 3 seeds but costs accuracy on scattered gaps.

## 2. Introduction (about 0.75 page)

Points to make, in this order:

1. The task: forecast sensor 0 six steps ahead from 24 steps of six sensors with missing readings. Training uses scattered gaps, deployment can have long outages.
2. Matching the missing fraction does not match the exposure. A block mask makes sensor 0 stale at the origin in about 1 in 5 windows, a scatter mask in about 1 in 50.
3. The question is not "are blocks worse" but "why". The answer decides which fix can work.
4. Contributions (one bullet each):
   - A decomposition of the block-minus-scatter gap into information lost (Kalman filter gap) and model failure (GRU excess). 52% to 90% is model failure.
   - The mechanism, stale-fill trust, separated from three competing explanations by interventions on the same windows.
   - Two responses to the mechanism: decayed fill and age-conditional conformal intervals (Hella), and fill-then-forecast (Gaia). [Téa: add one bullet for her solution.]
   - A single frozen test on a later period with scatter, block and value-dependent masks, which shows where each response stops working.

## 3. Related work (about 0.5 page)

Must cite and position against:

- **Che et al. (2018), GRU-D.** The mask and the time since the last observation as inputs, and a learned input decay toward the empirical mean. Say plainly: the starter's age input is GRU-D's input without the decay, so an age input alone is not a contribution. Our decayed fill has GRU-D's form, `mean + r(age)(last − mean)`, but r is fixed from the training autocorrelation, not learned. The contribution is the diagnosis and the test, not the formula.
- **Cao et al. (2018), BRITS.** Estimates a missing value from the other sensors at the same step. This is the idea behind Gaia's filler. BRITS is bidirectional, so not causal; Gaia's filler is causal.
- **Rubin (1976)** for MCAR / MAR / MNAR. The value mask is missing not at random: the gap depends on the hidden value.
- **Le Morvan et al. (2021).** Impute-then-regress can be optimal, but under MNAR the right imputation conditions on the mask. A fill that ignores the mask (forward fill, decayed fill) is biased there. This explains the value-mask result.
- **Vovk (2012)** (Mondrian, category-wise conformal validity) and **Zaffran et al. (2023), CP-MDA** (conformal prediction with missing values, mask-conditional validity, missing-data augmentation of the calibration set). Our synthetic outages are a time-series version of that augmentation, and the age bin is a low-dimensional summary of the mask. Zaffran et al. show that calibrating by the count of missing entries fails; we condition on age at the origin instead.
- **Barber et al. (2023)** for conformal prediction without exchangeability (overlapping windows, a later period).
- **Huang and Chang (2026)** audit conformal coverage by outage length but do not calibrate for it. **ACP-TSM (Chen et al., TMLR 2026)** targets coverage across missing patterns in time series. Only its abstract was read. Check the full text before any novelty claim about age-conditional intervals.
- **Cini et al. (2022), GRIN** and **Marisca et al. (2024)** use block and point missingness settings, but train and test on the same pattern.

## 4. Data and set-up (about 0.75 page)

Must include:

- Data: synthetic six-sensor benchmark, 3 seeds (940, 941, 942), train / dev / test of 2800 / 1000 / 1000 steps. 3.5% natural missingness, kept in every condition. Targets with natural missingness are dropped.
- Masks: each removes exactly 25% of the valid readings per sensor. Scatter (training), block of 8 steps (dev), value (high values hidden, final test only). Same counts, different ages and co-missingness. Masks only remove inputs; the scored targets never change.
- Inputs: 18 features per step (normalized forward-filled values, the observed mask, age / 48 or zeros). Mean and scale from training observations only. The fill is causal. No target or future value fills an input.
- Models: the starter GRU (8 units, 12 epochs of 1600 windows, batch 32, so 600 updates, learning rate 0.025, gradient clip 5). Two arms with the same initialization and minibatch order: age input, or zeros in the same slots. Persistence (repeat the last sensor-0 value).
- Replication: 5 initializations per seed, averaged inside the seed. Mask seeds: training seed + 10, evaluation seed + 20.
- Reference: a Kalman filter with the true generator parameters, restarted on each 24-step window. Its block-minus-scatter gap is the information the mask removes. The GRU's excess over it is model failure. Under the value mask the gap itself is informative, so the filter is not a lower bound there.
- Trust: forecast change per unit change of the last real sensor-0 reading, by its age at the origin.
- Stale window: sensor 0 is 3 or more steps old at the origin. Report the exposure: on test, 183 to 202 stale windows per seed under block, from 21 to 23 distinct outages.
- Uncertainty: per-seed values and "k of 3 seeds". For paired method comparisons, a moving-block bootstrap over windows (block 48, 2000 draws), as a description only.

## 5. Diagnosis: why blocks hurt (about 1.5 pages)

Draft text:

> On dev, the Kalman filter loses little under the block mask. The GRU loses much more on the same windows: 52% to 90% of its block-minus-scatter gap is excess over the filter (3 of 3 seeds, Figure 1). The information is still in the window; the model does not use it.

Then one short paragraph per hypothesis (Table 1 holds the verdicts):

- **H1, stale value at the origin: trigger, not cause.** An 8-step outage that reaches the origin of sensor 0 costs the GRU 0.049 to 0.163 MSE and the Kalman filter 0.001 to 0.010.
- **H2, lost history: rejected.** The same outage ending 8 or 16 steps before the origin costs every model about 0 (3 of 3 seeds). Gaia's E3 agrees independently: making only the last 4 steps scatter-like closes 940: 97%, 941: 96%, 942: 102% of the block gap.
- **H3, training support: half right.** The fault is in the model, but block or mixed training at the same budget does not teach the GRU to discount old values.
- **H4, cross-sensor failure: holds, wider.** Outages on the 5 other sensors cost the GRU 0.013 to 0.190 MSE and the filter 0.004 to 0.010. The GRU trusts the held value of every sensor.
- **Mechanism (Figure 2).** Trust in the last sensor-0 value: Kalman filter 0.32 → 0.01 from age 0 to 9+, GRU 0.21 → 0.28.
- **H5, memory: partly right.** A probe reads "old or not" from the GRU state (0.71 to 0.81) but not "how old" (0.64 to 0.69; the input gives 0.99 to 1.00). The largest Jacobian eigenvalue is 0.59 to 0.65. A new readout on the frozen state removes at most 1% of the stale excess.
- **H6, noisy targets: rejected.** Trained on the clean Kalman-filter target, the GRU keeps 0.81 to 1.07 of the stale excess, and its trust at age 9+ stays 0.25 to 0.31.
- **Generality (one paragraph, Step 1c).** A small transformer: model-failure share 0.70 to 0.92, trust at age 9+ 0.12 to 0.27, near-uniform attention (0.036 to 0.059 per step). A PyTorch GRU with Adam: trust at age 9+ 0.11 to 0.26. Real Beijing PM2.5 data: stale windows carry 0.48 to 0.74 of the GRU gap; the ridge reference trust falls with age, the GRU trust rises (3 of 3 stations); the cost there is small (1% to 11%).

Figure 1: gap split into information lost and model failure, per seed (`report.html`, chart "gap").
Figure 2: trust by age, Kalman filter vs GRU (`report.html`, chart "sens").
Table 1: H1 to H6, T1 to T4, R1, R2 with verdict and key number (copy from `summary.html`, sections 2 and 3).

## 6. Methods: three responses (about 1 page)

### 6.1 Decayed fill (Hella)

> Each missing reading is filled with `mean + r(age) · (last − mean)`, where r is the autocorrelation of the same sensor on training readings (lags up to 80) and the mean is the training mean. A fresh value is kept; an old value moves toward the mean as fast as the data forget it. The starter GRU is trained on scatter windows with this fill, with the same initialization, minibatch order and budget as the starter.

Mention: r is estimated from training data only; nothing is learned. Decayed persistence (the same rule with no GRU) is a baseline. It has a lower dev scatter RMSE than the starter GRU in 3 of 3 seeds.

### 6.2 Age-conditional conformal intervals (Hella)

> Split conformal 90% intervals: forecast ± a quantile of the absolute error. One quantile per sensor-0 age bin (0, 1-2, 3+), with the index ceil((n+1)(1−α)) and α = 0.1. Scatter masks rarely make sensor 0 stale, so the calibration windows also get synthetic outages of 4 and 16 steps. The 8-step test blocks are a length the calibration never saw. No training.

### 6.3 Fill-then-forecast (Gaia)

> A filler GRU with 6 outputs reads the starter's 18 features for the window ending at step t and guesses all six sensors at t. It uses the other sensors' readings at t and is causal. It is trained to rebuild readings hidden by artificial masks (16 scatter and 16 block windows per minibatch, 300 updates). The unchanged starter GRU then forecasts from inputs where every missing value is the filler's guess (300 updates). The missing flags and ages stay unchanged. The budget is 300 + 300 = 600 updates; the two models have about twice the parameters of one GRU.

### 6.4 Téa's solution

[To be written by Téa: method, budget, registered predictions, dev result, test result. Her code and results are not in this repository.]

### 6.5 Registered predictions

One table with every registered claim and its falsifier, written before the run that tests it (from `research/HYPOTHESES.md` and Gaia's `impute.md`): H7, H7m, C1 to C3 (dev); T7, T7m, TC1, TC2, L1, L2 (test); H-F1, H-F2 (Gaia, dev); P1 to P3 (Gaia, test).

## 7. Results on dev (about 0.75 page)

- **H7 rejected.** Decayed fill removes 940: 70%, 941: 4%, 942: 15% of the stale excess (1 of 3 seeds at 50%). Why: the starter GRU is also above the Kalman filter on fresh windows; that fresh excess is 940: 16%, 941: 76%, 942: 61% of the stale excess, and no fill can remove it.
- **H7m holds.** With decayed fill, trust at age 9+ is 940: 0.06, 941: 0.05, 942: -0.00 (starter GRU 940: 0.34, 941: 0.32, 942: 0.17).
- **C1 holds.** One scatter quantile covers stale block windows at 940: 0.80, 941: 0.88, 942: 0.83.
- **C2 holds.** Per-age-bin quantiles with synthetic outages: stale coverage 940: 0.85, 941: 0.96, 942: 0.91, overall 0.88 to 0.91. The intervals are 1% to 4% wider overall and 15% to 22% wider on stale windows.
- **C3 holds.** Synthetic outages with one quantile: stale coverage 940: 0.79, 941: 0.89, 942: 0.84. The age bins do the work, not the extra data.
- **Gaia, H-F1 supported.** On hidden readings 4+ steps old (dev block), fill MSE of the filler vs forward fill: 940: 0.339 vs 0.789, 941: 0.389 vs 0.802, 942: 0.336 vs 0.669. On 1-step gaps the filler is worse (1.4 to 1.9 times forward fill).
- **Gaia, H-F2 not supported (trade-off).** Block MSE vs the scatter-trained age-aware GRU: 940: -5.0% [-9.1, -1.1], 941: -1.3% [-4.8, +1.7], 942: -1.9% [-5.6, +3.1]. Scatter: 940: -1.3% [-3.2, +0.7], 941: +3.0% [+1.3, +5.1], 942: +2.4% [-0.8, +6.9], more than 2% worse in 2 of 3 seeds.

## 8. Final test (about 1.5 pages)

### 8.1 Protocol

> The claim, preprocessing, methods, settings and predictions were frozen before any code read the test partition (tags `freeze-step2` and `freeze-gaia`). Nothing was retrained. All 60 frozen model files of Step 2 matched their SHA-256 hashes before and after the run. The starter GRU and persistence reproduce `python starter.py --final` (largest difference 6e-08). Each method ran once on the test period with the scatter, block and value masks, so a change from dev can be traced to the period (scatter, block) or to the mask (value).

### 8.2 Results

- **T7 holds.** Under the test block mask decayed fill changes stale-window MSE by 940: -5%, 941: -11%, 942: -18%. It removes 940: 37%, 941: 20%, 942: 41% of the stale excess (dev: 940: 70%, 941: 4%, 942: 15%).
- **T7m holds.** Trust at age 9+ with decayed fill: 940: 0.07, 941: 0.05, 942: 0.00 (starter GRU 940: 0.39, 941: 0.34, 942: 0.18, Kalman filter 940: 0.02, 941: 0.01, 942: 0.01).
- **L1 holds, and the gain changes sign.** Under the value mask decayed fill changes stale-window MSE by 940: +3%, 941: +11%, 942: +2%. Mechanism: the value mask hides high readings, so forward fill is already too low on stale windows (940: -0.44, 941: -0.81, 942: -1.06 sensor units). The decay pulls toward the training mean, lower again (940: -0.63, 941: -0.97, 942: -1.20). Under the block mask the decay moves the error toward zero (940: -0.07, 941: +0.29, 942: +0.49 → 940: -0.01, 941: +0.14, 942: +0.33). This is the MNAR case of Le Morvan et al.
- **TC1 holds.** One scatter quantile covers stale test block windows at 940: 0.92, 941: 0.80, 942: 0.80.
- **TC2 holds.** Age-conditional stale block coverage 940: 0.94, 941: 0.86, 942: 0.88. Overall coverage is low in seed 941 for every interval (0.83 to 0.87). This is a period effect, not a mask effect: starter GRU scatter RMSE 0.520 on dev, 0.578 on test.
- **L2 rejected.** Under the value mask, age-conditional stale coverage is 940: 0.90, 941: 0.82, 942: 0.87; it breaks only in 1 of 3 seeds. One quantile gives 940: 0.84, 941: 0.75, 942: 0.82.
- **Gaia, P1 falsified.** Test block MSE of the pipeline vs the scatter-trained GRU: 940: +1.3% [-1.8, +3.9], 941: -4.0% [-11.4, +2.2], 942: +2.3% [-1.2, +6.7]. In seed 940 the test period has almost no block problem (gap +0.0014 on test, +0.0169 on dev).
- **Gaia, P2 falsified in part (b).** Under the value mask both fills are biased low (3 of 3), but the filler is less biased in only 1 of 3 (signed error over all sensors, forward fill vs filler: 940: -0.43 vs -0.42, 941: -0.60 vs -0.63, 942: -0.48 vs -0.54). Its fill MSE is still lower than forward fill's in 3 of 3.
- **Gaia, P3 falsified in part (a).** Value masks are harder than blocks in only 1 of 3. The pipeline beats the GRU under the value mask in 2 of 3: 940: -1.6% [-5.5, +1.7], 941: -3.7% [-7.9, -0.4], 942: +2.8% [+0.4, +6.9].

### 8.3 Team comparison on the same test windows

> Gaia's saved test errors pair with ours window by window (largest relative difference of the shared baseline 4e-07). Against the age-aware starter GRU, on stale windows:
> - block mask: decayed fill 940: -5.3% [-16.3%, +8.0%], 941: -11.3% [-30.6%, +13.7%], 942: -17.8% [-23.9%, -9.3%]; fill-then-forecast 940: +2.7% [-9.8%, +20.5%], 941: -18.9% [-31.1%, +2.3%], 942: -5.4% [-11.6%, +2.7%];
> - value mask: decayed fill 940: +2.9% [-8.0%, +10.9%], 941: +11.0% [+6.4%, +17.9%], 942: +0.8% [-1.8%, +3.3%]; fill-then-forecast 940: -15.7% [-26.0%, +3.2%], 941: -14.8% [-22.0%, -6.3%], 942: +2.4% [-2.2%, +12.4%].
> On all scatter windows: fill-then-forecast 940: -0.4% [-2.2%, +0.8%], 941: +0.6% [-2.0%, +3.3%], 942: +4.4% [+1.4%, +8.3%]; decayed fill 940: -0.6% [-1.1%, -0.1%], 941: -0.2% [-0.6%, +0.1%], 942: -0.1% [-0.7%, +0.7%].
> The filler reads the other sensors at the same step, so it can see that a hidden value is high. The decayed fill uses only the sensor's own past and cannot.

Figure 3: decayed fill, change in stale MSE on dev block, test block and test value (`final.html`, chart "change").
Figure 4: signed error of the held value, forward vs decayed fill, block vs value (`final.html`, chart "fillerr").
Figure 5: stale coverage by interval type, test block and value (`final.html`, chart "cover").
Figure 6: team comparison on stale windows (`final.html`, chart "team_stale").
Table 2: test verdicts T7 to L2 and P1 to P3 (`summary.html`, sections 5 and 7).
Table 3 (appendix if space is short): per-seed test RMSE of every arm under the three masks (`final.html`, per-seed tables).

## 9. Where the conclusions stop applying (about 0.5 page)

Must list:

1. **Gaps that depend on the value.** Decayed fill assumes a gap says nothing about the value. Under the value mask it hurts in 3 of 3 seeds. A fill that reads other sensors does better there.
2. **A new period.** Coverage needs calibration errors that look like test errors; seed 941 is low overall for every interval on test.
3. **Error that does not depend on age.** Part of the stale excess is also on fresh windows; a fill cannot remove it (H7).
4. **Small evidence base.** 3 data seeds and one synthetic generator. The stale test windows of a seed come from only 21 to 23 distinct block outages. The fix was not tested on the real data.
5. **The reference.** The Kalman filter is a lower bound only when gaps are random.
6. **Scale.** Only small models (8-unit GRU, one 32-unit check, a small transformer) at the course budget. More training starts to bend the trust curve (48 epochs) but keeps 0.58 to 0.90 of the excess.
7. **After the fact.** The test cannot be run again. A fill that combines the age discount with the other sensors would need a new test set.

## 10. Conclusion (about 0.25 page)

> Block outages hurt a small forecaster mostly through model failure: it trusts a held value as if it were fresh. Putting the age discount into the input fixes part of this on a later period with random outages, and age-conditional intervals show when to trust the forecast. Both rest on the assumption that a gap says nothing about the value. When high values are more likely to be missing, the discount points the wrong way, and only a fill that reads the other sensors helps.

## 11. Reproducibility and the code zip

Say in the paper (one paragraph) and include in the zip:

- Python 3 and NumPy (PyTorch on CPU only for E8, E9). `pip install -r requirements.txt`.
- `python check_data.py` and `python research/test_research.py` (includes a test that research code never reads the test partition).
- One script per experiment (`research/e0_*.py` to `research/e11_*.py`), one JSON per script in `results/`. The report pages are built from these files.
- `final/final_step2.py` is the only code that reads the test arrays. It ran once; `final/frozen_models.sha256` holds the model hashes. `python final/final_step2.py --dry` runs the same code on dev.
- Gaia's code is on branch `step1_gaia` (`research/solution/`, frozen at tag `freeze-gaia`). It must be pushed and added to the zip.
- Leave out of the zip: `results/models/` (model cache, can be rebuilt), `data/real/` (downloaded).

## 12. Page budget (8 pages)

| Section | Pages |
|---|---|
| Title, abstract, introduction | 1.0 |
| Related work | 0.5 |
| Data and set-up | 0.75 |
| Diagnosis (Figures 1, 2, Table 1) | 1.5 |
| Methods (three responses, registered predictions) | 1.0 |
| Dev results | 0.75 |
| Final test and team comparison (Figures 3 to 6, Table 2) | 1.5 |
| Where it stops, conclusion | 0.75 |
| References | 0.25 |

If space is short: move H5, H6 and the transformer details to one paragraph, and move the per-seed tables to an appendix (check whether the course allows one).

## 13. References

- Che, Purushotham, Cho, Sontag, Liu. Recurrent Neural Networks for Multivariate Time Series with Missing Values. Scientific Reports 8:6085, 2018. doi:10.1038/s41598-018-24271-9
- Cao, Wang, Li, Zhou, Li, Li. BRITS: Bidirectional Recurrent Imputation for Time Series. NeurIPS 2018.
- Rubin. Inference and Missing Data. Biometrika 63(3):581-592, 1976.
- Le Morvan, Josse, Scornet, Varoquaux. What's a good imputation to predict with missing values? NeurIPS 2021.
- Vovk. Conditional validity of inductive conformal predictors. ACML 2012, PMLR 25.
- Zaffran, Dieuleveut, Josse, Romano. Conformal Prediction with Missing Values. ICML 2023, PMLR 202.
- Barber, Candès, Ramdas, Tibshirani. Conformal prediction beyond exchangeability. Annals of Statistics 51(2), 2023.
- Huang, Chang. When Sensors Fail: Coverage Auditing with Incomplete Sensor Records. arXiv 2611.11324, 2026.
- Chen et al. ACP-TSM. TMLR 2026 (check the full text before citing details).
- Cini, Marisca, Alippi. Filling the G_ap_s: Multivariate Time Series Imputation by Graph Neural Networks. ICLR 2022.
- Marisca, Alippi, Bianchi. Graph-based Forecasting with Missing Data through Spatiotemporal Downsampling. ICML 2024.
- Beijing PM2.5 multi-site air-quality data, UCI Machine Learning Repository (used in Step 1c).

## 14. Open items before submission

- Téa's section (6.4) and her test results, or a sentence that says her solution is not in the paper.
- Push Gaia's branch `step1_gaia`. Today it exists only in a local clone, and the team comparison reads her result files from there.
- Check the full text of ACP-TSM before any novelty claim about age-conditional intervals.
- Agree the author order and who writes which section.
