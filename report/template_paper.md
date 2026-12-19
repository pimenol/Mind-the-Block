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
| A testable claim beyond "blocks are worse than scattered gaps" | Sections 1, 4 | Stale-fill trust: the GRU does not discount a held value by its age. {{S1.EXCESS_RANGE}} of its block gap is model failure (dev, 3 of 3 seeds). |
| Separate at least two candidate explanations and test a competing one | Section 4, Table 1 | H1 stale value at the origin vs H2 lost history vs H3 training support vs H4 cross-sensor failure; then H5 memory vs H6 noisy targets. |
| An age input alone is not a contribution (GRU-D) | Sections 2, 4 | The age input changes block RMSE by at most {{S1.AGE_VS_ZERO}}. Cite Che et al. (2018). |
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

> The same share of missing readings can come as scattered gaps or as long outages. A small GRU trained on scattered gaps forecasts worse under 8-step outages, even though both masks remove the same number of readings. We split this gap with a Kalman filter that knows the generator: {{S1.EXCESS_RANGE}} of it is model failure, not lost information (3 of 3 data seeds). The trigger is a stale value at the forecast origin. The cause is that the GRU does not discount a forward-filled value by its age: its trust goes from {{S1.GRU_SENS_0}} at age 0 to {{S1.GRU_SENS_9}} at age 9+, while the Kalman filter goes from {{S1.KF_SENS_0}} to {{S1.KF_SENS_9}}. A small transformer and real PM2.5 data show the same error. We test responses on a frozen, single final run. A decayed fill lowers stale-window error under test block outages ({{S3.T7_RANGE}}) but raises it under value-dependent missingness ({{S3.L1_RANGE}}). Intervals with one conformal quantile per data age keep stale coverage on test. A fill-then-forecast pipeline that reads the other sensors helps under value-dependent missingness in 2 of 3 seeds but costs accuracy on scattered gaps.

## 2. Introduction (about 0.75 page)

Points to make, in this order:

1. The task: forecast sensor 0 six steps ahead from 24 steps of six sensors with missing readings. Training uses scattered gaps, deployment can have long outages.
2. Matching the missing fraction does not match the exposure. A block mask makes sensor 0 stale at the origin in about 1 in 5 windows, a scatter mask in about 1 in 50.
3. The question is not "are blocks worse" but "why". The answer decides which fix can work.
4. Contributions (one bullet each):
   - A decomposition of the block-minus-scatter gap into information lost (Kalman filter gap) and model failure (GRU excess). {{S1.EXCESS_RANGE}} is model failure.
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
- Stale window: sensor 0 is 3 or more steps old at the origin. Report the exposure: on test, {{S3.N_ST_B}} stale windows per seed under block, from {{S3.OUT_B}} distinct outages.
- Uncertainty: per-seed values and "k of 3 seeds". For paired method comparisons, a moving-block bootstrap over windows (block 48, 2000 draws), as a description only.

## 5. Diagnosis: why blocks hurt (about 1.5 pages)

Draft text:

> On dev, the Kalman filter loses little under the block mask. The GRU loses much more on the same windows: {{S1.EXCESS_RANGE}} of its block-minus-scatter gap is excess over the filter (3 of 3 seeds, Figure 1). The information is still in the window; the model does not use it.

Then one short paragraph per hypothesis (Table 1 holds the verdicts):

- **H1, stale value at the origin: trigger, not cause.** An 8-step outage that reaches the origin of sensor 0 costs the GRU {{S1.S0_GRU}} MSE and the Kalman filter {{S1.S0_KF}}.
- **H2, lost history: rejected.** The same outage ending 8 or 16 steps before the origin costs every model about 0 (3 of 3 seeds). Gaia's E3 agrees independently: making only the last 4 steps scatter-like closes {{G.E3}} of the block gap.
- **H3, training support: half right.** The fault is in the model, but block or mixed training at the same budget does not teach the GRU to discount old values.
- **H4, cross-sensor failure: holds, wider.** Outages on the 5 other sensors cost the GRU {{S1.OTHERS_GRU}} MSE and the filter {{S1.OTHERS_KF}}. The GRU trusts the held value of every sensor.
- **Mechanism (Figure 2).** Trust in the last sensor-0 value: Kalman filter {{S1.KF_SENS_0}} → {{S1.KF_SENS_9}} from age 0 to 9+, GRU {{S1.GRU_SENS_0}} → {{S1.GRU_SENS_9}}.
- **H5, memory: partly right.** A probe reads "old or not" from the GRU state ({{S1.PR_MX}}) but not "how old" ({{S1.PW}}; the input gives {{S1.PW_IN}}). The largest Jacobian eigenvalue is {{S1.RADIUS}}. A new readout on the frozen state removes at most {{S1.REMOVED_MAX}} of the stale excess.
- **H6, noisy targets: rejected.** Trained on the clean Kalman-filter target, the GRU keeps {{S1.T0_RATIO}} of the stale excess, and its trust at age 9+ stays {{S1.T0_SENS9}}.
- **Generality (one paragraph, Step 1c).** A small transformer: model-failure share {{S1.T1}}, trust at age 9+ {{S1.T2}}, near-uniform attention ({{S1.ATT}} per step). A PyTorch GRU with Adam: trust at age 9+ {{S1.T4}}. Real Beijing PM2.5 data: stale windows carry {{S1.R1}} of the GRU gap; the ridge reference trust falls with age, the GRU trust rises (3 of 3 stations); the cost there is small ({{S1.BJ_STALE_COST}}).

**Gaia's independent exploration (E0 to E5, dev).** One paragraph, or a small table if space allows. Draft:

> Working separately, Gaia reached the same diagnosis with the starter GRU at 600 updates. The block-minus-scatter MSE gap of the age-aware GRU is {{G.E0_GAP}}, and zeroing the age input changes it by at most {{G.E0_AGE}}. An 8-step outage that ends at the origin of sensor 0 costs {{G.E2_S0}} MSE; an early outage on any sensor costs at most {{G.E2_EARLY}}. Making only the last 4 steps scatter-like closes {{G.E3}} of the block gap. A GRU with a 2-step history has a lower block MSE than one with 24 steps in {{G.E4_HITS}} of 3 seeds ({{G.E4}}), so a longer history does not help under blocks. On the {{G.E5_N}} windows per seed whose ages at the origin match under both masks, the gap is {{G.E5_M}} (all windows: {{G.E5_ALL}}); it mostly disappears in {{G.E5_SMALL}} of 3 seeds. Mixed-mask training changes the block MSE by {{G.E5_MIX}}.

Say how it fits: E2 and E3 support H1 and reject H2 with a different design; E5 is the age-matched comparison the course asks for; E0 shows the age input is not used.

Figure 1: gap split into information lost and model failure, per seed (`report.html`, chart "gap").
Figure 2: trust by age, Kalman filter vs GRU (`report.html`, chart "sens").
Table 1: H1 to H6, T1 to T4, R1, R2 with verdict and key number (copy from `summary.html`, sections 2 and 3).

## 6. Methods: three responses (about 1 page)

### 6.1 Decayed fill (Hella)

> Each missing reading is filled with `mean + r(age) · (last − mean)`, where r is the autocorrelation of the same sensor on training readings (lags up to 80) and the mean is the training mean. A fresh value is kept; an old value moves toward the mean as fast as the data forget it. The starter GRU is trained on scatter windows with this fill, with the same initialization, minibatch order and budget as the starter.

Mention: r is estimated from training data only; nothing is learned. Decayed persistence (the same rule with no GRU) is a baseline. It has a lower dev scatter RMSE than the starter GRU in {{S2.DPERS_WINS}} of 3 seeds.

### 6.2 Age-conditional conformal intervals (Hella)

> Split conformal 90% intervals: forecast ± a quantile of the absolute error. One quantile per sensor-0 age bin (0, 1-2, 3+), with the index ceil((n+1)(1−α)) and α = 0.1. Scatter masks rarely make sensor 0 stale, so the calibration windows also get synthetic outages of 4 and 16 steps. The 8-step test blocks are a length the calibration never saw. No training.

### 6.3 Fill-then-forecast (Gaia)

> A filler GRU with 6 outputs reads the starter's 18 features for the window ending at step t and guesses all six sensors at t. It uses the other sensors' readings at t and is causal. It is trained to rebuild readings hidden by artificial masks (16 scatter and 16 block windows per minibatch, 300 updates). The unchanged starter GRU then forecasts from inputs where every missing value is the filler's guess (300 updates). The missing flags and ages stay unchanged. The budget is 300 + 300 = 600 updates; the two models have about twice the parameters of one GRU.

Why this design (one or two sentences): the filler estimates a missing reading from the other sensors at the same step, as BRITS does, but causally. Che et al.'s first criticism of two-stage methods applies (the filler is trained to rebuild readings, not for the forecast). Their second does not: the forecaster still gets the original mask and ages, so it knows which inputs were filled.

Gaia's registered predictions (from her `research/solution/impute.md`). H-F1 and H-F2 were written before any filler was trained, P1 to P3 at the freeze, before any test data was read:

- **H-F1.** On dev block masks, the filler's guesses for hidden readings 4 or more steps old have a lower squared error than forward fill. Falsified if not lower in 2 or more of 3 seeds.
- **H-F2.** On dev block masks, fill-then-forecast has a lower forecast MSE than both the scatter-trained and the mixed-trained age-aware GRU, at the same 600-update budget. Falsifier 1: not below the mixed-trained GRU in 2 of 3 seeds (then the gain comes from exposure to long gaps, not from filling). Falsifier 2: scatter MSE more than 2% above the scatter-trained GRU in 2 of 3 seeds (then it is a trade-off, not a fix).
- **P1.** On test block masks, the pipeline's MSE is below the scatter-trained GRU. Falsified if not in 2 of 3 seeds.
- **P2.** Under the value mask, (a) both forward fill and the filler under-predict hidden readings, and (b) the filler's bias is smaller. Falsified if (a) or (b) fails in 2 of 3 seeds.
- **P3.** (a) Value masks are harder than block masks for both models, and (b) the pipeline's value-mask MSE is below the scatter-trained GRU. Falsified if (a) or (b) fails in 2 of 3 seeds.

### 6.4 Téa's solution

[To be written by Téa: method, budget, registered predictions, dev result, test result. Her code and results are not in this repository.]

### 6.5 Registered predictions

One table with every registered claim and its falsifier, written before the run that tests it (from `research/HYPOTHESES.md` and Gaia's `impute.md`): H7, H7m, C1 to C3 (dev); T7, T7m, TC1, TC2, L1, L2 (test); H-F1, H-F2 (Gaia, dev); P1 to P3 (Gaia, test).

## 7. Results on dev (about 0.75 page)

- **H7 rejected.** Decayed fill removes {{S2.REMOVED}} of the stale excess ({{S2.H7_HITS}} of 3 seeds at 50%). Why: the starter GRU is also above the Kalman filter on fresh windows; that fresh excess is {{S2.FRESH_SHARE}} of the stale excess, and no fill can remove it.
- **H7m holds.** With decayed fill, trust at age 9+ is {{S2.T9_DEC}} (starter GRU {{S2.T9_GRU}}).
- **C1 holds.** One scatter quantile covers stale block windows at {{S2.C1}}.
- **C2 holds.** Per-age-bin quantiles with synthetic outages: stale coverage {{S2.C2}}, overall {{S2.C2_ALL}}. The intervals are {{S2.W_ALL}} wider overall and {{S2.W_STALE}} wider on stale windows.
- **C3 holds.** Synthetic outages with one quantile: stale coverage {{S2.C3}}. The age bins do the work, not the extra data.
- **Gaia, H-F1 supported.** On hidden readings 4+ steps old (dev block), fill MSE of the filler vs forward fill: {{G.F1}}. On 1-step gaps the filler is worse ({{G.F1_AGE1}} times forward fill).
- **Gaia, H-F2 not supported (trade-off).** Block MSE vs the scatter-trained age-aware GRU: {{G.F3_B}}. It is below the mixed-trained GRU in {{G.F3_MIX_HITS}} of 3 seeds, so falsifier 1 does not trigger. Scatter: {{G.F3_S}}, more than 2% worse in {{G.SC_FAIL}} of 3 seeds, so falsifier 2 triggers: by the registered rule this is a trade-off, not a fix.
- **Gaia, where the gain comes from (descriptive).** Block RMSE on windows where sensor 0 is 6 or more steps old ({{G.AGE6_N_DEV}} per seed), scatter-trained GRU → pipeline: {{G.AGE6_DEV}}. The likely cause of the scatter cost is the filler's weak 1-step fills (H-F1 above).

## 8. Final test (about 1.5 pages)

### 8.1 Protocol

> The claim, preprocessing, methods, settings and predictions were frozen before any code read the test partition (tags `freeze-step2` and `freeze-gaia`). Nothing was retrained. All {{S3.N_FROZEN}} frozen model files of Step 2 matched their SHA-256 hashes before and after the run. The starter GRU and persistence reproduce `python starter.py --final` (largest difference {{S3.STARTER_DIFF}}). Each method ran once on the test period with the scatter, block and value masks, so a change from dev can be traced to the period (scatter, block) or to the mask (value).

### 8.2 Results

- **T7 holds.** Under the test block mask decayed fill changes stale-window MSE by {{S3.T7_PER}}. It removes {{S3.REM_TEST}} of the stale excess (dev: {{S3.REM_DEV}}).
- **T7m holds.** Trust at age 9+ with decayed fill: {{S3.T9_DEC}} (starter GRU {{S3.T9_GRU}}, Kalman filter {{S3.T9_KF}}).
- **L1 holds, and the gain changes sign.** Under the value mask decayed fill changes stale-window MSE by {{S3.L1_PER}}. Mechanism: the value mask hides high readings, so forward fill is already too low on stale windows ({{S3.FB_FWD_V}} sensor units). The decay pulls toward the training mean, lower again ({{S3.FB_DEC_V}}). Under the block mask the decay moves the error toward zero ({{S3.FB_FWD_B}} → {{S3.FB_DEC_B}}). This is the MNAR case of Le Morvan et al.
- **TC1 holds.** One scatter quantile covers stale test block windows at {{S3.TC1}}.
- **TC2 holds.** Age-conditional stale block coverage {{S3.TC2_ST}}. Overall coverage is low in seed 941 for every interval ({{S3.ALL_941}}). This is a period effect, not a mask effect: starter GRU scatter RMSE {{S3.R941}}.
- **L2 rejected.** Under the value mask, age-conditional stale coverage is {{S3.L2_V}}; it breaks only in {{S3.L2_HITS}} of 3 seeds. One quantile gives {{S3.V_MARG}}.
- **Gaia, P1 falsified.** Test block MSE of the pipeline vs the scatter-trained GRU: {{G.F4_B}}. In seed 940 the test period has almost no block problem (gap {{G.GAP940}}).
- **Gaia, P2 falsified in part (b).** Under the value mask both fills are biased low (3 of 3), but the filler is less biased in only {{G.P2B_HITS}} of 3 (signed error over all sensors, forward fill vs filler: {{G.BIAS}}). Its fill MSE is still lower than forward fill's in 3 of 3.
- **Gaia, P3 falsified in part (a).** Value masks are harder than blocks in only {{G.P3A_HITS}} of 3. The pipeline beats the GRU under the value mask in {{G.P3B_HITS}} of 3: {{G.F4_V}}.

- **Gaia, descriptive (not registered).** On scattered test gaps the pipeline changes MSE by {{G.F4_S}}. The filler's fill MSE is lower than forward fill's in 3 of 3 seeds (filler vs forward fill: block {{G.FILL_B}}; value {{G.FILL_V}}). The forecast gain stays on old windows: test block RMSE where sensor 0 is 6+ steps old ({{G.AGE6_N_TB}} windows per seed), GRU → pipeline: {{G.AGE6_TB}}; value mask: {{G.AGE6_TV}}. On fresh windows (age 0, test block) it loses some accuracy: {{G.AGE0_TB}}.

Draft text for Gaia's conclusion:

> The filler replicates on test: its fills beat forward fill under block and value masks in all three seeds. The forecast gain is concentrated on windows where sensor 0 is old. At a matched budget this does not become a reliable gain over all windows, because old windows are a minority, the forecaster loses some accuracy on fresh windows, and on test seed 940 has almost no block problem. All three registered test predictions were falsified.

### 8.3 Team comparison on the same test windows

> Gaia's saved test errors pair with ours window by window (largest relative difference of the shared baseline {{S3.PAIR_DIFF}}). Against the age-aware starter GRU, on stale windows:
> - block mask: decayed fill {{S3.TM_DEC_B}}; fill-then-forecast {{S3.TM_PIPE_B}};
> - value mask: decayed fill {{S3.TM_DEC_V}}; fill-then-forecast {{S3.TM_PIPE_V}}.
> On all scatter windows: fill-then-forecast {{S3.TM_PIPE_S}}; decayed fill {{S3.TM_DEC_S}}.
> The filler reads the other sensors at the same step, so it can see that a hidden value is high. The decayed fill uses only the sensor's own past and cannot.

### 8.4 Gaia's budget check after the freeze (dev only)

> To check whether the scatter cost comes from the forecaster's half budget, Gaia doubled every budget on dev after the freeze (600 + 600 updates for the pipeline, 1,200 for the single GRU). This is exploration and does not change the frozen method. The pipeline's change in scatter MSE goes {{G.F5_S}} (600 → 1,200 updates), and in block MSE {{G.F5_B}}. On scattered gaps the single GRU gains more from the extra training than the pipeline does (3 of 3 seeds), so the half budget does not explain the scatter cost; the filler's weak 1-step fills remain the likelier cause.

Figure 3: decayed fill, change in stale MSE on dev block, test block and test value (`final.html`, chart "change").
Figure 4: signed error of the held value, forward vs decayed fill, block vs value (`final.html`, chart "fillerr").
Figure 5: stale coverage by interval type, test block and value (`final.html`, chart "cover").
Figure 6: team comparison on stale windows (`final.html`, chart "team_stale").
Figure 7: fill-then-forecast against the scatter-trained GRU, change in MSE on dev and test, per seed with bootstrap intervals (`summary.html`, chart "gaia"). Alternative from Gaia's branch: `research/results/figures/f4_age_block_use.pdf` and `f4_age_value.pdf` (RMSE by sensor-0 age on test) or `f3_age.pdf` (dev). Her figures are git-ignored, so rebuild them with `python -m research.solution.plots`. They use another style (ggplot, Dark2); pick one style for the whole paper.
Figure 8 (optional): Gaia's E3 mask swap (`research/results/figures/e3_mask_swap.pdf`, rebuild with `python -m research.run_experiments --plots-only`).
Table 2: test verdicts T7 to L2 and P1 to P3 (`summary.html`, sections 5 and 7).
Table 3 (appendix if space is short): per-seed test RMSE of every arm under the three masks (`final.html`, per-seed tables).

## 9. Where the conclusions stop applying (about 0.5 page)

Must list:

1. **Gaps that depend on the value.** Decayed fill assumes a gap says nothing about the value. Under the value mask it hurts in 3 of 3 seeds. A fill that reads other sensors does better there.
2. **A new period.** Coverage needs calibration errors that look like test errors; seed 941 is low overall for every interval on test.
3. **Error that does not depend on age.** Part of the stale excess is also on fresh windows; a fill cannot remove it (H7).
4. **Small evidence base.** 3 data seeds and one synthetic generator. The stale test windows of a seed come from only {{S3.OUT_B}} distinct block outages. The fix was not tested on the real data.
5. **The reference.** The Kalman filter is a lower bound only when gaps are random.
6. **Scale.** Only small models (8-unit GRU, one 32-unit check, a small transformer) at the course budget. More training starts to bend the trust curve (48 epochs) but keeps {{S1.E48_RATIO}} of the excess.
7. **Fill-then-forecast (Gaia).** Two models with about twice the parameters of one GRU. The filler is not trained for the forecast, is worse than forward fill on 1-step gaps ({{G.F1_AGE1}} times its error), and never saw value-dependent gaps in training. Its gain is on old windows, which are a minority, and all three of its registered test predictions were falsified.
8. **After the fact.** The test cannot be run again. A fill that combines the age discount with the other sensors would need a new test set.

## 10. Conclusion (about 0.25 page)

> Block outages hurt a small forecaster mostly through model failure: it trusts a held value as if it were fresh. Putting the age discount into the input fixes part of this on a later period with random outages, and age-conditional intervals show when to trust the forecast. Both rest on the assumption that a gap says nothing about the value. When high values are more likely to be missing, the discount points the wrong way, and only a fill that reads the other sensors helps.

## 11. Reproducibility and the code zip

Say in the paper (one paragraph) and include in the zip:

- Python 3 and NumPy (PyTorch on CPU only for E8, E9). `pip install -r requirements.txt`.
- `python check_data.py` and `python research/test_research.py` (includes a test that research code never reads the test partition).
- One script per experiment (`research/e0_*.py` to `research/e11_*.py`), one JSON per script in `results/`. The report pages are built from these files.
- `final/final_step2.py` is the only code that reads the test arrays. It ran once; `final/frozen_models.sha256` holds the model hashes. `python final/final_step2.py --dry` runs the same code on dev.
- Gaia's code is on branch `step1_gaia` (`research/solution/`, frozen at tag `freeze-gaia`). It must be pushed and added to the zip. Her commands, from her repository root: `python -m research.run_experiments` (E0 to E5), `python -m research.solution.f1_filler`, `f2_forecaster`, `f3_evaluate`, `final` (the single test run, done once), `f5_budget`. Her outputs go to `research/results/`, which is git-ignored, so add the JSON files to the zip.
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
