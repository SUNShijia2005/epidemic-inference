# Joint α/β(t) VAE: repetition with three training seeds

## Conclusion

In this new training stage, which starts from shared old weights, the improvement is reproduced reliably: over the three seeds the alpha coverage is 79.44%–79.74% and the beta coverage 83.14%–83.22%. Compared with 61.23%/73.35% for the old version on the same new test set, coverage, RMSE, and interval score all improve. The current default version performs similarly on the new tests, so its weights were not replaced. All three runs still cover clearly too little; another seed does not solve this.

The diagnosis shows slightly lower beta coverage at late times and slightly worse results for outbreaks with a very late peak. Simulations whose true alpha is far from the prior center 0.2 are missed more often, which suggests a closer look at bias and posterior shape. Coverage in groups defined by the true parameters need not equal 90% in each group, and this alone does not show where the approximation error comes from. If the model is changed in the next round, a new independent test set is needed; the intervals must not be adjusted with the true values of this round.

## Scope of the experiment and separation of information

What is repeated is the training stage of the new curved joint posterior. All three runs start from the same frozen old coupled weights; the complete training history was not repeated independently from scratch. The initialization of the new networks, the draws/permutations in training, and the simulated training cases use different random numbers. The architecture, priors, fixed physical parameters, optimizer, learning-rate schedule, and budget stay the same: 160 epochs each, 2048 new case series per epoch, 16 ELBO draws. alpha is the unknown recovery rate, constant within an outbreak; beta is a Brownian path on the log scale; no temperature input.

Each run chooses its weights only by the ELBO on the same 512 validation series. The 2048 new test outbreaks (340001) were generated only after all three sets of weights had been locked and their hashes recorded, and all models are compared on the same outbreaks. The true parameters are used only for the test scores and the diagnosis, not for training, calibration, or model choice. All repetitions are reported; no best seed was picked, the current default model was not replaced, and nothing was trained again because of the test results.

The old model previous and the deployed version current are evaluated again on the same new test set. The three repetitions share one test set and do not count as 6144 independent test outbreaks. The 95% intervals of the coverage below come from a bootstrap over whole outbreaks; for details see metrics.json. The range over the three seeds reflects the variation of these training runs and is not a confidence interval.

## Results on the same new test set

|Model|α 90% coverage|β daily 90% coverage|α RMSE|β RMSE|
|---|---:|---:|---:|---:|
|previous|61.23%|73.35%|0.03786|0.13210|
|current|79.88%|83.12%|0.03439|0.12721|
|seed201|79.59%|83.22%|0.03440|0.12724|
|seed202|79.74%|83.15%|0.03441|0.12721|
|seed203|79.44%|83.14%|0.03432|0.12706|

Range over the three repetitions: α coverage 79.44%–79.74%, β coverage 83.14%–83.22%.

β coverage averaged over the three seeds on days 1–30, 31–60, 61–90, 91–120: 84.76%, 83.35%, 82.57%, 82.00%. This is marginal coverage by day, not simultaneous coverage of the whole path.

## Diagnosis by groups fixed in advance

The thresholds for low/medium/high total case counts come from the validation cases only: [5831.333333333333, 8524.0]. The peak day is the first day with the largest observed count; series with several peaks or a flat shape need care. Groups by true alpha serve only to explain the evaluation and are not features for the encoder. All groupings are descriptive, without correction for multiple testing, and small groups do not support strong conclusions. In groups by true alpha in particular, the Bayesian intervals should not be expected to cover exactly 90% in every group; the grouping shows where estimates shrink and miss, and it must not be used directly to adjust the intervals.

|Grouping|Group|Outbreaks|Mean α coverage over three seeds|Mean β coverage over three seeds|
|---|---|---:|---:|---:|
|case_total|low|644|81.73%|83.22%|
|case_total|middle|727|80.10%|82.35%|
|case_total|high|677|77.01%|84.00%|
|peak_day|1-40|955|79.51%|83.66%|
|peak_day|41-80|818|80.20%|83.35%|
|peak_day|81-120|275|78.06%|80.91%|
|true_alpha_evaluation_only|<0.16|275|35.52%|65.57%|
|true_alpha_evaluation_only|0.16-0.20|761|94.79%|89.73%|
|true_alpha_evaluation_only|0.20-0.24|652|97.29%|91.31%|
|true_alpha_evaluation_only|>=0.24|360|49.07%|67.99%|

For interval widths, the interval score (which penalizes both misses and excessive width), paired bootstrap differences from previous, and misses above/below, see metrics.json and diagnostics.json. Higher coverage alone does not show that a model has improved.

This round only tests how stable the training stage is with shared old weights, fixed priors, and a fixed simulation mechanism; performance on real data and reliability under misspecification are not shown. It still uses the complete 120 days of cases for retrospective smoothing, not online filtering. The default prediction weights remain the original curved version.
