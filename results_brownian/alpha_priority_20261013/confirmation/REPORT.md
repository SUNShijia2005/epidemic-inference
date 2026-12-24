# Independent confirmation of exploratory alpha improvement

The alpha-priority candidate was identified from the preceding exploratory test; it did not win the original validation criterion. No first-stage deployment occurred. Both weights were then frozen, this follow-up protocol recorded, and 4096 fresh cases generated (seed1540001). No further training or candidate search. All alpha/beta priors and observation conditions remain unchanged. This is one additional test batch, not replication across training seeds.

|Model|Alpha RMSE|Alpha r|Alpha coverage90|Beta RMSE|Beta coverage90|
|---|---:|---:|---:|---:|---:|
|current|0.033611|0.575|88.45%|0.124605|88.61%|
|priority|0.033197|0.584|88.87%|0.124780|89.18%|

Predeclared confirmation deployment gate passed: False. Paired intervals: {'alpha': {'rmse_delta': -0.0004140495016041884, 'paired95_ci': [-0.000519326959768832, -0.0003097935366425008]}, 'beta': {'rmse_delta': 0.00017519400754124892, 'paired95_ci': [-2.24271464935203e-05, 0.0003923406085926221]}}.

## Interpretation

Alpha RMSE decreased 1.23%, with paired confidence interval excluding zero; alpha correlation increased 0.575 to 0.584. Beta point RMSE increased 0.14%; its paired upper confidence bound exceeds the prespecified 0.2% relative non-inferiority tolerance, so the confirmation gate failed. This does not establish a statistically significant beta deterioration, but does prevent claiming beta accuracy is preserved within the stated tolerance. Both interval scores improve, but that alone is insufficient for this point-accuracy-focused task. Candidate retained, current default unchanged.

[Alpha comparison figure](alpha_before_after.png). No alpha-prior changes or additional observations.
