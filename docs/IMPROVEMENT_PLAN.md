# Improvement plan: defaults in recent years

Written December 24, 2026, before any of the candidates below was fitted.

**Problem.** Version 2 is trained on events to December 2016 and never updated. Over all vintages, observed / expected defaults were 1.93, 1.96 and 1.49 for 2023, 2024 and 2025.

**What a first look showed** (development years only). The miss is in almost every group by rate incentive, LTV and vintage, so one wrong variable does not explain it. It is largest for low credit scores (3.2 below 660, 1.3 above 780, for 2023). U.S. unemployment was low in these years, so it should not be expected to explain more defaults.

**This is not a fresh test.** The years to 2025 have been seen. They are used to develop and choose. One period has not been seen: the outcomes of January to June 2026.

## Candidates
Each forecast uses only data known at its December snapshot. Loan-months from March 2020 to March 2021 are left out of every refit and recalibration, because COVID forbearance changed what "late" means.

| | Candidate |
|---|---|
| A | Version 2, no change |
| B | A plus the U.S. unemployment rate (one month old) and its 12-month change, trained to 2016. Held flat in the forecast. |
| C | A with the rate incentive limited to the training range (-2 to +3 points) |
| D | Refit every December on all data so far |
| E | Refit every December on the last 60 months |
| F | A, recalibrated every December: intercept and slope of the logit, fitted on the last 24 months |
| G | D plus the two unemployment variables |

## Choice
December snapshots of 2016 to 2024, without 2019 (2020 outcomes). Score: mean over the 8 years of |log(observed / expected)|. The lowest score wins if its mean yearly AUC is not more than 0.005 below version 2. Within 0.02 of the best score, the simpler candidate wins, in the order A, C, F, D, E, B, G.

## Final test, one time
Loans that are current in December 2025, default in January to June 2026. The chosen candidate passes if:
1. observed / expected is between 0.75 and 1.33,
2. it is closer to 1 (in logs) than version 2,
3. AUC is at least 0.70.

The result is reported in each case. The five original criteria and their results do not change.

## Outcome, December 24, 2026
Candidate E was chosen by the rule (score 0.126, against 0.365 for version 2). The final test was run one time: criteria 1 and 3 passed, criterion 2 failed, so the result is **not passed**. `posthoc_update.py` was written after that and is marked "not planned".

## Correction, later on December 24, 2026
The fitting step was corrected (version 3 of PLAN.md). The candidates were run again: the rule still chooses E (score 0.155, against 0.344 for version 2). The official final test is still **not passed**. `final_test_full_fit.json` has the same scores with the corrected fit and is marked "not planned".
