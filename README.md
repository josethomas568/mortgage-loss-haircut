# Mortgage loss and collateral haircut model

What is a pool of fixed-rate mortgages worth, how much can it lose, and what haircut should a lender take under stress?

**Started:** December 23, 2026. **Finished:** December 24, 2026. **Data:** Freddie Mac Single-Family Loan-Level Dataset, sample files, vintages 2000 to 2026 (1.24 million loans after exclusions, payments to June 2026), and the FHFA state house price index.

**Corrected on December 24, 2026 (version 3).** The first published version stopped fitting its logistic models too early. All results below use the corrected fit. The pass marks give the same answers. [What changed](#correction-of-december-24-2026).

**Read first:** [PLAN.md](PLAN.md), with the pass marks that were fixed before the data, and the log of every change. The generated [model document](results/MODEL_DOCUMENT.md) has all checks.

## Result: four of five pass marks

| Pass mark, on loans from 2017 and later, without 2020 outcomes | Result | |
|---|---|---|
| 1. AUC of 12-month default at least 0.70 and above the lookup table | 0.759 against 0.733 | Pass |
| 2. Observed / expected defaults 0.75 to 1.33 | 1.29 | Pass |
| 3. Observed / expected prepayments 0.75 to 1.33 | 0.93 | Pass |
| 4. Loss severity: mean error within 5 points, and better than the training mean | -65.4 (see below) | **Fail** |
| 5. Haircut does not fall when a stress gets larger | | Pass |

Gradient boosting did not win (AUC 0.735), so the logistic model stays.

**Why number 4 failed.** Severity is loss divided by the final balance. Two loans have a final balance of $0.01 and $0.19, so their severity is 657,341 and 142,990, and they control the averages. The rule was fixed before the data, so the result stays a fail. *Not planned:* without the 8 test loans below $1,000, the mean error is 3.6 points and the absolute error is 0.325 against 0.376 for the training mean, which would pass.

## The model is right on average, not in every year

![Observed over expected events by year](figures/1_calibration_by_year.png)

- **Predicted defaults are too low in recent years.** Over all vintages, observed / expected is 1.93, 1.96 and 1.59 for 2023, 2024 and 2025. Most earlier years are below 1, so the average passes.
- **Prepayments move between 0.59 and 2.14.** The average of 0.93 hides this. One likely reason is that the model holds the market rate flat for 12 months, so it misses years when rates moved. That does not explain 2023 and 2024.
- **2020:** defaults were 8.1 times the expected number, because loans in COVID forbearance count as late. The plan reports this year apart.

A lender would need to update the default model before use. The next section tests how.

## Can the default model be improved?

[Plan, written before any candidate was fitted](docs/IMPROVEMENT_PLAN.md). Seven candidates forecast each year with only the data known at the time. The average miss is how far observed defaults are from expected defaults, over 8 years.

| Candidate | Average miss | Average AUC |
|---|---|---|
| **Refit every year on the last 60 months (chosen)** | **17%** | **0.761** |
| Refit every year on all data | 19% | 0.754 |
| Version 2, recalibrated every year | 24% | 0.759 |
| Refit every year on all data, with unemployment | 30% | 0.753 |
| Version 2 | 41% | 0.759 |
| Version 2 with a limited rate incentive | 43% | 0.760 |
| Version 2 with unemployment | 52% | 0.760 |

![Observed over expected defaults by year, old and updated model](figures/3_yearly_update.png)

- **Unemployment made the forecasts worse.** It was low in 2023 and 2024, when defaults were above the forecast. Only the national rate was tested.
- **New data helps most.** The link between borrower features and default changed, and an old model does not see that.
- The choice between the first two rows is close. The refit on all data is simpler, but it is just below the AUC limit of the plan (0.7539; the limit is 0.7542).

**Final test on unseen data: not passed.** This is the official result. It was run one time, before the correction. For 312,439 loans and January to June 2026:

| | Version 2 | Updated model |
|---|---|---|
| Observed / expected defaults (466 observed) | 1.13 | 0.85 |
| AUC | 0.766 | 0.778 |

The updated model is inside the pass range and ranks loans better, but the plan also required it to be closer to 1 than version 2, and it is slightly further away (17% against 13%). So the yearly update is promising, not proven. *Not planned:* in the 8 earlier years, the first half-year was typically 5% (version 2) to 11% (updated model) lower against the forecast than the full year, so a six-month test may favor the model that predicts less. Full-year 2026 data would settle it.

*Not planned:* with the corrected fit, the same test gives 1.22 for version 2 and 0.84 for the updated model, which would pass. The correction came after the data was seen, so this does not count as a pass.

*Not planned:* with the updated default model, the haircut stays the same: 9.8% without stress and 27.5% with both stresses.

## Haircut

![Haircut by scenario](figures/2_haircut.png)

| Scenario | Price (per 100 of balance) | Lifetime loss | Haircut |
|---|---|---|---|
| No stress | 92.1 | 0.16% | 9.8% |
| House prices -25% | 91.5 | 0.70% | 10.4% |
| Rates +3 points | 74.8 | 0.17% | 26.7% |
| **Both** | **74.0** | **0.68%** | **27.5%** (27.1% to 27.9%) |

- **There is a haircut without stress**, because the average loan in the pool pays 5.0% and the market rate is 6.3%.
- **Rates matter most.** The average loan is only 50% of the home's value, so losses are small. *Not planned:* with eight times the defaults, the haircut without stress goes from 9.8% to 10.9%, and the haircut with both stresses stays at 27.5%.
- The interval covers only the choice of loans. It does not include model error.

## Correction of December 24, 2026
scikit-learn divides the loss by the sum of the weights. Defaults are rare here and the weights are large, so its default tolerance was met long before the best answer. A separate check with other code found this. The models are now solved by Newton steps to full convergence, and a test covers it.

| | First published | Corrected |
|---|---|---|
| AUC, main test | 0.750 | 0.759 |
| Observed / expected defaults | 1.21 | 1.29 |
| Observed / expected prepayments | 0.97 | 0.93 |
| Haircut without stress | 10.2% | 9.8% |
| Haircut with both stresses | 28.7% | 27.5% |
| Pass marks | 4 of 5 | 4 of 5 |

The old results are in the history (commit a9c87af). No data, feature, definition or pass mark changed.

## Method in short

- **Default and prepayment:** monthly logistic hazards on loan-months, with weights for sampled non-events.
- **Loans that are current today:** hazards are corrected by months since the loan was current. In months 1 and 2 the factor is near zero, because a current loan cannot be 90 days late yet.
- **Current loan-to-value:** original value moved with the state index of one quarter earlier. The median absolute gap to Freddie Mac's own estimate is 2.7 points.
- **Loss given default:** probability of liquidation within 36 months, times severity.
- **Value:** loan cash flows with prepayment, default and delayed recovery, discounted at the market mortgage rate.

## Limits

- 24% of liquidations came after the 36-month window and count as no loss, so losses are too low.
- The sample has only loans that Freddie Mac bought. Loans in the territories have no house price index.
- In the rate stress, the model gives fewer defaults, because the note rate falls below the market. That is a pattern in past data, not a proof for a shock of this size.
- The scenarios are illustrations, not a regulator's.

## Run
    pip install -r requirements.txt
    python -m pytest -q
    python -m mlh.synth data_synthetic && python -m mlh.run data_synthetic results_synthetic data_synthetic/hpi.csv   # code test
    python -m mlh.run data results data/hpi_at_state.csv                                                              # real run, about 6 minutes

    python -m mlh.update build data data/hpi_at_state.csv update.duckdb                                               # then: develop, final, recheck

Put the data in `data/`; it is never committed:
1. Freddie Mac **sample** files `sample_YYYY.zip`, 2000 to the latest year: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset (registration and terms). The terms do not allow anyone to redistribute the data, so this repository has only aggregate results.
2. (included) U.S. unemployment rate, BLS, from FRED series UNRATE, read on December 24, 2026: `reference/unemployment_us.csv`. These are today's revised values, not the first published ones.
3. FHFA all-transactions state index, CSV: https://www.fhfa.gov/data/hpi/datasets

Educational project, not a valuation or lending advice.
