# Mortgage loss and collateral haircut model

What is a pool of fixed-rate mortgages worth, how much can it lose, and what haircut should a lender take under stress?

**Started and finished:** December 23, 2026. **Data:** Freddie Mac Single-Family Loan-Level Dataset, sample files, vintages 2000 to 2026 (1.24 million loans after exclusions, payments to June 2026), and the FHFA state house price index.

**Read first:** [PLAN.md](PLAN.md), with the pass marks that were fixed before the data, and the log of every change. The generated [model document](results/MODEL_DOCUMENT.md) has all checks.

## Result: four of five pass marks

| Pass mark, on loans from 2017 and later, without 2020 outcomes | Result | |
|---|---|---|
| 1. AUC of 12-month default at least 0.70 and above the lookup table | 0.750 against 0.733 | Pass |
| 2. Observed / expected defaults 0.75 to 1.33 | 1.21 | Pass |
| 3. Observed / expected prepayments 0.75 to 1.33 | 0.97 | Pass |
| 4. Loss severity: mean error within 5 points, and better than the training mean | -65.4 (see below) | **Fail** |
| 5. Haircut does not fall when a stress gets larger | | Pass |

Gradient boosting did not win (AUC 0.735), so the logistic model stays.

**Why number 4 failed.** Severity is loss divided by the final balance. Two loans have a final balance of $0.01 and $0.19, so their severity is 657,341 and 142,990, and they control the averages. The rule was fixed before the data, so the result stays a fail. *Not planned:* without the 8 test loans below $1,000, the mean error is 3.6 points and the absolute error is 0.325 against 0.376 for the training mean, which would pass.

## The model is right on average, not in every year

![Observed over expected events by year](figures/1_calibration_by_year.png)

- **Predicted defaults are too low in recent years.** Over all vintages, observed / expected is 1.93, 1.96 and 1.49 for 2023, 2024 and 2025. Most earlier years are below 1, so the average passes.
- **Prepayments move between 0.58 and 2.21.** The average of 0.97 hides this. One likely reason is that the model holds the market rate flat for 12 months, so it misses years when rates moved. That does not explain 2023 and 2024.
- **2020:** defaults were 8.1 times the expected number, because loans in COVID forbearance count as late. The plan reports this year apart.

A lender would need to recalibrate defaults before use.

## Haircut

![Haircut by scenario](figures/2_haircut.png)

| Scenario | Price (per 100 of balance) | Lifetime loss | Haircut |
|---|---|---|---|
| No stress | 91.7 | 0.17% | 10.2% |
| House prices -25% | 91.0 | 0.77% | 10.8% |
| Rates +3 points | 73.3 | 0.15% | 28.1% |
| **Both** | **72.7** | **0.64%** | **28.7%** (28.3% to 29.2%) |

- **There is a haircut without stress**, because the average loan in the pool pays 5.0% and the market rate is 6.3%.
- **Rates matter most.** The average loan is only 50% of the home's value, so losses are small. *Not planned:* with eight times the defaults, the haircut without stress goes from 10.2% to 11.4%, and the haircut with both stresses stays at 28.8% or less.
- The interval covers only the choice of loans. It does not include model error.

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

Put the data in `data/`; it is never committed:
1. Freddie Mac **sample** files `sample_YYYY.zip`, 2000 to the latest year: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset (registration and terms). The terms do not allow anyone to redistribute the data, so this repository has only aggregate results.
2. FHFA all-transactions state index, CSV: https://www.fhfa.gov/data/hpi/datasets

Educational project, not a valuation or lending advice.
