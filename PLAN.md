# Model plan (written before the code and before any real result)

**Purpose.** Estimate credit loss and lending value for a pool of fixed-rate mortgages that a member bank could pledge as collateral. Output: PD, prepayment, loss given default, expected loss, present value, and a haircut under stress.

**Data.** Freddie Mac Single-Family Loan-Level Dataset, sample files (50,000 loans per full vintage year, plus the partial latest year), July 2026 layout, vintages 2000 to the latest file. FHFA all-transactions state house price index, quarterly (required).

**Population.** First-lien, fixed-rate, 1-4 units, UPB > 0. Excluded: HARP loans (refinances of old loans with no DTI), ARM and interest-only loans. Every exclusion is counted.

| Item | Definition |
|---|---|
| Default (D90) | First month with delinquency status >= 03 or RA, or a credit disposition (zero balance code 02, 03, 09) with no earlier 03. Absorbing. |
| Prepayment | Zero balance code 01 before default |
| Censored | Codes 15, 16, 96 before default; end of data |
| Liquidation | After D90: code 02, 03, 09 or 15 within 36 months |
| Severity | Actual Loss / Zero Balance Removal UPB (official sign: loss positive) |
| LGD on D90 | P(liquidation given D90) x severity. Cures lose nothing. |

**Models.** Two monthly logistic hazards (default, prepayment) on loan-month rows; the features are known at month t and the event is in t+1. All events are kept and non-events are sampled with weights (3%). 12-month PD and lifetime curves come from the same hazards. **Factors for current loans:** the hazards are fitted on all loans not yet 90 days late. For a loan that is current today, months 1 to 24 are multiplied by observed / expected events by months since the loan was current, from training rows only, with a prior of 20 events toward 1. Liquidation: logistic. Severity: fractional logit.

**Features.** Age, FICO, current LTV (amortized balance over the original value, indexed with the state house price index of one quarter earlier), DTI, units, occupancy, purpose, channel, term, balance, rate incentive (note rate minus the average new-loan rate, computed from the dataset). State is not used in version 1.

**Split.** Train: event months up to 2016-12. Test: December snapshots from 2016 with 12-month outcomes. Main test: **vintages 2017 and later**, never seen in training. The 2020 outcome year is reported apart, because COVID forbearance changed what "90 days late" means.

**Benchmarks.** (1) Lookup table FICO x LTV x age. (2) Gradient boosting. Both are fitted on 12-month default outcomes of current loans at the December snapshots of 2000 to 2015 (a 20% sample of loans), so every outcome ends inside the training period. The logistic model stays champion unless boosting gains more than 0.02 AUC and its observed / expected defaults are at least as close to 1. The cash flows use the logistic hazards in both cases.

**Valuation.** Loan cash flows: scheduled payment less servicing, prepayments, and recoveries after a lag. Discount at the market mortgage rate plus a spread.

**Haircut.** `1 - stressed PV x (1 - sale cost) / UPB`, floor 0. Scenarios: house prices -25% over 24 months; rates +300 bp; both. The pool haircut is the worst scenario, with a bootstrap interval.

**Success criteria, fixed now.** On vintages 2017+, without the 2020 outcome year:
1. AUC of 12-month PD >= 0.70 and better than the lookup table.
2. Observed / expected defaults between 0.75 and 1.33.
3. Observed / expected prepayments between 0.75 and 1.33.
4. Severity mean error within 5 points, and lower absolute error than the training mean.
5. Haircut does not fall when a stress gets larger.

A failed criterion is reported as failed. The criteria do not change after real data is seen.

**Different from the Lending Club scorecard.** That project is an application score for unsecured 12-month default. This one adds secured loans, current LTV, competing prepayment, lifetime hazards, loss severity, discounted cash flow, and a collateral haircut.

**Limits known now.** The sample has only loans that Freddie Mac bought. The lifetime hazard does not use the current 30 or 60-day status, so pledged loans must be current. House price and rate scenarios are illustrative, not a regulator's.

**Limits added in the review.** Defaults that liquidate after 36 months count as no loss; the share is reported. Codes 16 and 96 after a default count as no loss, because the dataset gives no loss for them. The training rows include loans that later cured from 30 or 60 days late.

## Change log

Version 2, December 23, 2026. **No real data had been downloaded or seen.** The five success criteria did not change.

1. *Benchmarks.* Version 1 did not say how they are fitted. It is now written above, and the champion rule is in the code.
2. *Current LTV has one definition.* Version 1 used Freddie Mac's own estimate when it was available. That field starts in April 2017, after the training period, so the model would train on one measure and be tested on another. It is now only an outside check of the indexed value. The house price file is required.
3. *Factors for current loans.* The hazards include loans that are already 30 or 60 days late, but the test and the pool have only current loans. Without the factors, defaults of current loans are overstated.
4. *Latest vintages.* The market rate comes from new loans. If the newest vintage files are missing, the pool is valued with an old rate. The run now stops when that rate is more than three months old at the pool date.
5. *Loss sign.* The run now stops if the losses do not have the official sign (losses positive, sale proceeds negative) or if more than 5% differ from the sum of their parts.
6. *Gaps.* An event now counts in the next reported month. In version 1, a missing month lost the event.
7. *Memory.* Files are read one vintage at a time.

Version 2.1, December 23, 2026, after the real files arrived and before any model was fitted. The first real run stopped while reading the 2005 file. The source files were correct; the computer's disk was full, and a temporary file was saved with empty blocks. The run moved to another machine. As a guard, each file now has its own temporary name, the database file cache is off, and the run stops if the number of rows loaded is not the number of lines in the file. No definition or criterion changed.

Version 2.2, December 23, 2026, **after the first real results**. No model, setting or criterion changed. `posthoc.py` was added: severity without near-zero final balances, and the haircut with more defaults. Both are marked "not planned". Criterion 4 stays a fail.

Version 3, December 24, 2026, **after all results**. The logistic models stopped fitting too early: scikit-learn divides the loss by the sum of the weights, so its default tolerance was too loose. `solve_logit` in `mlh/models.py` now fits to full convergence, also for the yearly recalibration. No data, feature, definition or criterion changed. Four of five criteria pass, as before. All numbers were made again; the README compares old and new.
