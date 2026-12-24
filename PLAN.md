# Model plan (written before the code and before any real result)

**Purpose.** Estimate credit loss and lending value for a pool of fixed-rate mortgages that a member bank could pledge as collateral. Output: PD, prepayment, loss given default, expected loss, present value, and a haircut under stress.

**Data.** Freddie Mac Single-Family Loan-Level Dataset, sample files (50,000 loans per full vintage year), July 2026 layout. Optional: FHFA state house price index (CSV: state,period,hpi).

**Population.** First-lien, fixed-rate, 1-4 units, UPB > 0. Excluded: HARP loans (refinances of old loans with no DTI), ARM and interest-only loans. Every exclusion is counted.

| Item | Definition |
|---|---|
| Default (D90) | First month with delinquency status >= 03 or RA, or a credit disposition (zero balance code 02, 03, 09) with no earlier 03. Absorbing. |
| Prepayment | Zero balance code 01 before default |
| Censored | Codes 15, 16, 96 before default; end of data |
| Liquidation | After D90: code 02, 03, 09 or 15 within 36 months |
| Severity | Actual Loss / Zero Balance Removal UPB (official sign: loss positive) |
| LGD on D90 | P(liquidation given D90) x severity. Cures lose nothing. |

**Models.** Two monthly logistic hazards (default, prepayment) on loan-month rows; the features are known at month t and the event is in t+1. All events are kept and non-events are sampled with weights. 12-month PD and lifetime curves come from the same hazards. Liquidation: logistic. Severity: fractional logit.

**Features.** Age, FICO, current LTV (AVM value if disclosed; else HPI-indexed; else original value), DTI, units, occupancy, purpose, channel, term, balance, rate incentive (note rate minus the average new-loan rate, computed from the dataset). State is not used in version 1.

**Split.** Train: event months up to 2016-12. Test: December snapshots from 2016 with 12-month outcomes. Main test: **vintages 2017 and later**, never seen in training. The 2020 outcome year is reported apart, because COVID forbearance changed what "90 days late" means.

**Benchmarks.** (1) Lookup table FICO x LTV x age. (2) Gradient boosting. The logistic model stays champion unless boosting gains more than 0.02 AUC and is as well calibrated.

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
