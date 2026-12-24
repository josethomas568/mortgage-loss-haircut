# Mortgage loss and collateral haircut model

What is a pool of fixed-rate mortgages worth, how much can it lose, and what haircut should a lender take under stress?

**Status: tested on synthetic data only. No real data has been used, so there are no results yet.** Read [PLAN.md](PLAN.md) first.

## Run
    pip install -r requirements.txt
    python -m pytest -q
    python -m mlh.synth data_synthetic
    python -m mlh.run data_synthetic results_synthetic data_synthetic/hpi.csv     # tests the code only
    python -m mlh.run data results data/hpi_at_state.csv                          # real run

## Data for the real run (put it in `data/`, which is never committed)
1. Freddie Mac Single-Family Loan-Level Dataset, **sample** files `sample_YYYY.zip`, 2000 to the latest year, including the partial year. Registration and acceptance of the terms are required.
2. FHFA House Price Index, all-transactions, states, not seasonally adjusted, CSV: https://www.fhfa.gov/data/hpi/datasets
