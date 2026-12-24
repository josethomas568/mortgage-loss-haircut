# Mortgage loss and collateral haircut model
Read PLAN.md first. No real data has been used yet; results_synthetic only tests the code.
    pip install duckdb pandas scikit-learn scipy statsmodels pytest
    python -m pytest -q
    python -m mlh.synth data_synthetic && python -m mlh.run data_synthetic results_synthetic
    python -m mlh.run data results          # real run: put sample_YYYY.zip files in data/
