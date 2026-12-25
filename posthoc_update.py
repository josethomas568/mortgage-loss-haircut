"""NOT PLANNED. Written after the final test of docs/IMPROVEMENT_PLAN.md; it does not change its result.

    python posthoc_update.py DB OUT

1. Is January to June lower than a full year? Both models, the same six-month score on the development years.
2. Range of observed / expected in the final test from chance alone.
3. The haircut with the updated default model.
"""
import json
import pathlib
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import chi2

from mlh import haircut, models, run, update, valuation


def main(db, out):
    out, cfg, con = pathlib.Path(out), run.config(), duckdb.connect(db, read_only=True)
    T = update.Trainer(con)
    pf, rows = update.prepay_factor(T), []
    dates = con.execute("SELECT loan_id, d_date FROM lgd_rows").df()
    for y in update.YEARS:
        date = f"{y}-12-01"
        d = con.execute("SELECT * FROM snap_rows WHERE period=CAST(? AS DATE) ORDER BY loan_id", [date]).df()
        d = d[d.complete | (d.d12 + d.p12 > 0)].merge(dates, on="loan_id", how="left")
        half = (pd.to_datetime(d.d_date) <= pd.Timestamp(date) + pd.DateOffset(months=6)).to_numpy() & (d.d12.to_numpy() == 1)
        M = {k: T.candidate(k, date) for k in "AE"}
        p6, p12 = update.forecast(d, M, T.prepay, pf, 6), update.forecast(d, M, T.prepay, pf, 12)
        rows.append({"year": y + 1, **{f"{k}_first_half": half.sum() / p6[k].sum() for k in "AE"}, **{f"{k}_year": d.d12.sum() / p12[k].sum() for k in "AE"}})
    t = pd.DataFrame(rows)
    f = json.loads((out / "final_test_full_fit.json").read_text())["scores"]
    r = {"half_year_against_year": rows, "median_first_half_over_year": {k: float((t[f"{k}_first_half"] / t[f"{k}_year"]).median()) for k in "AE"}}
    r["final_oe_95pct_range"] = {k: [float(chi2.ppf(.025, 2 * v["defaults"]) / 2 / v["predicted"]), float(chi2.ppf(.975, 2 * v["defaults"] + 2) / 2 / v["predicted"])] for k, v in f.items()}
    lgdm = models.LGD().fit(models.lgd_rows(con, cfg), cfg["train_end"], cfg["liq_window"])
    pool = con.execute(f"SELECT * FROM pool_rows WHERE period=(SELECT max(period) FROM pool_rows) ORDER BY hash(loan_id) LIMIT {cfg['pool_size']}").df()
    r["haircut"] = {}
    for k in "AE":
        m, fac = T.candidate(k, "2025-12-01")
        v = {s: valuation.value(pool, m, T.prepay, lgdm, cfg, x, (fac, pf)) for s, x in cfg["scenarios"].items()}
        r["haircut"][k] = {s: {"haircut": float(haircut.haircut(a.pv, a.upb, cfg["sale_cost"])), "lifetime_loss_pct": float(100 * a.el.sum() / a.upb.sum())} for s, a in v.items()}
    (out / "posthoc_update.json").write_text(json.dumps(r, indent=1, default=float))
    print(t.round(2).to_string()); print(json.dumps({k: v for k, v in r.items() if k != "half_year_against_year"}, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
