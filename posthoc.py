"""NOT PLANNED. Written after the first real results. It changes no model, criterion or official result.

    python posthoc.py DATABASE RESULTS_FOLDER

1. Severity error without liquidations whose final balance is below $1,000 (loss / balance has no meaning there).
2. How far observed / expected moves between years, and what the haircut is if defaults or losses are higher.
"""
import json
import pathlib
import sys

import duckdb
import pandas as pd

from mlh import haircut, models, run, valuation

FLOOR = 1000


class Scaled:
    """A hazard multiplied by a constant."""
    def __init__(self, m, k):
        self.m, self.k = m, k

    def predict(self, x):
        return (self.m.predict(x) * self.k).clip(0, 1)


def main(db, out):
    out, cfg = pathlib.Path(out), run.config()
    con = duckdb.connect(db, read_only=True)
    tr = models.training_rows(con)
    md, mp = models.fit_hazards(tr)
    fac = models.current_factors(tr, md, mp)
    lg = models.lgd_rows(con, cfg)
    lgdm = models.LGD().fit(lg, cfg["train_end"], cfg["liq_window"])
    known = lg[lg.liq_date.notna() & lg.sev.notna()]
    late = pd.to_datetime(known.liq_date) > pd.Timestamp(cfg["train_end"])
    big = known.zb_upb >= FLOOR
    test, base = known[late & big], known[~late & big].sev.mean()
    pred = lgdm.severity(test)
    e = pred - test.sev
    r = {"severity": {"left_out_test": int((late & ~big).sum()), "left_out_train_mean": int((~late & ~big).sum()), "n": len(test),
         "observed_mean": test.sev.mean(), "predicted_mean": pred.mean(), "mean_error": e.mean(), "mae": e.abs().mean(), "mae_train_mean": (base - test.sev).abs().mean(),
         "observed_dollar_severity": test.actual_loss.sum() / test.zb_upb.sum(), "predicted_dollar_severity": (pred * test.zb_upb).sum() / test.zb_upb.sum()}}
    r["severity"]["would_pass"] = bool(abs(e.mean()) <= .05 and r["severity"]["mae"] < r["severity"]["mae_train_mean"])
    pool = con.execute(f"SELECT * FROM pool_rows WHERE period=(SELECT max(period) FROM pool_rows) ORDER BY hash(loan_id) LIMIT {cfg['pool_size']}").df()
    r["pool"] = {"avg_note_rate": pool.rate.mean(), "market_rate": pool.mkt_rate.mean(), "avg_ltv": pool.cltv.mean()}
    rows = []
    for k in (1., 2., 4., 8.):
        for name in ("base", "combined"):
            v = valuation.value(pool, Scaled(md, k), mp, lgdm, cfg, cfg["scenarios"][name], fac)
            rows.append({"default_multiplier": k, "scenario": name, "lifetime_loss_pct": 100 * v.el.sum() / v.upb.sum(), "haircut": haircut.haircut(v.pv, v.upb, cfg["sale_cost"])})
    r["default_sensitivity"] = rows
    json.dump(r, open(out / "posthoc.json", "w"), indent=1, default=float)
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
