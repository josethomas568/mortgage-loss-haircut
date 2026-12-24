"""python -m mlh.run DATA_FOLDER OUT_FOLDER [hpi.csv]"""
import json, pathlib, sys
from . import checks, haircut, load, models, validate, valuation, report
def main(folder, out, hpi=None, cfg=None):
    cfg = cfg or json.load(open(pathlib.Path(__file__).parent.parent/"config"/"default.json")); out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    con = load.build(folder, hpi_csv=hpi); chk = checks.run(con); exc = checks.exclusions(con); synthetic = bool(con.execute("SELECT synthetic FROM meta").fetchone()[0])
    tr = models.training_rows(con, cfg); md, mp = models.fit_hazards(tr); lg = models.lgd_rows(con, cfg); lgdm = models.LGD().fit(lg, cfg["train_end"], cfg["liq_window"])
    tab, dec, sev, dropped = validate.run(con, cfg, md, mp, lgdm, lg)
    last = con.execute("SELECT max(period) FROM panel WHERE dqn=0").fetchone()[0]
    pool = con.execute(f"SELECT {models.COLS} FROM panel WHERE period=(SELECT max(period) FROM panel) AND dqn=0 ORDER BY hash(loan_id) LIMIT {cfg['pool_size']}").df()
    vals = {k: valuation.value(pool, md, mp, lgdm, cfg, s) for k, s in cfg["scenarios"].items()}
    ht, hw = haircut.table(vals, cfg)
    small = pool.head(400); ladder = {}
    for nm, grid in (("house price", [(x, 0.) for x in (0., -.1, -.2, -.3)]), ("rate", [(0., x) for x in (0., .01, .02, .03)])):
        ladder[nm] = [1-valuation.value(small, md, mp, lgdm, cfg, s).pv.sum()*(1-cfg["sale_cost"])/small.upb.sum() for s in grid]   # before the floor at 0
    ok = all(b >= a-1e-9 for v in ladder.values() for a, b in zip(v, v[1:]))
    crit = validate.criteria(tab, sev, ok)
    meta = dict(synthetic=synthetic, checks=chk, exclusions=exc, training_rows=len(tr), train_defaults=int(tr.d.sum()), train_prepayments=int(tr.p.sum()), lgd_defaults=lgdm.n_def, lgd_liquidations=lgdm.n_liq,
      recovery_lag=lgdm.lag, dropped_snapshot_loans=dropped, severity=sev, criteria=crit, pool_haircut=hw, pool_date=str(last)[:10], pool_loans=len(pool), stress_ladder=ladder)
    tab.to_csv(out/"validation.csv", index=False); dec.to_csv(out/"calibration.csv", index=False); ht.to_csv(out/"haircut.csv", index=False); md.coefs().to_csv(out/"coef_default.csv"); mp.coefs().to_csv(out/"coef_prepay.csv")
    json.dump(meta, open(out/"run.json", "w"), indent=1, default=float); (out/"MODEL_DOCUMENT.md").write_text(report.write(meta, tab, dec, ht, cfg)); return meta, tab, ht
if __name__ == "__main__":
    m, t, h = main(*sys.argv[1:]); print(t.round(3).to_string(), "\n", h.round(4).to_string()); print(json.dumps({k: m[k] for k in ("synthetic","criteria","pool_haircut","severity","stress_ladder")}, indent=1, default=float))
