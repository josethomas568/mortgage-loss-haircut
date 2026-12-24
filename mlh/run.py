"""python -m mlh.run DATA_FOLDER OUT_FOLDER [HPI_CSV]"""
import json
import pathlib
import sys

from . import checks, haircut, load, models, report, validate, valuation


def config():
    return json.load(open(pathlib.Path(__file__).parent.parent / "config" / "default.json"))


def main(folder, out, hpi=None, cfg=None, db=":memory:"):
    cfg = cfg or config()
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    con, tally, synthetic = load.build(folder, cfg, hpi, db)
    con.execute("SET memory_limit='600MB'")     # leave room for the model matrices
    chk, exc = tally.finish(con), checks.exclusions(con)
    tr = models.training_rows(con)
    md, mp = models.fit_hazards(tr)
    fac = models.current_factors(tr, md, mp) if cfg["current_factors"] else None
    lg = models.lgd_rows(con, cfg)
    lgdm = models.LGD().fit(lg, cfg["train_end"], cfg["liq_window"])
    tab, dec, sev, info = validate.run(con, cfg, md, mp, lgdm, lg, fac)
    pool = con.execute(f"""SELECT * FROM pool_rows WHERE period=(SELECT max(period) FROM pool_rows) ORDER BY hash(loan_id) LIMIT {cfg['pool_size']}""").df()
    price = lambda d, s: valuation.value(d, md, mp, lgdm, cfg, s, fac)
    vals = {k: price(pool, s) for k, s in cfg["scenarios"].items()}
    ht, hw = haircut.table(vals, cfg)
    small, ladder = pool.head(400), {}
    for nm, grid in (("house price", [(x, 0.) for x in (0., -.1, -.2, -.3)]), ("rate", [(0., x) for x in (0., .01, .02, .03)])):
        ladder[nm] = [1 - price(small, s).pv.sum() * (1 - cfg["sale_cost"]) / small.upb.sum() for s in grid]   # before the floor at 0
    ok = all(b >= a - 1e-9 for v in ladder.values() for a, b in zip(v, v[1:]))
    crit = validate.criteria(tab, sev, ok)
    liq = lg[lg.liq_date.notna()]
    meta = dict(synthetic=synthetic, house_prices=bool(hpi), checks=chk, exclusions=exc, training_rows=len(tr), train_defaults=int(tr.d.sum()), train_prepayments=int(tr.p.sum()),
                current_factor_default=None if fac is None else list(fac[0]), current_factor_prepay=None if fac is None else list(fac[1]),
                lgd_defaults=lgdm.n_def, lgd_liquidations=lgdm.n_liq, recovery_lag=lgdm.lag,
                liquidations_after_window=float((liq.lag > cfg["liq_window"]).mean()) if len(liq) else None,
                dropped_snapshot_loans=info["dropped"], benchmark_rows=info["benchmark_rows"], ltv_check=info["ltv_check"], champion=info["champion"], severity=sev, criteria=crit,
                pool_haircut=hw, pool_date=str(pool.period.max())[:10], pool_loans=len(pool), stress_ladder=ladder)
    tab.to_csv(out / "validation.csv", index=False)
    dec.to_csv(out / "calibration.csv", index=False)
    ht.to_csv(out / "haircut.csv", index=False)
    md.coefs().to_csv(out / "coef_default.csv")
    mp.coefs().to_csv(out / "coef_prepay.csv")
    json.dump(meta, open(out / "run.json", "w"), indent=1, default=float)
    (out / "MODEL_DOCUMENT.md").write_text(report.write(meta, tab, dec, ht, cfg))
    return meta, tab, ht


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    m, t, h = main(*sys.argv[1:])
    print(t.round(3).to_string(), "\n", h.round(4).to_string())
    print(json.dumps({k: m[k] for k in ("synthetic", "criteria", "champion", "ltv_check", "pool_haircut", "severity")}, indent=1, default=float))
