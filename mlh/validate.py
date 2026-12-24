"""12-month outcomes at December snapshots, benchmarks, and the five success criteria of PLAN.md."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from .models import features, boosting
from .valuation import project, event_prob

def snapshot(con, date):
    """Current loans at one December whose 12-month outcome is known. Loans that leave for another reason are dropped and counted."""
    last = con.execute("SELECT max(last_period) FROM file_info").fetchone()[0]
    if pd.Timestamp(date) + pd.DateOffset(months=12) > pd.Timestamp(last): return None, 0
    d = con.execute("SELECT * FROM snap_rows WHERE period=CAST(? AS DATE) ORDER BY loan_id", [date]).df()
    ok = d.complete | (d.d12 + d.p12 > 0)
    return d[ok].reset_index(drop=True), int((~ok).sum())

def _cells(d):
    return (pd.cut(d.fico.fillna(720), [0,660,700,740,780,900], labels=False).astype(int)*100
            + pd.cut(d.cltv.clip(1,199), [0,50,65,80,95,200], labels=False).astype(int)*10 + pd.cut(d.age.clip(0), [-1,24,60,999], labels=False).astype(int))

class Lookup:
    def fit(s, d):
        g = d.groupby(_cells(d)).d12.agg(["sum","count"]); s.m = d.d12.mean(); s.t = (g["sum"]+50*s.m)/(g["count"]+50); return s   # shrunk to the mean
    def predict(s, d): return _cells(d).map(s.t).fillna(s.m).to_numpy()

def auc(y, p): return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")

def fit_benchmarks(con, cfg):
    """Both are fitted on 12-month outcomes of current loans at December snapshots that end inside the training period."""
    parts = []
    for y in range(2000, 2040):
        if f"{y+1}-12-01" > cfg["train_end"]: break
        d, _ = snapshot(con, f"{y}-12-01")
        if d is not None and len(d): parts.append(d[pd.util.hash_pandas_object(d.loan_id, index=False) % 10000 < int(cfg["benchmark_keep"]*10000)])
    tr = pd.concat(parts, ignore_index=True)
    return Lookup().fit(tr), boosting(features(tr), tr.d12, None), len(tr)

def run(con, cfg, md, mp, lgdm, lgd, factors=None):
    look, boost, n_bench = fit_benchmarks(con, cfg)
    parts, dropped = [], 0
    for s in cfg["snapshots"]:                       # one snapshot at a time keeps memory small
        d, k = snapshot(con, s)
        if d is None or not len(d): continue
        dropped += k; D, P, _ = project(d, md, mp, lgdm, horizon=12, factors=factors); r = d[["vintage", "d12", "p12", "cltv", "eltv"]].copy()
        r["pd"], r["pp"] = event_prob(D, P, 12); r["lookup"] = look.predict(d); r["boost"] = boost.predict_proba(features(d))[:, 1]; r["snap"] = s
        parts.append(r)
    te = pd.concat(parts, ignore_index=True)
    te["new_vintage"] = te.vintage >= 2017; te["covid"] = te.snap == cfg["covid_snapshot"]
    v = te[te.eltv.notna()]
    ltv = dict(n=len(v), median_gap=float((v.cltv - v.eltv).median()) if len(v) else None, median_abs_gap=float((v.cltv - v.eltv).abs().median()) if len(v) else None)
    def row(name, d):
        return dict(sample=name, loans=len(d), defaults=int(d.d12.sum()), prepaid=int(d.p12.sum()), auc_model=auc(d.d12, d.pd), auc_lookup=auc(d.d12, d.lookup), auc_boost=auc(d.d12, d.boost),
          oe_default=float(d.d12.sum()/d.pd.sum()) if len(d) else np.nan, oe_default_boost=float(d.d12.sum()/d.boost.sum()) if len(d) else np.nan, oe_prepay=float(d.p12.sum()/d.pp.sum()) if len(d) else np.nan)
    main = te[te.new_vintage & ~te.covid]
    rows = [row("MAIN: vintages 2017+, no 2020 outcomes", main), row("2020 outcome year", te[te.covid]), row("vintages to 2016", te[~te.new_vintage & ~te.covid])]
    rows += [row(f"snapshot {s}", te[te.snap == s]) for s in sorted(te.snap.unique())]
    dec = main.assign(decile=pd.qcut(main.pd.rank(method="first"), 10, labels=False)+1).groupby("decile").agg(loans=("pd","size"), predicted=("pd","mean"), observed=("d12","mean")).reset_index()
    sv = lgd[lgd.liq_date.notna() & lgd.sev.notna() & (pd.to_datetime(lgd.liq_date) > pd.Timestamp(cfg["train_end"]))]
    if len(sv):
        e = lgdm.severity(sv)-sv.sev.to_numpy(); sev = dict(n=len(sv), mean_error=float(e.mean()), mae=float(abs(e).mean()), mae_train_mean=float(abs(lgdm.sev_mean-sv.sev).mean()))
    else: sev = dict(n=0, mean_error=np.nan, mae=np.nan, mae_train_mean=np.nan)
    return pd.DataFrame(rows), dec, sev, dict(dropped=dropped, benchmark_rows=n_bench, ltv_check=ltv, champion=champion(rows[0]))

def champion(m):
    """The rule of PLAN.md: boosting wins only with more than 0.02 extra AUC and calibration at least as good."""
    off = lambda x: abs(np.log(x)) if x > 0 else np.inf
    return "boosting" if m["auc_boost"] - m["auc_model"] > .02 and off(m["oe_default_boost"]) <= off(m["oe_default"]) else "logistic"

def criteria(tab, sev, stress_ok):
    m = tab.iloc[0]; between = lambda x: bool(.75 <= x <= 1.33)
    return {"1 AUC >= 0.70 and above lookup": bool(m.auc_model >= .70 and m.auc_model > m.auc_lookup), "2 default O/E 0.75-1.33": between(m.oe_default),
      "3 prepayment O/E 0.75-1.33": between(m.oe_prepay), "4 severity error": bool(sev["n"] and abs(sev["mean_error"]) <= .05 and sev["mae"] < sev["mae_train_mean"]),
      "5 haircut rises with stress": bool(stress_ok)}
