"""12-month outcomes at December snapshots, benchmarks, and the five success criteria of PLAN.md."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from .models import COLS, features, boosting
from .valuation import project, event_prob

def snapshots(con, dates):
    """Current loans at each snapshot whose 12-month outcome is known. Loans that leave for another reason are dropped and counted."""
    out = []; last = con.execute("SELECT max(period) FROM perf").fetchone()[0]; dropped = 0
    for s in dates:
        if pd.Timestamp(s)+pd.DateOffset(months=12) > pd.Timestamp(last): continue
        q = ", ".join("p."+c for c in COLS.split(","))
        d = con.execute(f"""SELECT {q}, coalesce(e.d_date<=p.period+INTERVAL 12 MONTH,false)::INT d12, coalesce(e.p_date<=p.period+INTERVAL 12 MONTH,false)::INT p12,
          e.last_period>=p.period+INTERVAL 12 MONTH AS full FROM panel p JOIN events e USING(loan_id) WHERE p.period=DATE '{s}' AND p.dqn=0 ORDER BY 1""").df()
        ok = d.full | (d.d12+d.p12 > 0); dropped += int((~ok).sum()); d = d[ok].copy(); d["snap"] = s; out.append(d)
    return pd.concat(out, ignore_index=True), dropped

def _cells(d):
    return (pd.cut(d.fico.fillna(720), [0,660,700,740,780,900], labels=False).astype(int)*100
            + pd.cut(d.cltv.clip(1,199), [0,50,65,80,95,200], labels=False).astype(int)*10 + pd.cut(d.age.clip(0), [-1,24,60,999], labels=False).astype(int))

class Lookup:
    def fit(s, d):
        g = d.groupby(_cells(d)).d12.agg(["sum","count"]); s.m = d.d12.mean(); s.t = (g["sum"]+50*s.m)/(g["count"]+50); return s   # shrunk to the mean
    def predict(s, d): return _cells(d).map(s.t).fillna(s.m).to_numpy()

def auc(y, p): return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")

def run(con, cfg, md, mp, lgdm, lgd):
    train_dates = [f"{y}-12-01" for y in range(2000, 2016) if f"{y+1}-12-01" <= cfg["train_end"]]
    tr, _ = snapshots(con, train_dates); te, dropped = snapshots(con, cfg["snapshots"])
    D, P, _ = project(te, md, mp, lgdm, horizon=12); te["pd"], te["pp"] = event_prob(D, P, 12)
    te["lookup"] = Lookup().fit(tr).predict(te); te["boost"] = boosting(features(tr), tr.d12, None).predict_proba(features(te))[:, 1]
    te["new_vintage"] = te.vintage >= 2017; te["covid"] = te.snap == cfg["covid_snapshot"]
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
    return pd.DataFrame(rows), dec, sev, dropped

def criteria(tab, sev, stress_ok):
    m = tab.iloc[0]; between = lambda x: bool(.75 <= x <= 1.33)
    return {"1 AUC >= 0.70 and above lookup": bool(m.auc_model >= .70 and m.auc_model > m.auc_lookup), "2 default O/E 0.75-1.33": between(m.oe_default),
      "3 prepayment O/E 0.75-1.33": between(m.oe_prepay), "4 severity error": bool(sev["n"] and abs(sev["mean_error"]) <= .05 and sev["mae"] < sev["mae_train_mean"]),
      "5 haircut rises with stress": bool(stress_ok)}
