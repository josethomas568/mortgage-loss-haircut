import numpy as np, pandas as pd
def haircut(pv, upb, sale_cost): return max(0., 1-np.sum(pv)*(1-sale_cost)/np.sum(upb))
def table(vals, cfg):
    """vals: {scenario: per-loan frame}. The pool haircut is the worst scenario. The bootstrap is over loans."""
    rng = np.random.default_rng(cfg["seed"]); names = list(vals); u = vals[names[0]].upb.to_numpy(); n = len(u)
    pvs = np.stack([vals[k].pv.to_numpy() for k in names]); c = cfg["sale_cost"]; rows = []
    idx = rng.integers(0, n, (cfg["bootstrap"], n))
    bs = np.maximum(0, 1-pvs[:, idx].sum(2)*(1-c)/u[idx].sum(1))
    for i, k in enumerate(names):
        rows.append(dict(scenario=k, price=100*pvs[i].sum()/u.sum(), lifetime_loss_pct=100*vals[k].el.sum()/u.sum(), pd12=float((vals[k].pd12*u).sum()/u.sum()),
          haircut=haircut(pvs[i], u, c), lo=float(np.quantile(bs[i], .025)), hi=float(np.quantile(bs[i], .975))))
    w = bs.max(0); worst = max(rows, key=lambda r: r["haircut"])
    return pd.DataFrame(rows), dict(haircut=worst["haircut"], scenario=worst["scenario"], lo=float(np.quantile(w, .025)), hi=float(np.quantile(w, .975)))
