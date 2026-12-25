import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
import statsmodels.api as sm

def features(d):
    """Same function for training, scoring and projection."""
    x = pd.DataFrame(index=d.index); a = d.age.astype(float).clip(0, 360)
    for k in (6, 12, 24, 36, 60, 120): x[f"age_{k}"] = np.minimum(a, k)
    f = d.fico.astype(float); x["fico_na"] = f.isna() * 1.; x["fico"] = f.fillna(720); x["fico_lo"] = np.minimum(x.fico, 680)
    l = d.cltv.astype(float).clip(5, 200)
    x["ltv"] = l; x["ltv_80"] = np.maximum(l - 80, 0); x["ltv_100"] = np.maximum(l - 100, 0)
    t = d.dti.astype(float); x["dti_na"] = t.isna() * 1.; x["dti"] = t.fillna(36)
    inc = (d.rate.astype(float) - d.mkt_rate.astype(float)).fillna(0).clip(-4, 4)
    for k in (-1, 0, .5, 1, 2): x[f"inc_{k}"] = np.maximum(inc - k, 0)
    x["inc"] = inc; x["log_upb"] = np.log(d.upb.astype(float).clip(1000))
    x["term_short"] = (d.orig_term <= 240) * 1.; x["units2"] = (d.units > 1) * 1.
    x["investor"] = (d.occupancy == "I") * 1.; x["second"] = (d.occupancy == "S") * 1.
    x["cashout"] = (d.purpose == "C") * 1.; x["refi"] = d.purpose.isin(["N", "R"]) * 1.; x["retail"] = (d.channel == "R") * 1.
    return x

def solve_logit(x, y, w=None, C=1.0):
    """Weighted ridge logistic regression by Newton steps, to full convergence. Returns (coefficients, intercept).
    scikit-learn divides the loss by the sum of the weights. Defaults are rare and the weights are large here, so its default
    tolerance was met long before the best answer (version 3 of PLAN.md)."""
    a, y = np.c_[np.asarray(x, float), np.ones(len(x))], np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    ridge = np.eye(a.shape[1]) / C; ridge[-1, -1] = 0
    def loss(v): z = a @ v; return w @ (np.logaddexp(0, z) - y * z) + .5 * v @ ridge @ v
    b = np.zeros(a.shape[1]); b[-1] = np.log((w @ y) / (w @ (1 - y)))
    for _ in range(100):
        p = expit(a @ b); step = np.linalg.solve((a * (w * p * (1 - p))[:, None]).T @ a + ridge, a.T @ (w * (p - y)) + ridge @ b)
        size, now = 1., loss(b)
        while loss(b - size * step) > now + 1e-9 * abs(now) and size > 1e-6: size /= 2     # shorter step when the full one overshoots
        b = b - size * step
        if np.abs(size * step).max() < 1e-7: return b[:-1], float(b[-1])
    raise RuntimeError("The logistic fit did not converge")

class Logit:
    """Weighted logistic regression on standardized features."""
    def fit(s, x, y, w=None, C=1.0):
        s.cols = list(x.columns); s.sc = StandardScaler().fit(x)
        s.b, s.a = solve_logit(s.sc.transform(x), y, w, C); return s
    def predict(s, x): return expit(s.sc.transform(x[s.cols]) @ s.b + s.a)
    def coefs(s): return pd.Series(s.b / s.sc.scale_, s.cols)

def training_rows(con):
    return con.execute("SELECT * FROM train_rows ORDER BY loan_id, period").df()

def fit_hazards(tr):
    x = features(tr); return Logit().fit(x, tr.d, tr.w), Logit().fit(x, tr.p, tr.w)

def current_factors(tr, md, mp, months=24, prior=20.):
    """The hazards are fitted on all loans that are not yet 90 days late, also loans 30 or 60 days late. A pledged loan is current,
    and it cannot be 90 days late next month. This gives observed / expected events by months since the loan was last seen current,
    from training rows only, pulled toward 1 when there are few events. After `months` the factor is 1."""
    c = tr[tr.cur.astype(bool)]
    x = features(c)
    out = []
    for m, col in ((md, "d"), (mp, "p")):
        e = pd.Series(m.predict(x) * c.w.to_numpy()).groupby(c.m.to_numpy()).sum().reindex(range(months), fill_value=0.)
        o = pd.Series((c[col] * c.w).to_numpy()).groupby(c.m.to_numpy()).sum().reindex(range(months), fill_value=0.)
        out.append(((o + prior) / (e + prior)).to_numpy())
    return out

def lgd_rows(con, cfg):
    d = con.execute("SELECT * FROM lgd_rows ORDER BY loan_id").df()
    d["sev"] = np.where(d.zb_upb > 0, d.actual_loss / d.zb_upb, np.nan)
    d["liq"] = ((d.lag <= cfg["liq_window"]) & d.liq_date.notna()).astype(int)
    d["mature"] = (d.last_period >= d.d_date + pd.DateOffset(months=cfg["liq_window"])) | d.liq_date.notna()
    return d

def _lx(d):
    l = d.cltv.astype(float).clip(5, 200)
    return pd.DataFrame({"ltv": l/100, "ltv_80": np.maximum(l-80, 0)/100, "mi": (d.mi_pct > 0)*1., "log_upb": np.log(d.upb.clip(1000))-12, "investor": (d.occupancy == "I")*1.})

class LGD:
    def fit(s, d, end, window):
        """Uses only defaults whose full window, and liquidations whose loss, were known at `end`."""
        end = pd.Timestamp(end)
        a = d[pd.to_datetime(d.d_date) <= end - pd.DateOffset(months=window)]
        b = d[d.liq_date.notna() & (pd.to_datetime(d.liq_date) <= end) & d.sev.notna()]
        s.n_def, s.n_liq = len(a), len(b)
        if len(b) < 30 or a.liq.nunique() < 2: raise ValueError(f"Not enough liquidations to fit LGD ({len(b)})")
        s.pl = Logit().fit(_lx(a), a.liq)
        y = b.sev.clip(0, 1); s.sev_mean = float(b.sev.mean())
        s.sev = sm.GLM(y, sm.add_constant(_lx(b), has_constant="add"), family=sm.families.Binomial()).fit()
        s.lag = int(round(b.lag.median())); return s
    def severity(s, d): return np.asarray(s.sev.predict(sm.add_constant(_lx(d), has_constant="add")))
    def predict(s, d): return s.pl.predict(_lx(d)) * s.severity(d)

def boosting(x, y, w): return HistGradientBoostingClassifier(max_iter=200, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=200, random_state=0).fit(x, y, sample_weight=w)
