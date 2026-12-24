import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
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

class Logit:
    """Weighted logistic regression on standardized features."""
    def fit(s, x, y, w=None, C=1.0):
        s.cols = list(x.columns); s.sc = StandardScaler().fit(x)
        s.m = LogisticRegression(C=C, max_iter=2000).fit(s.sc.transform(x), y, sample_weight=w); return s
    def predict(s, x): return expit(s.sc.transform(x[s.cols]) @ s.m.coef_[0] + s.m.intercept_[0])
    def coefs(s): return pd.Series(s.m.coef_[0] / s.sc.scale_, s.cols)

COLS = "loan_id,period,vintage,state,upb,dqn,age,rem_months,rate,mkt_rate,fico,dti,oltv,orig_upb,orig_term,units,occupancy,purpose,channel,mi_pct,cltv"

def training_rows(con, cfg):
    """All events, and a repeatable hash sample of non-events with weight 1/keep."""
    k = cfg["nonevent_keep"]
    return con.execute(f"""SELECT {COLS}, d_next::INT d, p_next::INT p, CASE WHEN d_next OR p_next THEN 1.0 ELSE {1/k} END w
      FROM panel WHERE observed_next AND period < DATE '{cfg['train_end']}'
      AND (d_next OR p_next OR hash(loan_id||period::VARCHAR) % 10000 < {int(k*10000)})
      ORDER BY loan_id, period""").df()

def fit_hazards(tr):
    x = features(tr); return Logit().fit(x, tr.d, tr.w), Logit().fit(x, tr.p, tr.w)

def lgd_rows(con, cfg):
    d = con.execute(f"""SELECT {', '.join('p.'+c for c in COLS.split(','))}, e.d_date, e.liq_date, e.actual_loss, e.zb_upb, e.last_period,
        datediff('month', e.d_date, e.liq_date) lag FROM events e JOIN panel p ON p.loan_id=e.loan_id AND p.period=(e.d_date-INTERVAL 1 MONTH)
        ORDER BY 1""").df()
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
