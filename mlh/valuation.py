import numpy as np, pandas as pd
from .models import features

def level_payment(b, r, n):
    """Monthly payment; r is the yearly rate in decimals."""
    i = np.asarray(r, float)/12
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(i > 0, b*i/(1-(1+i)**-np.asarray(n, float)), b/np.asarray(n, float))

def cashflows(b0, r, n, d, p, lgd, lag, servicing=0.0):
    """b0,r,n: (loans,). d,p: (loans, T) monthly default and prepayment rates. lgd: scalar, (loans,) or (loans,T).
    Order in a month: default on the opening balance, scheduled payment, then prepayment.
    Returns cash (loans, T+lag) and loss (loans, T). A default recovers (1-lgd) of the balance after `lag` months."""
    b0, r = np.asarray(b0, float), np.asarray(r, float); n = np.asarray(n).astype(int); T = d.shape[1]
    if T < n.max(): raise ValueError("Projection is shorter than the longest loan")
    lgd = np.broadcast_to(np.asarray(lgd, float).reshape(len(b0) if np.ndim(lgd) else 1, -1), (len(b0), T))
    pay = level_payment(b0, r, n); b = b0.copy(); s = np.ones(len(b0))
    cash = np.zeros((len(b0), T+lag)); loss = np.zeros((len(b0), T))
    for t in range(T):
        live = t < n; bb = np.where(live, b, 0)
        dd = s*d[:, t]*bb
        loss[:, t] = dd*lgd[:, t]; cash[:, t+lag] += dd*(1-lgd[:, t])
        s1 = s*(1-d[:, t])
        intr = bb*r/12; prin = np.where(live, np.minimum(pay-intr, bb), 0); prin = np.where(t == n-1, bb, prin)
        b = bb-prin
        cash[:, t] += s1*(intr - bb*servicing/12 + prin + p[:, t]*b)
        s = s1*(1-p[:, t])
    return cash, loss

def pv(cash, y):
    y = np.broadcast_to(np.asarray(y, float), (cash.shape[0],))[:, None]
    return (cash/(1+y/12)**np.arange(1, cash.shape[1]+1)).sum(1)

def project(loans, md, mp, lgdm, hpi_shock=0., rate_shock=0., ramp=24, horizon=None, factors=None):
    """Hazards along a scenario path. House prices move in a straight line to 1+shock over `ramp` months, then stay flat.
    factors: (default, prepayment) multipliers for the first months of a loan that is current today."""
    kd, kp = factors if factors is not None else (np.ones(1), np.ones(1))
    n = loans.rem_months.astype(int).to_numpy(); T = int(horizon or n.max()); m = len(loans)
    r = loans.rate.to_numpy(float)/100; b = loans.upb.to_numpy(float); pay = level_payment(b, r, n)
    v0 = b/(loans.cltv.to_numpy(float)/100); D = np.zeros((m, T)); P = np.zeros((m, T)); G = np.zeros((m, T))
    d = loans.reset_index(drop=True).copy(); d["mkt_rate"] = d.mkt_rate.astype(float)+100*rate_shock; age0 = d.age.to_numpy()
    for t in range(T):
        live = t < n
        if not live.any(): break
        d["age"] = age0+t; d["upb"] = np.maximum(b, 1); h = 1+hpi_shock*min(t/ramp, 1); d["cltv"] = 100*b/(v0*h)
        x = features(d); hd = md.predict(x) * (kd[t] if t < len(kd) else 1); hp = mp.predict(x) * (kp[t] if t < len(kp) else 1); s = np.maximum(hd+hp, 1)
        D[:, t] = np.where(live, hd/s, 0); G[:, t] = lgdm.predict(d) if t % 3 == 0 else G[:, t-1]
        # the hazards are for one month as competing risks; the engine applies prepayment after default
        P[:, t] = np.where(live, np.minimum(hp/s/np.maximum(1-D[:, t], 1e-9), 1), 0)
        b = np.where(live, np.maximum(b*(1+r/12)-pay, 0), 0)
    return D, P, G

def event_prob(D, P, months=12):
    s = np.ones(len(D)); pd_, pp = np.zeros(len(D)), np.zeros(len(D))
    for t in range(months):
        pd_ += s*D[:, t]; s1 = s*(1-D[:, t]); pp += s1*P[:, t]; s = s1*(1-P[:, t])
    return pd_, pp

def value(loans, md, mp, lgdm, cfg, scen, factors=None):
    hs, rs = scen
    D, P, G = project(loans, md, mp, lgdm, hs, rs, cfg["hpi_ramp_months"], factors=factors)
    n = loans.rem_months.astype(int).to_numpy(); b = loans.upb.to_numpy(float)
    cash, loss = cashflows(b, loans.rate.to_numpy(float)/100, n, D, P, G, lgdm.lag, cfg["servicing"])
    y = loans.mkt_rate.to_numpy(float)/100 - cfg["servicing"] + cfg["spread"] + rs
    p12, pp12 = event_prob(D, P, min(12, D.shape[1]))
    return pd.DataFrame(dict(loan_id=loans.loan_id.to_numpy(), upb=b, pv=pv(cash, y), el=loss.sum(1), el12=loss[:, :12].sum(1), pd12=p12, pp12=pp12))
