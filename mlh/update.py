"""Default model update. Follows docs/IMPROVEMENT_PLAN.md.

    python -m mlh.update build   DATA_FOLDER HPI_CSV DB     # rows with events to December 2025
    python -m mlh.update develop DB OUT                     # compares the candidates on December 2016 to 2024
    python -m mlh.update final   DB OUT                     # scores the choice on January to June 2026, one time
    python -m mlh.update recheck DB OUT                     # not planned: the same scores with the corrected fit
"""
import json
import pathlib
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from . import checks, load, run
from .models import Logit, current_factors, features, solve_logit
from .valuation import level_payment
from .validate import auc

ROOT = pathlib.Path(__file__).parent.parent
YEARS = [2016, 2017, 2018, 2020, 2021, 2022, 2023, 2024]
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-03-01"))       # event months left out of every refit
ORDER = ["A", "C", "F", "D", "E", "B", "G"]                            # simple to complex
NAMES = {"A": "Version 2", "B": "A + unemployment", "C": "A, rate incentive limited", "D": "Refit yearly, all data",
         "E": "Refit yearly, last 60 months", "F": "A, recalibrated yearly", "G": "D + unemployment"}
MONTH = pd.DateOffset(months=1)


def unemployment():
    """Value known at month t: the rate of month t-1, and its change over 12 months."""
    s = pd.read_csv(ROOT / "reference" / "unemployment_us.csv", parse_dates=["month"]).set_index("month").rate.ffill()
    u = s.shift(1)
    return pd.DataFrame({"u": u, "u_change": u - u.shift(12)})


class Plain:
    def __init__(self, m):
        self.m = m

    def predict(self, x):
        return self.m.predict(x)


class Limited(Plain):
    """Rate incentive limited to the range of the training data."""
    def predict(self, x):
        x = x.copy()
        x["inc"] = x.inc.clip(-2, 3)
        for k in (-1, 0, .5, 1, 2):
            x[f"inc_{k}"] = np.maximum(x.inc - k, 0)
        return self.m.predict(x)


class Macro(Plain):
    """Unemployment held at the value known on the forecast date."""
    def __init__(self, m, row):
        super().__init__(m)
        self.row = row

    def predict(self, x):
        return self.m.predict(x.assign(u=self.row.u, u_change=self.row.u_change))


class Recalibrated(Plain):
    """logit(p) = a + b * logit(old p)."""
    def fit(self, x, y, w):
        z = logit(self.m.predict(x).clip(1e-9, 1 - 1e-9))[:, None]
        b, self.a = solve_logit(z, y, w, C=1e6)
        self.b = float(b[0])
        return self

    def predict(self, x):
        return expit(self.a + self.b * logit(self.m.predict(x).clip(1e-9, 1 - 1e-9)))


class Trainer:
    def __init__(self, con):
        d = con.execute("""SELECT period,upb,dqn,age,rate,mkt_rate,fico,dti,orig_term,units,occupancy,purpose,channel,cltv,d,p,w,m,cur
                           FROM train_rows ORDER BY loan_id, period""").df()
        d["event"] = pd.to_datetime(d.period) + MONTH
        self.d = d[~d.event.between(*COVID)].reset_index(drop=True)
        self.x = features(self.d)
        u = unemployment().reindex(pd.to_datetime(self.d.period)).reset_index(drop=True)
        self.u = self.x.assign(u=u.u, u_change=u.u_change)
        old = self.rows("2016-12-01")
        self.base, self.prepay = Logit().fit(self.x[old], self.d.d[old], self.d.w[old]), Logit().fit(self.x[old], self.d.p[old], self.d.w[old])
        self.base_factor = self.factor(old, self.base, self.x)
        self.macro = Logit().fit(self.u[old], self.d.d[old], self.d.w[old])
        self.macro_factor = self.factor(old, self.macro, self.u)

    def rows(self, end, months=None):
        """Events up to and including the month `end`."""
        end = pd.Timestamp(end)
        r = self.d.event <= end
        return r if months is None else r & (self.d.event > end - pd.DateOffset(months=months))

    def factor(self, r, m, x):
        """Observed / expected default by months since the loan was current; the same rule as version 2."""
        c = r & self.d.cur.astype(bool)
        k = self.d.m[c].to_numpy()
        e = pd.Series(m.predict(x[c]) * self.d.w[c].to_numpy()).groupby(k).sum().reindex(range(24), fill_value=0.)
        o = pd.Series((self.d.d[c] * self.d.w[c]).to_numpy()).groupby(k).sum().reindex(range(24), fill_value=0.)
        return ((o + 20) / (e + 20)).to_numpy()

    def candidate(self, k, date):
        """(model, factor) that could have been built on `date`."""
        row = unemployment().loc[pd.Timestamp(date)]
        if k == "A":
            return Plain(self.base), self.base_factor
        if k == "C":
            return Limited(self.base), self.base_factor
        if k == "B":
            return Macro(self.macro, row), self.macro_factor
        if k == "F":
            r = self.rows(date, 24)
            return Recalibrated(self.base).fit(self.x[r], self.d.d[r], self.d.w[r]), self.base_factor
        r, x = self.rows(date, 60 if k == "E" else None), self.u if k == "G" else self.x
        m = Logit().fit(x[r], self.d.d[r], self.d.w[r])
        return (Macro(m, row) if k == "G" else Plain(m)), self.factor(r, m, x)


def forecast(d, models, prepay, prepay_factor, horizon):
    """Default probability over `horizon` months for each candidate. The path of a loan is the same as in valuation.project."""
    d = d.reset_index(drop=True).copy()
    n = d.rem_months.fillna(d.orig_term - d.age).clip(lower=1).astype(int).to_numpy()
    r, b = d.rate.to_numpy(float) / 100, d.upb.to_numpy(float)
    pay, v0, age0 = level_payment(b, r, n), b / (d.cltv.to_numpy(float) / 100), d.age.to_numpy()
    alive, total = {k: np.ones(len(d)) for k in models}, {k: np.zeros(len(d)) for k in models}
    for t in range(horizon):
        live = t < n
        d["age"], d["upb"], d["cltv"] = age0 + t, np.maximum(b, 1), 100 * b / v0
        x = features(d)
        hp = prepay.predict(x) * prepay_factor[t]
        for k, (m, f) in models.items():
            hd = m.predict(x) * f[t]
            s = np.maximum(hd + hp, 1)
            total[k] += alive[k] * np.where(live, hd / s, 0)
            alive[k] *= np.where(live, 1 - (hd + hp) / s, 1)
        b = np.where(live, np.maximum(b * (1 + r / 12) - pay, 0), 0)
    return total


def score(d, y, p):
    return {"loans": len(d), "defaults": int(y.sum()), "predicted": float(p.sum()), "oe": float(y.sum() / p.sum()), "auc": auc(y, p)}


def prepay_factor(T):
    r = T.rows("2016-12-01")
    return current_factors(T.d[r], T.base, T.prepay)[1]


def develop(db, out):
    con, out = duckdb.connect(db, read_only=True), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T = Trainer(con)
    pf, rows, info = prepay_factor(T), [], {}
    for y in YEARS:
        date = f"{y}-12-01"
        d = con.execute("SELECT * FROM snap_rows WHERE period=CAST(? AS DATE) ORDER BY loan_id", [date]).df()
        d = d[d.complete | (d.d12 + d.p12 > 0)]
        M = {k: T.candidate(k, date) for k in ORDER}
        info[y] = {"a": M["F"][0].a, "b": M["F"][0].b}
        for k, p in forecast(d, M, T.prepay, pf, 12).items():
            rows.append({"year": y + 1, "candidate": k, **score(d, d.d12.to_numpy(), p)})
        print(date, {r["candidate"]: round(r["oe"], 2) for r in rows[-len(ORDER):]}, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "candidates_by_year.csv", index=False)
    s = t.assign(miss=np.log(t.oe).abs()).groupby("candidate").agg(score=("miss", "mean"), auc=("auc", "mean"), worst=("miss", "max")).loc[ORDER]
    ok = s[s.auc >= s.auc["A"] - .005]
    choice = next(k for k in ORDER if k in ok.index and ok.score[k] <= ok.score.min() + .02)
    s.insert(0, "name", [NAMES[k] for k in s.index])
    s.to_csv(out / "candidates.csv")
    (out / "choice.json").write_text(json.dumps({"choice": choice, "name": NAMES[choice], "recalibration": info}, indent=1))
    print(s.round(3).to_string(), "\nchoice:", choice)


def recheck(db, out):
    """NOT PLANNED: the same scores after the fitting step was corrected. The official result stays in final_test.json."""
    final(db, out, "final_test_full_fit.json")


def final(db, out, name="final_test.json"):
    out = pathlib.Path(out)
    if name == "final_test.json" and (out / name).exists():
        sys.exit("The final test was already run.")
    k = json.loads((out / "choice.json").read_text())["choice"]
    con = duckdb.connect(db, read_only=True)
    T = Trainer(con)
    # The data ends in June 2026, so for this snapshot d12 holds the defaults of January to June 2026.
    end = con.execute("SELECT max(last_period) FROM file_info").fetchone()[0]
    assert pd.Timestamp(end) == pd.Timestamp("2026-06-01") and T.d.event.max() <= pd.Timestamp("2025-12-01")
    d = con.execute("SELECT * FROM snap_rows WHERE period=DATE '2025-12-01' ORDER BY loan_id").df()
    M = {c: T.candidate(c, "2025-12-01") for c in dict.fromkeys(["A", k])}
    r = {c: score(d, d.d12.to_numpy(), p) for c, p in forecast(d, M, T.prepay, prepay_factor(T), 6).items()}
    a, b = r["A"], r[k]
    crit = {"1 O/E between 0.75 and 1.33": bool(.75 <= b["oe"] <= 1.33), "2 closer to 1 than version 2": bool(abs(np.log(b["oe"])) < abs(np.log(a["oe"]))), "3 AUC >= 0.70": bool(b["auc"] >= .70)}
    res = {"choice": k, "name": NAMES[k], "scores": r, "criteria": crit, "passed": all(crit.values())}
    (out / name).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def build(folder, hpi, db):
    cfg = run.config() | {"train_end": "2025-12-01"}
    con, tally, _ = load.build(folder, cfg, hpi, db)
    tally.finish(con)


if __name__ == "__main__":
    step = {"build": build, "develop": develop, "final": final, "recheck": recheck}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if not step:
        sys.exit(__doc__)
    step(*sys.argv[2:])
