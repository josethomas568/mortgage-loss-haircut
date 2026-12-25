import zipfile
import numpy as np, pandas as pd, pytest
from mlh import synth, load, models, run, haircut, validate
from mlh.valuation import cashflows, level_payment, pv, event_prob
Z = lambda T: np.zeros((1, T))
def test_no_risk_prices_at_par():
    c, l = cashflows([100000.], [.06], [360], Z(360), Z(360), 0., 6); assert pv(c, .06)[0] == pytest.approx(100000, abs=.01) and l.sum() == 0
def test_two_month_loan_by_hand():
    # 1000 at 12% for 2 months: payment = 1000*.01/(1-1.01**-2) = 507.5124
    assert level_payment(1000., .12, 2) == pytest.approx(507.5124, abs=1e-3)
    c, _ = cashflows([1000.], [.12], [2], Z(2), Z(2), 0., 0); assert c[0] == pytest.approx([507.5124, 507.5124], abs=1e-3)
def test_full_prepayment_month_one():
    p = Z(3); p[0, 0] = 1; c, _ = cashflows([900.], [.12], [3], Z(3), p, 0., 0); assert c[0] == pytest.approx([909., 0, 0], abs=1e-9)
def test_certain_default_recovers_after_lag():
    d = Z(3); d[0, 0] = 1; c, l = cashflows([1000.], [.12], [3], d, Z(3), .4, 2); assert c[0] == pytest.approx([0, 0, 600, 0, 0]) and l.sum() == pytest.approx(400)
def test_event_prob_by_hand():
    a, b = event_prob(np.full((1, 2), .1), np.full((1, 2), .2), 2)      # .1 + .9*.8*.1 ; .9*.2 + .72*.9*.2
    assert a[0] == pytest.approx(.172) and b[0] == pytest.approx(.3096)
def test_haircut_by_hand(): assert haircut.haircut(np.array([95.]), np.array([100.]), .02) == pytest.approx(.069) and haircut.haircut(np.array([120.]), np.array([100.]), .02) == 0
CFG = run.config() | dict(nonevent_keep=.5, benchmark_keep=1.0, train_end="2008-12-01", bootstrap=20, pool_size=200)

@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("s"); synth.write(f, per_vintage=80, years=range(2003, 2011), end=2010*12+11, seed=2, default_scale=6.); synth.write_hpi(f/"hpi.csv"); return f

def built(folder, **kw): return load.build(folder, CFG, folder/"hpi.csv", keep_panel=True, **kw)

def copy(folder, to, edit=None):
    for f in folder.iterdir(): (to/f.name).write_text((edit or (lambda n, t: t))(f.name, f.read_text()))
    return to

def test_checks_pass_on_clean_file(folder):
    con, tally, syn = built(folder); r = {x["check"]: x for x in tally.finish(con)}
    assert syn and r["actual loss differs from its parts by more than $5 (hard above 5%)"]["count"] == 0
    assert r["loan months have no gaps"]["count"] == 0 and r["loan-months without a house price index"]["count"] == 0

def test_planted_duplicate_is_caught(folder, tmp_path):
    copy(folder, tmp_path, lambda n, t: t + t.split("\n")[5] + "\n" if n == "sample_perf_2005.txt" else t)
    con, tally, _ = built(tmp_path)
    with pytest.raises(ValueError, match="one row per loan"): tally.finish(con)

def test_wrong_column_count_stops(folder, tmp_path):
    copy(folder, tmp_path, lambda n, t: t.replace("\n", "|\n") if "2005" in n else t)
    with pytest.raises(ValueError, match="columns"): built(tmp_path)

def test_wrong_loss_sign_stops(folder, tmp_path):
    def flip(n, t):
        if "perf" not in n: return t
        k = load.PERF.index("actual_loss"); rows = [r.split("|") for r in t.strip().split("\n")]
        for r in rows:
            if r[k]: r[k] = str(-float(r[k]))
        return "\n".join("|".join(r) for r in rows) + "\n"
    con, tally, _ = built(copy(folder, tmp_path, flip))
    with pytest.raises(ValueError, match="loss sign"): tally.finish(con)

def test_missing_latest_vintages_stop(folder, tmp_path):
    copy(folder, tmp_path)
    for y in (2009, 2010):
        for k in ("orig", "perf"): (tmp_path/f"sample_{k}_{y}.txt").unlink()
    con, tally, _ = built(tmp_path)
    with pytest.raises(ValueError, match="new-loan rate"): tally.finish(con)

def test_every_default_with_history_is_an_event(folder):
    con, *_ = built(folder)
    assert con.execute("SELECT count(*) FROM panel_all p JOIN events_all e USING(loan_id) WHERE p.period>=e.d_date").fetchone()[0] == 0
    a = con.execute("SELECT sum(d_next::INT) FROM panel_all").fetchone()[0]
    assert a == con.execute("SELECT count(*) FROM events_all WHERE d_date IS NOT NULL").fetchone()[0] > 50

def test_missing_month_does_not_lose_a_default(folder, tmp_path):
    con, *_ = built(folder)
    lid, per = con.execute("SELECT loan_id, strftime(d_date - INTERVAL 1 MONTH, '%Y%m') FROM events_all WHERE d_date IS NOT NULL ORDER BY 1 LIMIT 1").fetchone()
    copy(folder, tmp_path, lambda n, t: "\n".join(r for r in t.split("\n") if not r.startswith(f"{lid}|{per}|")))
    c2, *_ = built(tmp_path)
    assert c2.execute("SELECT sum(d_next::INT) FROM panel_all WHERE loan_id=?", [lid]).fetchone()[0] == 1

def test_zip_and_text_give_the_same_rows(folder, tmp_path):
    for y in range(2003, 2011):
        with zipfile.ZipFile(tmp_path/f"sample_{y}.zip", "w") as z:
            for k in ("orig", "perf"): z.write(folder/f"sample_{k}_{y}.txt", f"sample_{k}_{y}.txt")
    (tmp_path/"hpi.csv").write_text((folder/"hpi.csv").read_text())
    pd.testing.assert_frame_equal(models.training_rows(built(folder)[0]), models.training_rows(built(tmp_path)[0]))

def test_ltv_uses_the_index_of_the_quarter_before(folder):
    con, *_ = built(folder)
    r = con.execute("SELECT p.*, o.first_pay FROM panel_all p JOIN orig o USING(loan_id) WHERE age>20 ORDER BY loan_id, period LIMIT 1").df().iloc[0]
    ix = lambda d: next(v for s, y, q, v in load.read_hpi(folder/"hpi.csv") if (s, y, q) == (r.state, d.year, d.quarter))
    close, now = pd.Timestamp(r.first_pay) - pd.DateOffset(months=2), pd.Timestamp(r.period) - pd.DateOffset(months=3)
    assert r.cltv == pytest.approx(r.upb / (r.orig_upb / (r.oltv/100)) * 100 * ix(close) / ix(now), rel=1e-6)

def test_training_and_benchmarks_use_no_later_outcome(folder):
    con, *_ = built(folder)
    assert models.training_rows(con).period.max() < pd.Timestamp(CFG["train_end"])
    assert validate.snapshot(con, "2010-12-01")[0] is None     # outcome not known yet

def test_current_factors_start_low(folder):
    tr = models.training_rows(built(folder)[0]); md, mp = models.fit_hazards(tr); d, p = models.current_factors(tr, md, mp, prior=1.)
    assert d[0] < .5 and d[1] < .5 and len(d) == len(p) == 24

def test_real_files_need_house_prices(folder, tmp_path):
    copy(folder, tmp_path, lambda n, t: t.replace("SYN", "F"))
    with pytest.raises(SystemExit, match="house price"): load.build(tmp_path, CFG)

def test_champion_rule():
    m = dict(auc_model=.75, auc_boost=.78, oe_default=1.2, oe_default_boost=1.1)
    assert validate.champion(m) == "boosting" and validate.champion(m | dict(auc_boost=.765)) == validate.champion(m | dict(oe_default_boost=1.4)) == "logistic"

def test_update_uses_only_past_data(folder, monkeypatch, tmp_path):
    from mlh import update
    db = tmp_path/"t.duckdb"
    con, *_ = load.build(folder, CFG | dict(train_end="2010-06-01"), folder/"hpi.csv", db=str(db))
    T = update.Trainer(con)
    assert T.d.event[T.rows("2008-12-01")].max() == pd.Timestamp("2008-12-01")
    assert T.d.event[T.rows("2008-12-01", 24)].min() == pd.Timestamp("2007-01-01")
    d = con.execute("SELECT * FROM snap_rows WHERE period=DATE '2008-12-01' ORDER BY loan_id").df()
    M = {k: T.candidate(k, "2008-12-01") for k in update.ORDER}
    before = update.forecast(d, M, T.prepay, np.ones(24), 12)
    late = T.d.event > pd.Timestamp("2008-12-01")            # change the future: no candidate may move
    T.d.loc[late, "d"] = 1 - T.d.loc[late, "d"]
    after = update.forecast(d, {k: T.candidate(k, "2008-12-01") for k in update.ORDER}, T.prepay, np.ones(24), 12)
    for k in update.ORDER: assert np.allclose(before[k], after[k])

def test_forecast_matches_the_valuation_engine(folder):
    from mlh import update
    from mlh.valuation import project, event_prob
    con, *_ = built(folder); tr = models.training_rows(con); md, mp = models.fit_hazards(tr); fd, fp = models.current_factors(tr, md, mp)
    d = validate.snapshot(con, "2008-12-01")[0]; zero = type("Z", (), {"predict": lambda s, x: 0.})()
    D, P, _ = project(d, md, mp, zero, horizon=12, factors=(fd, fp))
    assert np.allclose(event_prob(D, P, 12)[0], update.forecast(d, {"A": (md, fd)}, mp, fp, 12)["A"])

def test_unemployment_is_one_month_old():
    from mlh import update
    u = update.unemployment()
    assert u.u["2020-05-01"] == 14.8 and u.u_change["2020-05-01"] == pytest.approx(14.8 - 3.7) and u.u["2025-11-01"] == 4.4

def test_logit_is_fitted_to_the_best_answer():
    """Rare events with large weights: the case in which the scikit-learn default stops too early."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(4); x = pd.DataFrame(rng.standard_normal((40000, 3)), columns=list("abc")); x["d"] = x.a + .05*x.b
    y = (rng.random(40000) < 1/(1 + np.exp(5 - x.a))).astype(int); w = np.where(y == 1, 1., 33.)
    m = models.Logit().fit(x, y, w); z = m.sc.transform(x); p = m.predict(x)
    assert np.abs(z.T @ (w*(p - y)) + m.b).max() < 1e-3 and abs(np.sum(w*(p - y))) < 1e-3
    tight = LogisticRegression(solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(z, y, sample_weight=w)
    assert p == pytest.approx(tight.predict_proba(z)[:, 1], rel=1e-5)
