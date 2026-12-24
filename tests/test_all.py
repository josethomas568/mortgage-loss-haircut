import json, pathlib, numpy as np, pandas as pd, pytest
from mlh import synth, load, checks, run, haircut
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
@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("s"); synth.write(f, per_vintage=60, years=range(2003, 2010), seed=2); return f
def test_checks_pass_on_clean_file(folder):
    con = load.build(folder); r = {x["check"]: x["count"] for x in checks.run(con)}; assert r["actual loss equals its components (within $5)"] == 0 and r["loan months have no gaps"] == 0
def test_planted_duplicate_is_caught(folder, tmp_path):
    for f in folder.glob("*.txt"): (tmp_path/f.name).write_text(f.read_text())
    g = next(tmp_path.glob("sample_perf_2005.txt")); t = g.read_text(); g.write_text(t+t.split("\n")[5]+"\n")
    with pytest.raises(ValueError, match="one row per loan"): checks.run(load.build(tmp_path))
def test_wrong_column_count_stops(folder, tmp_path):
    for f in folder.glob("*2005.txt"): (tmp_path/f.name).write_text(f.read_text().replace("\n", "|\n"))
    with pytest.raises(ValueError, match="columns"): load.build(tmp_path)
def test_panel_has_no_event_before_or_after(folder):
    con = load.build(folder)
    assert con.execute("SELECT count(*) FROM panel JOIN events USING(loan_id) WHERE panel.period>=d_date").fetchone()[0] == 0
    a = con.execute("SELECT sum(d_next::INT) FROM panel").fetchone()[0]; b = con.execute("SELECT count(*) FROM events WHERE d_date IS NOT NULL").fetchone()[0]; assert a == b
