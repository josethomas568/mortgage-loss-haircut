"""Data checks. hard = stop; soft = report."""
CHECKS = [
("loan_id unique in origination","hard","SELECT count(*)-count(DISTINCT loan_id) FROM raw_orig"),
("one row per loan and month","hard","SELECT count(*) FROM (SELECT loan_id,period FROM raw_perf GROUP BY ALL HAVING count(*)>1)"),
("performance loans exist in origination","hard","SELECT count(*) FROM (SELECT DISTINCT loan_id FROM raw_perf) p ANTI JOIN raw_orig o USING(loan_id)"),
("zero balance codes are known","hard","SELECT count(*) FROM perf WHERE zb IS NOT NULL AND zb NOT IN ('01','02','03','09','15','16','96')"),
("zero balance is the last row","hard","SELECT count(*) FROM events e JOIN perf p USING(loan_id) WHERE e.zb IS NOT NULL AND p.period>e.zb_date"),
("note rate between 0 and 15","hard","SELECT count(*) FROM orig WHERE orig_rate<=0 OR orig_rate>15"),
("channel, occupancy and purpose codes are known","hard","SELECT count(*) FROM orig WHERE channel NOT IN ('R','B','C','T','9') OR occupancy NOT IN ('P','I','S','9') OR purpose NOT IN ('P','C','N','R','9')"),
("actual loss equals its components (within $5)","soft","SELECT count(*) FROM perf WHERE actual_loss IS NOT NULL AND abs(actual_loss-(zb_upb+coalesce(net_sale,0)+coalesce(dai,0)+coalesce(expenses,0)+coalesce(mi_rec,0)+coalesce(non_mi_rec,0)))>5"),
("loan months have no gaps","soft","SELECT count(*) FROM (SELECT datediff('month',lag(period) OVER (PARTITION BY loan_id ORDER BY period),period) g FROM perf) WHERE g>1"),
("missing FICO","soft","SELECT count(*) FROM pop WHERE fico IS NULL"),
("missing DTI","soft","SELECT count(*) FROM pop WHERE dti IS NULL"),
("credit disposition without actual loss","soft","SELECT count(*) FROM perf WHERE zb IN ('02','03','09') AND actual_loss IS NULL"),
]
def run(con, strict=True):
    out = [dict(check=n, level=l, count=int(con.execute(q).fetchone()[0])) for n, l, q in CHECKS]
    bad = [r for r in out if r["level"] == "hard" and r["count"]]
    if bad and strict: raise ValueError("Data checks failed: %s" % bad)
    return out
def exclusions(con):
    q = """SELECT count(*) loans, count(*) FILTER (amort<>'FRM') not_fixed, count(*) FILTER (io_flag='Y') interest_only,
      count(*) FILTER (harp='Y') harp, (SELECT count(*) FROM pop) kept, count(*) FILTER (oltv IS NULL) no_ltv FROM orig"""
    return con.execute(q).df().iloc[0].astype(int).to_dict()
