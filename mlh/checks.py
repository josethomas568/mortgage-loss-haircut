"""Data checks. hard = stop; soft = report. Counts are added over the vintage files."""
ONCE = [
    ("loan_id unique in origination", "hard", "SELECT count(*)-count(DISTINCT loan_id) FROM raw_orig"),
    ("note rate between 0 and 15", "hard", "SELECT count(*) FROM orig WHERE orig_rate IS NULL OR orig_rate<=0 OR orig_rate>15"),
    ("channel, occupancy and purpose codes are known", "hard", "SELECT count(*) FROM orig WHERE channel NOT IN ('R','B','C','T','9') OR occupancy NOT IN ('P','I','S','9') OR purpose NOT IN ('P','C','N','R','9')"),
    ("missing FICO", "soft", "SELECT count(*) FROM pop WHERE fico IS NULL"),
    ("missing DTI", "soft", "SELECT count(*) FROM pop WHERE dti IS NULL"),
]
DUP = ("one row per loan and month", "hard", "SELECT count(*) FROM (SELECT loan_id,period FROM raw_perf GROUP BY ALL HAVING count(*)>1)")
FILE = [
    ("performance loans exist in origination", "hard", "SELECT count(*) FROM events ANTI JOIN orig USING(loan_id)"),
    ("zero balance codes are known", "hard", "SELECT count(*) FROM perf WHERE zb IS NOT NULL AND zb NOT IN ('01','02','03','09','15','16','96')"),
    ("zero balance is the last row", "hard", "SELECT count(*) FROM events e JOIN perf p USING(loan_id) WHERE e.zb IS NOT NULL AND p.period>e.zb_date"),
    ("loan months have no gaps", "soft", "SELECT count(*) FROM perf WHERE nxt IS NOT NULL AND datediff('month', period, strptime(nxt||'01','%Y%m%d')::DATE)>1"),
    ("credit disposition without actual loss", "soft", "SELECT count(*) FROM perf WHERE zb IN ('02','03','09') AND actual_loss IS NULL"),
]
LOSS = """SELECT count(*), count(*) FILTER (abs(actual_loss-(zb_upb+coalesce(net_sale,0)+coalesce(dai,0)+coalesce(expenses,0)
  +coalesce(mi_rec,0)+coalesce(non_mi_rec,0)))>5), count(*) FILTER (actual_loss>0), count(*) FILTER (net_sale<0)
  FROM perf WHERE zb IN ('02','03','09') AND actual_loss IS NOT NULL AND zb_upb>0"""


class Tally:
    def __init__(self, con):
        self.rows = {n: [l, int(con.execute(q).fetchone()[0])] for n, l, q in ONCE}
        self.loss = [0, 0, 0, 0]

    def _count(self, con, item):
        n, level, q = item
        self.rows.setdefault(n, [level, 0])[1] += int(con.execute(q).fetchone()[0])

    def duplicates(self, con):
        self._count(con, DUP)

    def add(self, con):
        for item in FILE:
            self._count(con, item)
        self.loss = [a + int(b) for a, b in zip(self.loss, con.execute(LOSS).fetchone())]

    def finish(self, con, strict=True):
        n, off, pos, sale = self.loss
        # The official formula adds signed parts: losses and expenses positive, sale proceeds and recoveries negative.
        self.rows["actual loss differs from its parts by more than $5 (hard above 5%)"] = ["hard" if n and off / n > .05 else "soft", off]
        self.rows["loss sign: most losses positive and sale proceeds negative"] = ["hard", int(n > 0 and (pos / n < .5 or sale / n < .5))]
        age = con.execute("SELECT max(rate_age) FROM pool_rows WHERE period=(SELECT max(period) FROM pool_rows)").fetchone()[0]
        self.rows["months since the last new-loan rate at the pool date (hard above 3)"] = ["hard" if age is None or age > 3 else "soft", -1 if age is None else int(age)]
        ends = con.execute("SELECT count(DISTINCT last_period) FROM file_info").fetchone()[0]
        self.rows["vintage files with a different last month"] = ["soft", int(ends) - 1]
        self.rows["loan-months without a house price index"] = ["soft", int(con.execute("SELECT sum(not_indexed) FROM file_info").fetchone()[0])]
        out = [dict(check=k, level=l, count=c) for k, (l, c) in self.rows.items()]
        bad = [r for r in out if r["level"] == "hard" and r["count"]]
        if bad and strict:
            raise ValueError(f"Data checks failed: {bad}")
        return out


def exclusions(con):
    q = """SELECT count(*) loans, count(*) FILTER (amort<>'FRM') not_fixed, count(*) FILTER (io_flag='Y') interest_only,
      count(*) FILTER (harp='Y') harp, (SELECT count(*) FROM pop) kept, count(*) FILTER (oltv IS NULL) no_ltv FROM orig"""
    return con.execute(q).df().iloc[0].astype(int).to_dict()
