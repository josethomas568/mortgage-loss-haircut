"""Reads one vintage file at a time and keeps only the rows that the models use, so memory does not grow with the data."""
import csv
import pathlib
import re
import shutil
import tempfile
import zipfile

import duckdb

from . import checks
from .layout import ORIG, PERF

SQL = pathlib.Path(__file__).parent.parent / "sql"
COLS = "loan_id,period,vintage,state,upb,dqn,age,rem_months,rate,mkt_rate,fico,dti,oltv,orig_upb,orig_term,units,occupancy,purpose,channel,mi_pct,cltv"
PCOLS = ",".join("p." + c for c in COLS.split(","))


def _members(folder):
    """[(source, member or None)] for origination and performance text files, inside zips or loose."""
    folder, o, p = pathlib.Path(folder), [], []
    items = [(z, n) for z in sorted(folder.glob("sample_*.zip")) for n in zipfile.ZipFile(z).namelist() if n.endswith(".txt")]
    items += [(f, None) for f in sorted(folder.rglob("*.txt"))]
    for src, n in items:
        name = pathlib.Path(n or src).name.lower()
        if name.startswith("sample_orig"):
            o.append((src, n))
        elif name.startswith(("sample_perf", "sample_svcg")):
            p.append((src, n))
    if not o or len(o) != len(p):
        raise SystemExit(f"{folder}: found {len(o)} origination and {len(p)} performance files")
    return o, p


def _read(con, src, member, cols, table, tmp, append=False):
    f = pathlib.Path(src)
    if member:
        # A new name for every file: DuckDB may cache file content by path, so a reused name can return old blocks.
        f = pathlib.Path(tmp) / pathlib.Path(member).name
        with zipfile.ZipFile(src) as z, z.open(member) as a, open(f, "wb") as b:
            shutil.copyfileobj(a, b, 1 << 20)
    with open(f, "rb") as h:
        lines, end = 0, b"\n"
        while block := h.read(1 << 22):
            lines, end = lines + block.count(b"\n"), block[-1:]
        lines += end != b"\n"
    with open(f) as h:                    # the column count is the first guard against a layout change
        n = h.readline().count("|") + 1
    if n != len(cols):
        raise ValueError(f"{member or src}: {n} columns, layout has {len(cols)}. Check the layout version.")
    names = "[" + ",".join(f"'{c}'" for c in cols) + "]"
    q = f"SELECT * FROM read_csv(?, delim='|', header=false, all_varchar=true, names={names}, quote='', nullstr='')"
    before = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] if append else 0
    con.execute(f"INSERT INTO {table} {q}" if append else f"CREATE OR REPLACE TEMP TABLE {table} AS {q}", [str(f)])
    got = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] - before
    if got != lines:
        raise ValueError(f"{member or src}: {lines} lines in the file, {got} rows loaded")
    if member:
        f.unlink()


def read_hpi(path):
    """FHFA all-transactions state file: state, year, quarter, index. A header row is allowed."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if len(r) >= 4 and re.fullmatch(r"[A-Z]{2}", r[0].strip()) and r[1].strip().isdigit():
                try:
                    rows.append((r[0].strip(), int(r[1]), int(r[2]), float(r[3])))
                except ValueError:
                    pass                  # a quarter without an index
    if not rows:
        raise ValueError(f"{path}: no rows in the form state,year,quarter,index")
    return rows


def build(folder, cfg, hpi_csv=None, db=":memory:", keep_panel=False):
    con = duckdb.connect(db)
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET enable_progress_bar=false")
    con.execute("SET enable_external_file_cache=false")
    if cfg.get("memory_limit"):
        con.execute(f"SET memory_limit='{cfg['memory_limit']}'")
    o, p = _members(folder)
    with tempfile.TemporaryDirectory(dir=cfg.get("tmp")) as tmp:
        for i, (s, m) in enumerate(o):
            _read(con, s, m, ORIG, "raw_orig", tmp, append=i > 0)
        synthetic = bool(con.execute("SELECT bool_or(loan_id LIKE 'SYN%') FROM raw_orig").fetchone()[0])
        if not hpi_csv and not synthetic:
            raise SystemExit("A real run needs the FHFA state house price file. See README.md.")
        con.execute("CREATE OR REPLACE TABLE hpi_raw(state VARCHAR, yr INT, qtr INT, hpi DOUBLE)")
        if hpi_csv:
            con.executemany("INSERT INTO hpi_raw VALUES (?,?,?,?)", read_hpi(hpi_csv))
        con.execute((SQL / "orig.sql").read_text())
        tally = checks.Tally(con)
        sql = (SQL / "perf.sql").read_text()
        k, dec = cfg["nonevent_keep"], "month(p.period)=12"
        out = {
            # all events, and a repeatable sample of non-events with weight 1/keep. `m`,`cur`: was the loan current m months ago?
            "train_rows": f"""WITH t AS (SELECT {PCOLS}, d_next::INT d, p_next::INT p, CASE WHEN d_next OR p_next THEN 1.0 ELSE {1 / k} END w,
                (hash(loan_id||period::VARCHAR||'m') % 24)::INT m FROM panel p WHERE observed_next AND period < DATE '{cfg['train_end']}'
                AND (d_next OR p_next OR hash(loan_id||period::VARCHAR) % 10000 < {int(k * 10000)}))
                SELECT t.*, coalesce(q.dqn=0, false) cur FROM t LEFT JOIN panel q ON q.loan_id=t.loan_id AND q.period=t.period - to_months(t.m)""",
            "snap_rows": f"""SELECT {PCOLS}, p.eltv, coalesce(e.d_date<=p.period+INTERVAL 12 MONTH,false)::INT d12,
                coalesce(e.p_date<=p.period+INTERVAL 12 MONTH,false)::INT p12, e.last_period>=p.period+INTERVAL 12 MONTH AS complete
                FROM panel p JOIN events e USING(loan_id) WHERE {dec} AND p.dqn=0""",
            "lgd_rows": f"""SELECT {PCOLS}, e.d_date, e.liq_date, e.actual_loss, e.zb_upb, e.last_period, datediff('month', e.d_date, e.liq_date) lag
                FROM events e JOIN panel p USING(loan_id) WHERE p.d_next""",
            "pool_rows": f"SELECT {PCOLS}, p.rate_age FROM panel p WHERE p.dqn=0 AND p.period=(SELECT max(period) FROM panel)",
            "file_info": "SELECT (SELECT max(period) FROM perf) last_period, count(*) panel_rows, count(*) FILTER (NOT indexed) not_indexed FROM panel"}
        if keep_panel:                    # small test files only
            out |= {"panel_all": "SELECT * FROM panel", "events_all": "SELECT * FROM events"}
        for i, (s, m) in enumerate(p):
            _read(con, s, m, PERF, "raw_perf", tmp)
            tally.duplicates(con)
            con.execute(sql)
            tally.add(con)
            for t, q in out.items():
                con.execute(f"INSERT INTO {t} {q}" if i else f"CREATE OR REPLACE TABLE {t} AS {q}")
    con.execute("DROP TABLE raw_perf; DROP TABLE raw_orig; DROP TABLE perf; DROP TABLE panel; DROP TABLE events")
    return con, tally, synthetic
