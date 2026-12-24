import duckdb, zipfile, pathlib, tempfile, json
from .layout import ORIG, PERF
SQL = pathlib.Path(__file__).parent.parent/"sql"/"build.sql"

def _files(folder, tmp):
    folder = pathlib.Path(folder); o, p = [], []
    for z in sorted(folder.glob("sample_*.zip")):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.endswith(".txt"): f.extract(n, tmp)
    allf = [*folder.rglob("*.txt"), *pathlib.Path(tmp).rglob("*.txt")]
    for f in sorted(allf):
        n = f.name.lower()
        if n.startswith(("sample_orig", "orig_")): o.append(str(f))
        elif n.startswith(("sample_perf", "perf_", "sample_svcg")): p.append(str(f))
    if not o or not p: raise SystemExit("No sample_orig / sample_perf files in %s" % folder)
    return o, p

def _read(con, files, cols, name):
    for f in files:                       # the column count is the first guard against a layout change
        with open(f) as h: n = h.readline().count("|") + 1
        if n != len(cols): raise ValueError(f"{f}: {n} columns, layout has {len(cols)}. Check the layout version.")
    names = "[" + ",".join(f"'{c}'" for c in cols) + "]"
    fl = "[" + ",".join(f"'{f}'" for f in files) + "]"
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_csv({fl}, delim='|', header=false, all_varchar=true, names={names}, quote='', nullstr='')")

def build(folder, db=":memory:", hpi_csv=None):
    con = duckdb.connect(db)
    with tempfile.TemporaryDirectory() as tmp:
        o, p = _files(folder, tmp)
        _read(con, o, ORIG, "raw_orig"); _read(con, p, PERF, "raw_perf")
    con.execute(SQL.read_text())
    synth = con.execute("SELECT bool_or(loan_id LIKE 'SYN%') FROM raw_orig").fetchone()[0]
    con.execute("CREATE OR REPLACE TABLE meta AS SELECT ? AS synthetic, ? AS hpi", [bool(synth), hpi_csv is not None])
    if hpi_csv:                          # state,period(YYYY-MM-01),hpi : value at t relative to closing
        con.execute(f"CREATE OR REPLACE TABLE hpi AS SELECT state, period::DATE period, hpi::DOUBLE hpi FROM read_csv('{hpi_csv}')")
        con.execute("""CREATE OR REPLACE TABLE panel AS SELECT p.*, CASE WHEN eltv IS NOT NULL THEN eltv
           WHEN a.hpi IS NOT NULL AND b.hpi IS NOT NULL THEN amort_ltv*b.hpi/a.hpi ELSE amort_ltv END cltv
           FROM panel p ASOF LEFT JOIN hpi a ON p.state=a.state AND p.period>=a.period
           ASOF LEFT JOIN hpi b ON p.state=b.state AND p.first_pay>=b.period""")
    else:
        con.execute("CREATE OR REPLACE TABLE panel AS SELECT *, coalesce(eltv, amort_ltv) cltv FROM panel")
    return con
