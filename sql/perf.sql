-- Performance data of ONE vintage file. All loans of a file stay in that file, so each step is complete per file.
CREATE OR REPLACE TEMP TABLE perf AS
SELECT loan_id, strptime(period||'01','%Y%m%d')::DATE AS period, CAST(upb AS DOUBLE) upb,
  CASE WHEN trim(dq)='RA' THEN 99 ELSE TRY_CAST(dq AS INT) END AS dqn,
  CAST(age AS INT) age, CAST(rem_months AS INT) rem_months, lpad(nullif(trim(zb_code),''),2,'0') AS zb, TRY_CAST(rate AS DOUBLE) rate,
  CASE WHEN TRY_CAST(eltv AS INT)<999 THEN CAST(eltv AS INT) END AS eltv,
  TRY_CAST(actual_loss AS DOUBLE) actual_loss, TRY_CAST(zb_upb AS DOUBLE) zb_upb,
  TRY_CAST(net_sale AS DOUBLE) net_sale, TRY_CAST(mi_rec AS DOUBLE) mi_rec, TRY_CAST(non_mi_rec AS DOUBLE) non_mi_rec,
  TRY_CAST(expenses AS DOUBLE) expenses, TRY_CAST(dai AS DOUBLE) dai,
  lead(raw_perf.period) OVER (PARTITION BY loan_id ORDER BY raw_perf.period) AS nxt
FROM raw_perf;

-- One row per loan: first default, prepayment, liquidation.
CREATE OR REPLACE TEMP TABLE events AS
WITH a AS (SELECT loan_id, min(period) FILTER (WHERE dqn>=3 OR zb IN ('02','03','09')) d_date,
   max(period) FILTER (WHERE zb IS NOT NULL) zb_date, max(zb) zb, max(period) last_period,
   max(actual_loss) FILTER (WHERE zb IS NOT NULL) actual_loss, max(zb_upb) FILTER (WHERE zb IS NOT NULL) zb_upb
   FROM perf GROUP BY 1)
SELECT *, CASE WHEN zb='01' AND d_date IS NULL THEN zb_date END AS p_date,
  CASE WHEN zb IN ('02','03','09','15') AND d_date IS NOT NULL THEN zb_date END AS liq_date FROM a;

-- Loan-months at risk. Features at t; event in the next REPORTED month, so a gap in the file does not lose an event.
-- cltv has one definition in every period: amortized balance over the indexed original value.
CREATE OR REPLACE TEMP TABLE panel AS
SELECT p.loan_id, p.period, o.vintage, o.state, p.upb, p.dqn, p.age, p.rem_months, p.rate, m.mkt_rate, o.fico, o.dti, o.oltv, o.orig_upb,
  o.orig_term, o.units, o.occupancy, o.purpose, o.channel, coalesce(o.mi_pct,0) mi_pct,
  100*p.upb/(o.orig_upb/(o.oltv/100.0)) * coalesce(o.hpi0/h.hpi, 1) AS cltv, (o.hpi0/h.hpi) IS NOT NULL AS indexed, p.eltv, m.rate_age,
  (strptime(p.nxt||'01','%Y%m%d')::DATE = e.d_date) IS TRUE AS d_next,
  (strptime(p.nxt||'01','%Y%m%d')::DATE = e.p_date) IS TRUE AS p_next, p.nxt IS NOT NULL AS observed_next
FROM perf p JOIN pop_v o USING(loan_id) JOIN events e USING(loan_id) LEFT JOIN mkt m USING(period)
LEFT JOIN hpi_q h ON h.state=o.state AND h.q=date_trunc('quarter', p.period) - INTERVAL 3 MONTH
WHERE p.zb IS NULL AND p.upb>0 AND (e.d_date IS NULL OR p.period<e.d_date) AND o.oltv IS NOT NULL;
