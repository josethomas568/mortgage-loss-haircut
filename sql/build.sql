-- Typed tables. Codes for "not available" become NULL.
CREATE OR REPLACE TABLE orig AS
SELECT loan_id, strptime(first_pay||'01','%Y%m%d')::DATE AS first_pay,
  CASE WHEN TRY_CAST(fico AS INT) BETWEEN 300 AND 850 THEN CAST(fico AS INT) END AS fico,
  CASE WHEN TRY_CAST(mi_pct AS INT)<999 THEN CAST(mi_pct AS INT) END AS mi_pct,
  CASE WHEN TRY_CAST(units AS INT) BETWEEN 1 AND 4 THEN CAST(units AS INT) END AS units,
  occupancy, purpose, channel, state, prop_type, amort, io_flag, harp,
  CASE WHEN TRY_CAST(oltv AS INT)<999 THEN CAST(oltv AS INT) END AS oltv,
  CASE WHEN TRY_CAST(ocltv AS INT)<999 THEN CAST(ocltv AS INT) END AS ocltv,
  CASE WHEN TRY_CAST(dti AS INT)<999 THEN CAST(dti AS INT) END AS dti,
  CAST(orig_upb AS DOUBLE) orig_upb, CAST(orig_rate AS DOUBLE) orig_rate, CAST(orig_term AS INT) orig_term
FROM raw_orig;

CREATE OR REPLACE TABLE perf AS
SELECT loan_id, strptime(period||'01','%Y%m%d')::DATE AS period, CAST(upb AS DOUBLE) upb, dq,
  CASE WHEN dq='RA' THEN 99 ELSE TRY_CAST(dq AS INT) END AS dqn,
  CAST(age AS INT) age, CAST(rem_months AS INT) rem_months, lpad(nullif(trim(zb_code),''),2,'0') AS zb, TRY_CAST(rate AS DOUBLE) rate,
  CASE WHEN TRY_CAST(eltv AS INT)<999 THEN CAST(eltv AS INT) END AS eltv,
  TRY_CAST(actual_loss AS DOUBLE) actual_loss, TRY_CAST(zb_upb AS DOUBLE) zb_upb,
  TRY_CAST(net_sale AS DOUBLE) net_sale, TRY_CAST(mi_rec AS DOUBLE) mi_rec, TRY_CAST(non_mi_rec AS DOUBLE) non_mi_rec,
  TRY_CAST(expenses AS DOUBLE) expenses, TRY_CAST(dai AS DOUBLE) dai
FROM raw_perf;

CREATE OR REPLACE TABLE pop AS SELECT * FROM orig
WHERE amort='FRM' AND coalesce(io_flag,'N')<>'Y' AND coalesce(harp,'N')<>'Y' AND units IS NOT NULL AND orig_upb>0;

-- Market rate proxy: average note rate of new 30-year loans; closing is taken as two months before the first payment.
CREATE OR REPLACE TABLE mkt AS
WITH m AS (SELECT (first_pay - INTERVAL 2 MONTH)::DATE period, avg(orig_rate) r FROM orig WHERE orig_term BETWEEN 301 AND 360 AND amort='FRM' GROUP BY 1),
 cal AS (SELECT DISTINCT period FROM perf)
SELECT c.period, m.r AS mkt_rate FROM cal c ASOF LEFT JOIN m ON c.period>=m.period;

-- One row per loan: first default, prepayment, liquidation.
CREATE OR REPLACE TABLE events AS
WITH a AS (SELECT loan_id, min(period) FILTER (WHERE dqn>=3 OR zb IN ('02','03','09')) d_date,
   max(period) FILTER (WHERE zb IS NOT NULL) zb_date, max(zb) zb, max(period) last_period,
   max(actual_loss) FILTER (WHERE zb IS NOT NULL) actual_loss, max(zb_upb) FILTER (WHERE zb IS NOT NULL) zb_upb
   FROM perf GROUP BY 1)
SELECT *, CASE WHEN zb='01' AND d_date IS NULL THEN zb_date END AS p_date,
  CASE WHEN zb IN ('02','03','09','15') AND d_date IS NOT NULL THEN zb_date END AS liq_date FROM a;

-- Loan-months at risk. Features at t; event in the next reported month.
CREATE OR REPLACE TABLE panel AS
WITH p AS (SELECT p.*, e.d_date, e.p_date, e.last_period, o.* EXCLUDE (loan_id),
     year(o.first_pay - INTERVAL 1 MONTH) vintage, m.mkt_rate
   FROM perf p JOIN pop o USING(loan_id) JOIN events e USING(loan_id) LEFT JOIN mkt m USING(period)
   WHERE p.zb IS NULL AND p.upb>0 AND (e.d_date IS NULL OR p.period<e.d_date))
SELECT loan_id, period, vintage, state, upb, dqn, age, rem_months, rate, mkt_rate, fico, dti, oltv, orig_upb, orig_term, units, occupancy, purpose, channel, coalesce(mi_pct,0) mi_pct,
  first_pay, eltv,
  100*upb/(orig_upb/(oltv/100.0)) AS amort_ltv,
  CAST(d_date=(period+INTERVAL 1 MONTH) AS INT) IS TRUE AS d_next,
  CAST(p_date=(period+INTERVAL 1 MONTH) AS INT) IS TRUE AS p_next,
  last_period>period AS observed_next
FROM p WHERE oltv IS NOT NULL;
