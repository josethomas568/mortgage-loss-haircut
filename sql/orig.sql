-- Origination data, all vintages. Codes for "not available" become NULL.
CREATE OR REPLACE TABLE orig AS
SELECT loan_id, strptime(first_pay||'01','%Y%m%d')::DATE AS first_pay,
  CASE WHEN TRY_CAST(fico AS INT) BETWEEN 300 AND 850 THEN CAST(fico AS INT) END AS fico,
  CASE WHEN TRY_CAST(mi_pct AS INT)<999 THEN CAST(mi_pct AS INT) END AS mi_pct,
  CASE WHEN TRY_CAST(units AS INT) BETWEEN 1 AND 4 THEN CAST(units AS INT) END AS units,
  occupancy, purpose, channel, state, amort, io_flag, harp,
  CASE WHEN TRY_CAST(oltv AS INT)<999 THEN CAST(oltv AS INT) END AS oltv,
  CASE WHEN TRY_CAST(dti AS INT)<999 THEN CAST(dti AS INT) END AS dti,
  CAST(orig_upb AS DOUBLE) orig_upb, TRY_CAST(orig_rate AS DOUBLE) orig_rate, CAST(orig_term AS INT) orig_term
FROM raw_orig;

CREATE OR REPLACE TABLE pop AS SELECT * FROM orig
WHERE amort='FRM' AND coalesce(io_flag,'N')<>'Y' AND coalesce(harp,'N')<>'Y' AND units IS NOT NULL AND orig_upb>0;

-- Market rate proxy: average note rate of new 30-year loans; closing is taken as two months before the first payment.
-- rate_age counts the months since the last month with new loans. A large value means a vintage file is missing.
CREATE OR REPLACE TABLE mkt AS
WITH m AS (SELECT (first_pay - INTERVAL 2 MONTH)::DATE rate_month, avg(orig_rate) r FROM orig
           WHERE orig_term BETWEEN 301 AND 360 AND amort='FRM' GROUP BY 1),
 cal AS (SELECT unnest(generate_series(DATE '1999-01-01', DATE '2040-12-01', INTERVAL 1 MONTH))::DATE period)
SELECT c.period, m.r AS mkt_rate, datediff('month', m.rate_month, c.period) rate_age FROM cal c ASOF LEFT JOIN m ON c.period>=m.rate_month;

-- House price index: value at closing uses the closing quarter; value at month t uses the index one quarter
-- before t's quarter, because an index is published after its quarter ends.
CREATE OR REPLACE TABLE hpi_q AS SELECT state, make_date(yr, 3*qtr-2, 1) AS q, hpi FROM hpi_raw;
CREATE OR REPLACE TABLE pop_v AS
SELECT o.*, year(o.first_pay - INTERVAL 1 MONTH) vintage, h.hpi AS hpi0
FROM pop o LEFT JOIN hpi_q h ON h.state=o.state AND h.q=date_trunc('quarter', o.first_pay - INTERVAL 2 MONTH);
