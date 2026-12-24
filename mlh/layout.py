"""Field order of the July 2026 layout.
Checked on December 23, 2026 against the ordered field list in the official General User Guide (31 and 35 fields)."""
ORIG = """fico first_pay fthb maturity msa mi_pct units occupancy ocltv dti orig_upb oltv orig_rate channel ppm amort
state prop_type zip3 loan_id purpose orig_term borrowers seller super_conf pre_harp_id special_prog harp prop_val io_flag vantage""".split()
PERF = """loan_id period upb dq age rem_months defect_date mod_flag zb_code zb_date rate nib_upb last_paid mi_rec net_sale
non_mi_rec expenses legal maint taxes misc actual_loss cum_mod_cost step_flag deferral_flag eltv zb_upb dai disaster bap
cur_mod_cost ib_upb mi_cancel servicer cramdown""".split()
assert len(ORIG) == 31 and len(PERF) == 35
