"""SYNTHETIC fixture in the official file layout. Loan IDs start with SYN. It tests the code; it says nothing about real mortgages."""
import numpy as np, pathlib, sys
from .layout import ORIG, PERF
ST = ["CA","TX","IN","MI","FL","NY"]

def _ym(i): return f"{i//12:04d}{i%12+1:02d}"

def mkt_rate(i):
    """Made-up market rate path, in percent, by month index."""
    y = i/12
    return float(np.interp(y, [1999,2003,2006,2012,2018,2021,2023,2026], [7.5,5.8,6.4,3.6,4.6,3.0,6.9,6.3]))

def hpi(state, i):
    """Made-up house price index by state and month index: boom, fall, recovery."""
    k = ST.index(state)
    return float(np.interp(i/12, [1999,2006.5,2011.5,2020,2022.5,2026.5], [100,185+5*k,125+4*k,205+3*k,285+3*k,300+3*k]))

def write_hpi(path):
    with open(path, "w") as f:
        for s in ST:
            for y in range(1998, 2027):
                for q in range(1, 5): f.write(f"{s},{y},{q},{hpi(s, y*12+3*q-3):.2f}\n")

def write(folder, per_vintage=400, years=range(2000, 2027), end=2026*12+2, seed=1, default_scale=1.0):
    rng = np.random.default_rng(seed); folder = pathlib.Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for y in years:
        o, p = [], []
        for k in range(per_vintage):
            lid = f"SYN{y%100:02d}{k:07d}"; fp = y*12+int(rng.integers(0, min(12, end-y*12+1))); n = 180 if rng.random() < .15 else 360
            fico = int(np.clip(rng.normal(735, 50), 580, 830)); oltv = int(np.clip(rng.normal(76, 14), 25, 97)); dti = int(np.clip(rng.normal(35, 9), 8, 60))
            upb0 = 1000*int(rng.integers(80, 500)); rate = round(mkt_rate(fp-2)+rng.normal(0, .3), 3); mi = 25 if oltv > 80 else 0
            d = dict.fromkeys(ORIG, ""); d.update(fico=fico if rng.random() > .01 else 9999, first_pay=_ym(fp), fthb="N", maturity=_ym(fp+n-1), msa="", mi_pct=mi, units=1, occupancy=rng.choice(["P","I","S"], p=[.88,.08,.04]),
              ocltv=oltv, dti=dti, orig_upb=upb0, oltv=oltv, orig_rate=rate, channel=rng.choice(["R","B","C"]), ppm="N", amort="FRM", state=rng.choice(ST), prop_type="SF", zip3="00000", loan_id=lid,
              purpose=rng.choice(["P","C","N"]), orig_term=n, borrowers=1, seller="SYNTHETIC", harp="", prop_val=9, io_flag="N", vantage=9999)
            o.append("|".join(str(d[c]) for c in ORIG))
            i = rate/1200; pay = upb0*i/(1-(1+i)**-n); b = upb0; dq = 0; done = False; back = 0; late = 0
            for a in range(0, min(n, end-fp+1)):
                t = fp+a; r = dict.fromkeys(PERF, ""); r.update(loan_id=lid, period=_ym(t), dq=dq, age=a, rem_months=n-a, rate=rate,
                         eltv=int(np.clip(100*b/(upb0/(oltv/100))*hpi(d["state"], fp-2)/hpi(d["state"], t), 1, 998)) if t >= 2017*12+3 else 999)
                if back:                                        # after default: cure or liquidate
                    back += 1; dq = min(back+2, 99); r["dq"] = dq
                    if back > 12 and rng.random() < .10:
                        ltv = b/(upb0/(oltv/100)); sale = -b*np.clip(rng.normal(.85/ltv*.75, .1), .3, 1.1); ex = .06*b; ai = b*i*back; mir = -mi/100*b
                        loss = b+sale+ex+ai+mir; r.update(upb=0, zb_code=rng.choice(["02","03","09"]), zb_date=_ym(t), mi_rec=round(mir,2), net_sale=round(sale,2), non_mi_rec=0, expenses=round(ex,2), dai=round(ai,2), zb_upb=round(b,2), actual_loss=round(loss,2)); done = True
                    elif rng.random() < .03: back = 0; dq = 0; r["dq"] = 0; r["upb"] = round(b, 2)
                    else: r["upb"] = round(b, 2)
                elif late:                                      # 30 or 60 days late: worse, or back to current
                    if rng.random() < .6: late += 1
                    else: late = 0
                    dq = late; r.update(dq=dq, upb=round(b, 2))
                    if late == 3: back = 1; late = 0
                else:
                    ltv = 100*b/(upb0/(oltv/100))*hpi(d["state"], fp-2)/hpi(d["state"], t); inc = rate-mkt_rate(t)
                    hd = default_scale*.007*np.exp(-.013*(fico-735)+.035*(ltv-75)+.02*(dti-35))*min(a/24, 1)
                    hp = .011*min(a/18, 1)*np.exp(.75*np.clip(inc, -1.5, 2)); u = rng.random()
                    if a and u < hd: late = 1; dq = 1; r.update(dq=1, upb=round(b, 2))
                    elif a and u < hd+hp: r.update(upb=0, zb_code="01", zb_date=_ym(t), zb_upb=round(b, 2)); done = True
                    else: b = max(b*(1+i)-pay, 0); r["upb"] = round(b, 2)
                    if not done and not back and b < 1: r.update(upb=0, zb_code="01", zb_date=_ym(t), zb_upb=0); done = True
                p.append("|".join(str(r[c]) for c in PERF))
                if done: break
        (folder/f"sample_orig_{y}.txt").write_text("\n".join(o)+"\n"); (folder/f"sample_perf_{y}.txt").write_text("\n".join(p)+"\n")
if __name__ == "__main__": write(sys.argv[1]); write_hpi(pathlib.Path(sys.argv[1])/"hpi.csv")
