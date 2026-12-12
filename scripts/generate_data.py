"""Reproducible SYNTHETIC business data (24 months, daily, 6 domains). Not real company data."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def generate(seed=42, end="2026-12-08", days=730, out=None):
    out = Path(out or ROOT / "data"); out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed); d = pd.date_range(end=end, periods=days, freq="D"); n = days
    t = np.arange(n) / n; N = lambda s: rng.normal(1, s, n)
    dow = np.array([1.0, 1.02, 1.03, 1.02, 1.0, 0.78, 0.7])[d.dayofweek]
    q4 = np.where(d.month >= 10, 1.18, 1.0) * np.where(d.month == 3, 1.06, 1.0)
    ev = []
    def mark(i, table, kpi, kind): ev.append(dict(date=d[i].date(), table=table, kpi=kpi, kind=kind))
    # finance
    rev = 1.5e7 * (1 + .4 * t) * q4 * dow * N(.04); rev[170] *= .55; mark(170, "finance", "revenue", "revenue_drop")
    cogs = rev * (.44 + .02 * np.sin(t * 6) + .03 * t) * N(.01); cogs[250] *= 1.35; mark(250, "finance", "cogs", "cogs_spike")
    opex = 1.5e7 * .33 * (1 + .25 * t) * (1 + .02 * np.sin(np.arange(n) / 30)) * N(.02)
    ebitda = rev - cogs - opex
    cash = 1.2e9 + np.cumsum(ebitda * .55 - 2e6 * rng.random(n)); cash[330] *= .8; mark(330, "finance", "cash", "cash_dip")
    ar = pd.Series(rev).rolling(35, min_periods=1).sum().values * .9
    ap = pd.Series(cogs + opex).rolling(30, min_periods=1).sum().values * .8
    fin = pd.DataFrame(dict(date=d, revenue=rev, cogs=cogs, gross_margin=rev - cogs, opex=opex, ebitda=ebitda, cash=cash, accounts_receivable=ar, accounts_payable=ap))
    # sales
    closed = rng.poisson(14 * (1 + .3 * t) * q4); won = rng.binomial(closed, np.clip(.26 + .04 * t, 0, 1))
    book = won * np.clip(rng.normal(4.5e6 * (1 + .1 * t), 4e5, n), 1e6, None); book[410] *= .2; mark(410, "sales", "bookings", "bookings_drop")
    arr = pd.Series(rev).rolling(30, min_periods=1).mean().values * 365 * .82
    sal = pd.DataFrame(dict(date=d, bookings=book, deals_closed=closed, deals_won=won, pipeline=pd.Series(book).rolling(60, min_periods=1).sum().values * 2.8, arr=arr, churn_arr=arr * rng.normal(.00022, .00003, n)))
    # marketing (efficiency declines over time)
    spend = rev * .07 * N(.05); spend[470] *= 2.6; mark(470, "marketing", "marketing_spend", "overspend")
    base = rev * .07; mq = base / (9000 * (1 + .35 * t)) * N(.06); sq = mq * .34 * N(.05)
    mkt = pd.DataFrame(dict(date=d, spend=spend, spend_search=spend * .38, spend_social=spend * .27, spend_email=spend * .10, spend_events=spend * .25,
        impressions=spend / (110 * (1 + .25 * t)) * 1000, mqls=mq, sqls=sq, new_customers=sq * .18 * (1 - .15 * t) * N(.08), attributed_revenue=base * (4.3 - 1.1 * t) * N(.07) * q4))
    # operations
    orders = rng.poisson(2200 * (1 + .35 * t) * q4 * dow); ot = rng.binomial(orders, .94 - .01 * t); defects = rng.binomial(orders, .012)
    defects[540] *= 6; mark(540, "operations", "defect_rate_pct", "defect_spike"); ot[600] = (orders[600] * .6).astype(int); mark(600, "operations", "on_time_delivery_pct", "delivery_collapse")
    units = orders * rng.normal(3.1, .1, n)
    ops = pd.DataFrame(dict(date=d, orders=orders, on_time_orders=ot, defects=defects, units=units, total_cost=units * rng.normal(410, 15, n) * (1 + .04 * t), capacity=np.full(n, units.max() * 1.1)))
    # hr (engineering attrition spike days 440-470)
    hc = (np.linspace(1180, 1480, n) + rng.normal(0, 3, n)).round(); eng = rng.poisson(.28, n) + np.where((np.arange(n) > 440) & (np.arange(n) < 470), rng.poisson(1.1, n), 0)
    sale = rng.poisson(.22, n); sup = rng.poisson(.3, n); sup[700] += 18; mark(700, "hr", "attrition_pct", "mass_exit")
    spike = ((np.arange(n) > 440) & (np.arange(n) < 470)) * 8
    hr = pd.DataFrame(dict(date=d, headcount=hc, hires=rng.poisson(1.1, n), leavers_engineering=eng, leavers_sales=sale, leavers_support=sup, leavers=eng + sale + sup,
        enps=rng.normal(32, 2, n) - spike, time_to_hire_days=rng.normal(38, 3, n), training_hours=rng.poisson(260, n) * dow))
    # customer (NPS step-down after product change at day 500)
    drop = np.clip((np.arange(n) - 500) / 20, 0, 1) * 14; nps = rng.normal(52, 1.5, n) - drop; nps[650] -= 20; mark(650, "customer", "nps", "nps_crash")
    act = np.linspace(9800, 13200, n) + rng.normal(0, 20, n); tk = rng.poisson(300 * (1 + .2 * t)); sla = np.where(np.arange(n) > 500, .89, .93)
    cus = pd.DataFrame(dict(date=d, nps=nps, csat=rng.normal(4.3, .05, n) - drop / 60, active_customers=act, churned_customers=rng.poisson(act * .00045 * (1 + drop / 30)),
        tickets=tk, tickets_within_sla=rng.binomial(tk, sla), ltv=rng.normal(8.5e5 * (1 + .1 * t), 2e4, n)))
    for name, df in dict(finance=fin, sales=sal, marketing=mkt, operations=ops, hr=hr, customer=cus).items():
        df.to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.4f")
    pd.DataFrame(ev).to_csv(out / "anomaly_labels.csv", index=False)
    (out / "README_SYNTHETIC.txt").write_text("ALL FILES IN THIS FOLDER ARE SYNTHETIC DEMONSTRATION DATA generated by scripts/generate_data.py (seed 42).\n")

if __name__ == "__main__":
    generate(); print("data generated")
