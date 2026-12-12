"""What-If simulator (never mutates data) and Live Data Simulator (Inject New Day / reset)."""
import numpy as np, pandas as pd
from services import db
def baseline():
    end = db.last_date(); s, e = end - pd.Timedelta(days=29), end; g = lambda k: db.window(k, s, e)
    return dict(revenue=g("revenue"), gm_pct=g("gross_margin_pct") / 100, opex=g("opex"), spend=g("marketing_spend"), cash=g("cash_balance"), headcount=g("headcount"), cac=g("cac"), nps=g("nps"), ebitda=g("ebitda"))
def whatif(b, growth=0., price=0., gm_pp=0., opex=0., hc=0., cac=0., elasticity=-.6):
    """All inputs in percent. ASSUMPTIONS: price elasticity -0.6; personnel = 60% of opex; marketing spend scales with volume x CAC; NPS heuristic."""
    g, p, o, h, c = growth / 100, price / 100, opex / 100, hc / 100, cac / 100
    vol = (1 + g) * (1 + elasticity * p); rev = b["revenue"] * vol * (1 + p); gm = min(.95, 1 - (1 - b["gm_pct"]) / (1 + p) + gm_pp / 100)
    base_other = b["opex"] - b["spend"]; spend = b["spend"] * vol * (1 + c); op = base_other * (1 + o) * (1 + .6 * h) + spend; eb = rev * gm - op
    runway = float("inf") if eb >= 0 else b["cash"] / -eb; nps = b["nps"] - .2 * price - .05 * (-hc) * 1 + .05 * hc
    return dict(revenue=rev, gross_margin_pct=gm * 100, opex=op, ebitda=eb, cash_runway_months=runway, nps=nps)
TABLE_LEVELS = {"finance": ["cash", "accounts_receivable", "accounts_payable"], "sales": ["pipeline", "arr"], "hr": ["headcount"], "customer": ["active_customers"]}
def inject_day(seed=None):
    rng = np.random.default_rng(seed); out = {}
    for t in db.TABLES:
        f = db.DATA / f"{t}.csv"; df = pd.read_csv(f, parse_dates=["date"]); last = df.iloc[-1]; ref = df.iloc[-7]; new = {"date": last.date + pd.Timedelta(days=1)}
        for c in df.columns[1:]:
            lvl = c in TABLE_LEVELS.get(t, []) or c in ("capacity", "csat", "nps", "enps", "ltv", "time_to_hire_days")
            new[c] = last[c] * rng.normal(1, .003) if lvl else ref[c] * rng.normal(1, .04)
        if t == "finance": new["gross_margin"] = new["revenue"] - new["cogs"]; new["ebitda"] = new["gross_margin"] - new["opex"]; new["cash"] = last.cash + new["ebitda"] * .55
        if t == "sales": new["deals_won"] = min(round(new["deals_won"]), round(new["deals_closed"]))
        if t == "hr": new["leavers"] = new["leavers_engineering"] + new["leavers_sales"] + new["leavers_support"]
        for c in df.columns[1:]:
            if pd.api.types.is_integer_dtype(df[c]): new[c] = int(round(new[c]))
        out[t] = new
    if rng.random() < .2: out["operations"]["defects"] = int(out["operations"]["defects"] * 5)  # occasional shock
    for t, r in out.items():
        df = pd.read_csv(db.DATA / f"{t}.csv"); df.loc[len(df)] = {**r, "date": r["date"].strftime("%Y-%m-%d")}; df.to_csv(db.DATA / f"{t}.csv", index=False)
    return refresh()
def refresh():
    """Invalidate caches and recompute health, anomalies, trends, risks (forecasts retrained on demand)."""
    from services import anomaly, forecast, risk, rbac
    db.clear_cache(); rbac._frames.cache_clear(); h = db.persist_health(); a = anomaly.run(); forecast.trends(); risk.run(); risk.benchmarks()
    return dict(health=h, last_date=str(db.last_date().date()), anomalies=len(a))
def reset():
    import sys; sys.path.insert(0, str(db.ROOT)); from scripts.generate_data import generate
    generate(); return refresh()
