"""Trends + 3-month forecasts (Prophet; statsmodels Holt-Winters fallback) with chronological holdout MAPE."""
import warnings, logging, numpy as np, pandas as pd
from joblib import Parallel, delayed
from services import db
OUT = db.OUT; warnings.filterwarnings("ignore"); logging.getLogger("cmdstanpy").setLevel(logging.ERROR); logging.getLogger("prophet").setLevel(logging.ERROR)
H = 90
def _fit_predict(s: pd.Series, h=H):
    df = pd.DataFrame({"ds": s.index, "y": s.values}); idx = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=h)
    try:
        from prophet import Prophet
        m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False, interval_width=.8).fit(df)
        p = m.predict(pd.DataFrame({"ds": idx})); return pd.DataFrame({"yhat": p.yhat.values, "lo": p.yhat_lower.values, "hi": p.yhat_upper.values}, index=idx), "prophet"
    except Exception:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        f = ExponentialSmoothing(s.values, trend="add", seasonal="add", seasonal_periods=7).fit(); y = f.forecast(h); sd = np.std(f.resid)
        return pd.DataFrame({"yhat": y, "lo": y - 1.28 * sd, "hi": y + 1.28 * sd}, index=idx), "holt_winters"
def _blocks(p, kpi):  # three consecutive 30-day blocks
    agg = "sum" if db.metrics()[kpi]["rollup"] in ("sum", "period_ratio") else "mean"
    return [getattr(p.iloc[i * 30:(i + 1) * 30], agg)() for i in range(3)]
def _one(kpi):
    s = db.series(kpi, "day").set_index("period")["value"].astype(float).interpolate().fillna(0)
    ho, _ = _fit_predict(s.iloc[:-H]); act = s.iloc[-H:]; a = _blocks(pd.DataFrame({"yhat": act.values, "lo": act.values, "hi": act.values}, index=act.index), kpi); f = _blocks(ho, kpi)
    mape = [abs(x["yhat"] - y["yhat"]) / abs(y["yhat"]) if abs(y["yhat"]) > 1e-9 else np.nan for x, y in zip(f, a)]
    fut, model = _fit_predict(s); rows = []
    for i in range(3):
        b = fut.iloc[i * 30:(i + 1) * 30]; agg = "sum" if db.metrics()[kpi]["rollup"] in ("sum", "period_ratio") else "mean"
        rows.append(dict(kpi=kpi, block=f"M+{i+1}", period_end=b.index[-1], forecast=getattr(b.yhat, agg)(), lower=getattr(b.lo, agg)(), upper=getattr(b.hi, agg)(), model=model))
    return rows, dict(kpi=kpi, domain=db.metrics()[kpi]["owner_domain"], mape=float(np.nanmean(mape)) if not np.all(np.isnan(mape)) else np.nan, model=model)
def run(save=True):
    res = Parallel(n_jobs=-1)(delayed(_one)(k) for k in db.metrics()); f = pd.DataFrame([r for rs, _ in res for r in rs]); ev = pd.DataFrame([e for _, e in res])
    ev["target"] = np.where(ev.domain == "finance", .10, .15); ev["meets_target"] = ev.mape < ev.target
    if save: OUT.mkdir(exist_ok=True); f.to_csv(OUT / "forecasts.csv", index=False); ev.to_csv(OUT / "forecast_eval.csv", index=False)
    return f, ev
def trends(save=True):
    end = db.last_date(); rows = []
    for k, m in db.metrics().items():
        r = dict(kpi=k, domain=m["owner_domain"])
        for lab, n in [("wow", 7), ("mom", 30), ("qoq", 90), ("yoy", 365)]:
            cur = db.window(k, end - pd.Timedelta(days=n - 1), end); prev = db.window(k, end - pd.Timedelta(days=2 * n - 1), end - pd.Timedelta(days=n))
            ch = (cur - prev) / abs(prev) * 100 if prev and not np.isnan(prev) else np.nan; r[f"{lab}_pct"] = ch
            r[f"{lab}_dir"] = "n/a" if np.isnan(ch) else "up" if ch > 2 else "down" if ch < -2 else "flat"
        t = db.target_for(k, "month"); now = db.norm_score(db.window(k, end - pd.Timedelta(days=29), end), t); prv = db.norm_score(db.window(k, end - pd.Timedelta(days=59), end - pd.Timedelta(days=30)), t)
        r["trajectory"] = "toward target" if now > prv + 1 else "away from target" if now < prv - 1 else "stable"; r["trajectory_score"] = float(np.clip(50 + (now - prv) * 2.5, 0, 100)); rows.append(r)
    df = pd.DataFrame(rows)
    if save: df.to_csv(OUT / "trends.csv", index=False)
    return df
