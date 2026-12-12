"""Anomaly detection: rolling 30-day z-score (weekday-adjusted) + multivariate IsolationForest."""
import json, numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from services import db
OUT = db.OUT
def _matrix():
    W = pd.DataFrame({k: db.series(k, "day").set_index("period")["value"] for k in db.metrics()}).astype(float)
    f = W.groupby(W.index.dayofweek).transform("mean") / W.mean(); return W / f.replace(0, 1)  # remove weekly seasonality
def run(save=True):
    W = _matrix(); mu = W.rolling(30).mean().shift(1); sd = W.rolling(30).std().shift(1); Z = (W - mu) / sd.replace(0, np.nan)
    z = Z.stack().reset_index(); z.columns = ["date", "kpi", "score"]; z = z[z.score.abs() >= 2]
    z["method"] = "zscore"; z["severity"] = np.where(z.score.abs() >= 12, "High", np.where(z.score.abs() >= 8, "Medium", "Low"))
    Zn = Z.clip(-10, 10).fillna(0).iloc[30:]; iso = IsolationForest(n_estimators=300, contamination=.015, random_state=42).fit(Zn)
    s = -iso.score_samples(Zn); fl = pd.Series(s, index=Zn.index)[iso.predict(Zn) == -1]; rows = []
    hi, mid = fl.quantile(.66), fl.quantile(.33)
    for dt, sc in fl.items():
        k = Zn.loc[dt].abs().idxmax(); rows.append(dict(date=dt, kpi=k, score=float(Zn.loc[dt, k]), method="isolation_forest", severity="High" if abs(Zn.loc[dt, k]) >= 12 else "Medium" if abs(Zn.loc[dt, k]) >= 8 else "Low"))
    a = pd.concat([z, pd.DataFrame(rows)], ignore_index=True)
    a["value"] = [W.loc[d, k] if d in W.index else np.nan for d, k in zip(a.date, a.kpi)]; a["domain"] = a.kpi.map(lambda k: db.metrics()[k]["owner_domain"])
    C = W.iloc[-365:].corr(); rel = lambda k: ", ".join(f"{o} ({C.loc[k,o]:+.2f})" for o in C[k].drop(k).abs().sort_values(ascending=False).index[:3] if abs(C.loc[k, o]) >= .6)
    a["related_kpis"] = a.kpi.map(rel); a = a.sort_values("date", ascending=False)
    if save: OUT.mkdir(exist_ok=True); a.to_csv(OUT / "anomalies.csv", index=False)
    return a
def precision(a=None, tol=1):
    a = pd.read_csv(OUT / "anomalies.csv", parse_dates=["date"]) if a is None else a
    lab = pd.read_csv(db.DATA / "anomaly_labels.csv", parse_dates=["date"]); res = {}
    def prec(df):
        days = df.date.dt.normalize().unique(); tp = sum(any(abs((d - l).days) <= tol for l in lab.date) for d in days)
        rec = sum(any(abs((d - l).days) <= tol for d in days) for l in lab.date)
        return dict(flagged_days=len(days), true_positive_days=int(tp), precision=tp / len(days) if len(days) else float("nan"), recall=rec / len(lab))
    sev = a[a.severity.isin(["Medium", "High"])]
    res["medium_high_all_methods"] = prec(sev)
    for m in ["zscore", "isolation_forest"]: res[f"medium_high_{m}"] = prec(sev[sev.method == m])
    res["n_labelled_events"] = len(lab); res["target_precision_0.75_met"] = bool(res["medium_high_all_methods"]["precision"] >= .75)
    return res
def early_warning(a=None, lead=30):
    """Historical simulation: share of labelled events preceded (1..30 days) by a Medium/High flag on a KPI of the same domain."""
    a = pd.read_csv(OUT / "anomalies.csv", parse_dates=["date"]) if a is None else a
    lab = pd.read_csv(db.DATA / "anomaly_labels.csv", parse_dates=["date"]); hit = 0
    for _, r in lab.iterrows():
        dom = db.metrics()[r.kpi]["owner_domain"] if r.kpi in db.metrics() else r.table
        w = a[a.severity.isin(['Medium','High']) & (a.domain == dom) & (a.date < r.date) & (a.date >= r.date - pd.Timedelta(days=lead))]; hit += len(w) > 0
    out = dict(events=len(lab), events_with_prior_warning=int(hit), rate=hit / len(lab), note="Precursor flags are not guaranteed to be causal; synthetic one-day shocks have no built-in precursors, so a low rate is expected. NOT evidence that the 30-day early-warning objective is achieved.")
    (OUT / "early_warning_eval.json").write_text(json.dumps(out, indent=2)); return out
