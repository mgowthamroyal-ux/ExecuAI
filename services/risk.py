"""Risk Radar + mock peer benchmarks."""
import numpy as np, pandas as pd
from services import db
OUT = db.OUT
def level(s): return "Critical" if s >= 70 else "High" if s >= 50 else "Medium" if s >= 30 else "Low"
def run(save=True):
    _, _, h = db.health(); tr = pd.read_csv(OUT / "trends.csv").set_index("kpi"); an = pd.read_csv(OUT / "anomalies.csv", parse_dates=["date"]); w = db.weights(); end = db.last_date(); rows = []
    recent = an[(an.date >= end - pd.Timedelta(days=30)) & an.severity.isin(["Medium", "High"])]
    for _, r in h.iterrows():
        sf = max(0, 1 - r.attainment_pct / 100) * 100; d = tr.loc[r.kpi, "mom_pct"]; bad = (d < -2 and r.direction == "higher_better") or (d > 2 and r.direction == "lower_better")
        like = min(100, (35 if bad else 0) + 20 * len(recent[recent.kpi == r.kpi]) + (30 if tr.loc[r.kpi, "trajectory"] == "away from target" else 0))
        impact = min(100, 100 * w.get(r.domain, .1) * 4); score = min(100, .6 * sf + .25 * like + .15 * impact * (sf > 0))
        rows.append(dict(kpi=r.kpi, display_name=r.display_name, domain=r.domain, shortfall_pct=sf, likelihood=like, impact=impact, risk_score=score, severity=level(score), mom_pct=d, trajectory=tr.loc[r.kpi, "trajectory"]))
    df = pd.DataFrame(rows).sort_values("risk_score", ascending=False)
    if save: df.to_csv(OUT / "risk_radar.csv", index=False)
    return df
def benchmarks(save=True, n=500):
    _, _, h = db.health(); rng = np.random.default_rng(7); rows = []
    for _, r in h.iterrows():
        t = r.target; sd = abs(t) * .18 or 1; peers = rng.normal(t * rng.uniform(.9, 1.1), sd, n)
        better = (peers < r.actual).mean() if r.direction == "lower_better" else (peers > r.actual).mean(); pct = 100 * (1 - better)  # percentile rank (higher=better)
        q1, med, q3 = np.percentile(peers, [25, 50, 75]); pct = 100 * ((peers > r.actual).mean() if r.direction == "lower_better" else (peers < r.actual).mean())
        rows.append(dict(kpi=r.kpi, display_name=r.display_name, domain=r.domain, actual=r.actual, industry_median=med, p25=q1, p75=q3, percentile_rank=pct, quartile="Top quartile" if pct >= 75 else "Bottom quartile" if pct < 25 else "Middle", source="MOCK industry data (synthetic)"))
    df = pd.DataFrame(rows)
    if save: df.to_csv(OUT / "benchmarks.csv", index=False)
    return df
