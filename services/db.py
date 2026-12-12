"""DuckDB access + semantic layer + KPI Health Index. All KPI values are computed from SQL in metrics.yml."""
from __future__ import annotations
import functools, json, threading
from pathlib import Path
import duckdb, numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"; OUT = ROOT / "output"
TABLES = ["finance","sales","marketing","operations","hr","customer"]
GRAIN_DAYS = {"day": 1, "week": 7, "month": 30, "quarter": 91}
GRAIN_SQL = {"day": "date", "week": "date_trunc('week',date)", "month": "date_trunc('month',date)", "quarter": "date_trunc('quarter',date)"}
_LOCK = threading.RLock()

def data_version() -> int: return sum(p.stat().st_mtime_ns for p in DATA.glob("*.csv"))
@functools.lru_cache(maxsize=1)
def metrics() -> dict: return {m["name"]: m for m in yaml.safe_load((ROOT/"semantic_layer/metrics.yml").read_text())["metrics"]}
def weights() -> dict: return json.loads((ROOT/"config/health_weights.json").read_text())
@functools.lru_cache(maxsize=2)
def _con(ver):
    c = duckdb.connect(":memory:")
    for t in TABLES: c.execute(f"create view {t} as select * from read_csv_auto('{(DATA/f'{t}.csv').as_posix()}')")
    return c
def q(sql: str) -> pd.DataFrame:
    with _LOCK: return _con(data_version()).execute(sql).df()
@functools.lru_cache(maxsize=1024)
def _period(ver, kpi, grain):
    m = metrics()[kpi]; return q(f"select {GRAIN_SQL[grain]} as period, {m['sql']} as value from {m['table']} group by 1 order by 1")
def series(kpi, grain="day") -> pd.DataFrame:
    d = _period(data_version(), kpi, grain).copy(); d["period"] = pd.to_datetime(d.period); return d
def last_date(): return pd.to_datetime(q("select max(date) d from finance").d[0])
def window(kpi, start, end):
    m = metrics()[kpi]; v = q(f"select {m['sql']} v from {m['table']} where date between '{pd.Timestamp(start).date()}' and '{pd.Timestamp(end).date()}'").v[0]
    return float(v) if v is not None and not pd.isna(v) else float("nan")
def clear_cache():
    _period.cache_clear(); _con.cache_clear(); metrics.cache_clear()
def target_for(kpi, grain="month"):
    m = metrics()[kpi]; t = m["target_value"]
    return t * GRAIN_DAYS[grain] / 30 if m["rollup"] in ("sum", "period_ratio") else t
def norm_score(a, t):
    """100 x (1 - min(1, |a-t|/|t|)); zero target handled safely."""
    if a is None or pd.isna(a): return float("nan")
    if t == 0: return 100.0 if a == 0 else 0.0
    return float(100 * (1 - min(1, abs(a - t) / abs(t))))
def attainment(a, t, direction):
    """Direction-aware attainment (1.0 = on target; >1 better than target)."""
    if pd.isna(a): return float("nan")
    if direction == "higher_better": return a / t if t > 0 else (1.0 if a >= t else 0.0)
    return t / a if a > 0 else 1.0
def band(s): return "Green" if s >= 75 else "Amber" if s >= 50 else "Red"
def _overall(df):
    w = weights(); dom = df.groupby("domain").score.mean(); ws = {d: w.get(d, 0) for d in dom.index}
    return float(sum(dom[d] * ws[d] for d in dom.index) / max(sum(ws.values()), 1e-9)), dom
def health(kpis=None, days=30):
    end = last_date(); start = end - pd.Timedelta(days=days - 1); rows = []
    for k, m in metrics().items():
        if kpis is not None and k not in kpis: continue
        a = window(k, start, end); t = target_for(k, "month"); rows.append(dict(kpi=k, display_name=m["display_name"], domain=m["owner_domain"], unit=m["unit"], actual=a, target=t,
            score=norm_score(a, t), attainment_pct=100 * attainment(a, t, m["direction"]), direction=m["direction"]))
    df = pd.DataFrame(rows); df["status"] = df.score.map(band)
    if df.empty: return 0.0, pd.DataFrame(), df
    o, dom = _overall(df); return o, dom.reset_index().rename(columns={"score": "domain_score"}), df
def health_monthly():
    parts = []
    end = last_date()
    for k, m in metrics().items():
        s = series(k, "month"); s = s[s.period + pd.offsets.MonthEnd(0) <= end]; s = s[s.period >= s.period.min() + pd.offsets.MonthBegin(1)] if s.period.min().day != 1 else s
        s = s.assign(kpi=k, domain=m["owner_domain"], score=[norm_score(a, target_for(k, "month")) for a in s.value]); parts.append(s)
    a = pd.concat(parts); first = a.groupby("period").size(); a = a[a.period.isin(first[first >= first.max()].index)]
    return pd.DataFrame([dict(month=p, health=_overall(g)[0]) for p, g in a.groupby("period")])
def persist_health():
    o, dom, df = health(); OUT.mkdir(exist_ok=True); df.assign(overall_index=o).to_csv(OUT / "kpi_health.csv", index=False); return o
def validate_health():
    hm = health_monthly(); out = {}
    for name in ("ebitda", "revenue"):
        s = series(name, "month").rename(columns={"period": "month", "value": name}); mm = hm.merge(s, on="month")
        out[f"corr_with_{name}"] = float(mm.health.corr(mm[name])); out["n_months"] = len(mm)
    out["target_met_0.70"] = bool(out["corr_with_ebitda"] >= .70)
    out["note"] = "Outcome = monthly EBITDA / revenue. EBITDA is itself inside the index, so this is a consistency check, not independent validation."
    (OUT / "health_validation.json").write_text(json.dumps(out, indent=2)); return out
