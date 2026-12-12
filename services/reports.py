"""Executive summaries, board report PDF (ReportLab + charts), board deck JSON. Role-scoped, computed from data."""
import html, io, json, re, pandas as pd, plotly.graph_objects as go
from datetime import datetime
from reportlab.lib.pagesizes import A4; from reportlab.lib import colors; from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from services import db, rbac, llm
from components.ui import fmt
OUT = db.OUT; SS = getSampleStyleSheet(); H1 = ParagraphStyle("h", parent=SS["Heading2"], textColor=colors.HexColor("#2b2f8f"), spaceAfter=4); B = ParagraphStyle("b", parent=SS["BodyText"], fontSize=9, leading=12)
OWN = dict(finance="CFO", sales="CMO", marketing="CMO", operations="COO", hr="CHRO", customer="COO")
def _ctx(role):
    a = rbac.allowed_kpis(role); o, dom, h = db.health(a); tr = pd.read_csv(OUT / "trends.csv").set_index("kpi"); rk = pd.read_csv(OUT / "risk_radar.csv"); rk = rk[rk.kpi.isin(a)]; return o, dom, h.set_index("kpi"), tr, rk
def summary(role, period="weekly"):
    o, dom, h, tr, rk = _ctx(role); n = {"weekly": 5, "monthly": 6, "quarterly": 8}[period]; col = {"weekly": "wow_pct", "monthly": "mom_pct", "quarterly": "qoq_pct"}[period]
    pk = rbac.priority_for(role, n); worst = h.loc[h.status.eq("Red") | h.status.eq("Amber")].sort_values("score").head(1)
    head = f"{period.title()} headline: KPI Health Index at {o:.0f}/100 ({db.band(o)}); " + (f"{worst.iloc[0].display_name} is the biggest gap at {worst.iloc[0].attainment_pct:.0f}% of target." if len(worst) else "all tracked KPIs are on track.")
    L = [f"# ExecuAI {period.title()} Executive Summary", f"_Generated {datetime.now():%Y-%m-%d %H:%M} for role {role}. Synthetic demonstration data._", "", f"## Headline\n{head}", "", f"## {n} Key Metrics"]
    for k in pk: r = h.loc[k]; L.append(f"- **{r.display_name}**: {fmt(r.actual, r.unit)} vs target {fmt(r.target, r.unit)} ({r.attainment_pct:.0f}% attainment, {tr.loc[k, col]:+.1f}% {period[:-2] if period != 'weekly' else 'WoW'}) [{k}]")
    L += ["", "## Context", "Domain health scores (0-100): " + ", ".join(f"{r.domain} {r.domain_score:.0f}" for r in dom.itertuples()) + f". {int((h.status=='Red').sum())} KPIs are Red and {int((h.status=='Amber').sum())} Amber within your scope. Figures are computed from the semantic layer (DuckDB) over the last 30 days and compared with monthly targets; trend arrows use a 2% flat band. Risk scores combine target shortfall, momentum and recent anomalies."]
    L += ["", "## Top 3 Business Risks"]; top = rk.head(3)
    for r in top.itertuples(): L.append(f"- **{r.display_name}** ({r.severity}, risk score {r.risk_score:.0f}): {r.shortfall_pct:.0f}% shortfall vs target; MoM {r.mom_pct:+.1f}%; trajectory {r.trajectory}.")
    L += ["", "## 3 Recommended Actions"]; tl = ["within 7 days", "within 14 days", "within 30 days"]
    for r, t in zip(top.itertuples(), tl): L.append(f"- Address {r.display_name}: review drivers and agree a recovery plan. **Owner:** {OWN[r.domain]} · **Timeline:** {t}")
    md = "\n".join(L); mode = "demo"
    if llm.status()["live"]:
        t, mode = llm.generate("Write a 2-sentence executive commentary using only the numbers given.", md, role, "summary", ""); md += (f"\n\n## AI Commentary (live model)\n{t}" if mode == "live" and t else "")
    d = OUT / "executive_summaries"; d.mkdir(exist_ok=True, parents=True); stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); p = d / f"{period}_{role}_{stamp}.md"; p.write_text(md, encoding="utf-8")
    return md, mode, p
def _pdf_text(s) -> str:
    return re.sub(r"₹\s*", "INR ", str(s))
def _pdf_fmt(v, unit: str) -> str:
    return _pdf_text(fmt(v, unit))
def md_to_pdf(md, path):
    st = []
    for line in md.splitlines():
        raw = _pdf_text(line.lstrip("-# ").strip())
        esc = html.escape(raw, quote=False)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
        t = re.sub(r"(^|\s)_(.+?)_(?=\s|$|[.,;:])", r"\1<i>\2</i>", t)
        if line.startswith("# "): st.append(Paragraph(t, SS["Title"]))
        elif line.startswith("## "): st.append(Paragraph(t, H1))
        elif t: st.append(Paragraph(("• " if line.startswith("-") else "") + t, B))
    SimpleDocTemplate(str(path), pagesize=A4, topMargin=26, bottomMargin=26, title="ExecuAI Executive Summary", author="ExecuAI").build(st); return path
def chart_img(df, x, y, title):
    clean_title = _pdf_text(title)
    try:
        f = go.Figure(go.Scatter(x=df[x], y=df[y], mode="lines", line=dict(color="#6d5ae6"))); f.update_layout(title=clean_title, width=640, height=240, margin=dict(l=40, r=10, t=40, b=30), template="plotly_white")
        return Image(io.BytesIO(f.to_image(format="png")), width=460, height=170)
    except Exception:  # Kaleido needs Chrome; fall back to a native ReportLab chart
        from reportlab.graphics.shapes import Drawing, String; from reportlab.graphics.charts.lineplots import LinePlot
        d = Drawing(460, 170); lp = LinePlot(); lp.x, lp.y, lp.width, lp.height = 50, 20, 390, 120; lp.data = [list(enumerate(df[y].astype(float)))]; lp.lines[0].strokeColor = colors.HexColor("#6d5ae6"); lp.lines[0].strokeWidth = 2
        lp.xValueAxis.visible = False; lp.yValueAxis.labels.fontSize = 6; d.add(lp); d.add(String(50, 152, clean_title, fontSize=9)); return d
def board_report(role="CEO"):
    if role not in ("CEO", "Board", "Admin"): raise PermissionError("Board reports require CEO, Board or Admin")
    o, dom, h, tr, rk = _ctx(role); st = [Paragraph("ExecuAI Board Report", SS["Title"]), Paragraph(f"Generated {datetime.now():%d %b %Y} · Synthetic demonstration data · KPI Health Index {o:.0f}/100 ({db.band(o)})", B), Spacer(1, 8)]
    st += [Paragraph("Executive Summary", H1), Paragraph(f"The business tracks {len(h)} KPIs across six domains. {int((h.status=='Green').sum())} are Green, {int((h.status=='Amber').sum())} Amber and {int((h.status=='Red').sum())} Red against targets. Domain health: " + ", ".join(f"{r.domain} {r.domain_score:.0f}" for r in dom.itertuples()) + ".", B)]
    secs = [("Financial Performance", "finance", "revenue"), ("Sales and Growth", "sales", "bookings"), ("Marketing Performance", "marketing", "roas"), ("Operations", "operations", "on_time_delivery_pct"), ("People and Culture", "hr", "attrition_pct"), ("Customer Success", "customer", "nps")]
    for title, d, k in secs:
        ks = [x for x in h.index if h.loc[x, "domain"] == d][:4]; txt = "; ".join(f"{h.loc[x,'display_name']} {_pdf_fmt(h.loc[x,'actual'],h.loc[x,'unit'])} vs target {_pdf_fmt(h.loc[x,'target'],h.loc[x,'unit'])} ({h.loc[x,'attainment_pct']:.0f}%, MoM {tr.loc[x,'mom_pct']:+.1f}%)" for x in ks)
        sub = h.loc[ks]; best, worst = sub.attainment_pct.idxmax(), sub.attainment_pct.idxmin(); fc = pd.read_csv(OUT / "forecasts.csv"); f1 = fc[(fc.kpi == k) & (fc.block == "M+1")].iloc[0]; up = int((tr.loc[ks, "mom_pct"] > 2).sum())
        com = f"Commentary: {h.loc[best,'display_name']} is the strongest line at {sub.loc[best,'attainment_pct']:.0f}% of target, while {h.loc[worst,'display_name']} lags at {sub.loc[worst,'attainment_pct']:.0f}% and warrants management attention. {up} of {len(ks)} tracked KPIs rose by more than 2% month over month. The statistical forecast for {db.metrics()[k]['display_name']} over the next 30 days is {_pdf_fmt(f1.forecast, db.metrics()[k]['unit'])} (80% range {_pdf_fmt(f1.lower, db.metrics()[k]['unit'])} to {_pdf_fmt(f1.upper, db.metrics()[k]['unit'])}); forecasts are estimates, not commitments, and correlations noted elsewhere are associations rather than proven causes."
        st += [Paragraph(_pdf_text(title), H1), Paragraph(_pdf_text(txt) + ".", B), Paragraph(_pdf_text(com), B), chart_img(db.series(k, "month"), "period", "value", db.metrics()[k]["display_name"] + " (monthly)")]
    st += [PageBreak(), Paragraph("Top Three Risks", H1)] + [Paragraph(_pdf_text(f"<b>{r.display_name}</b> [{r.severity}] — shortfall {r.shortfall_pct:.0f}%, trajectory {r.trajectory}."), B) for r in rk.head(3).itertuples()]
    st += [Paragraph("Strategic Recommendations", H1)] + [Paragraph(_pdf_text(f"{i+1}. Recover {r.display_name}: assign {OWN[r.domain]} to present a plan within 30 days."), B) for i, r in enumerate(rk.head(3).itertuples())]
    pk = rbac.priority_for(role); rows = [["KPI", "Actual", "Target", "Attainment", "Status"]] + [[_pdf_text(h.loc[k, "display_name"]), _pdf_fmt(h.loc[k, "actual"], h.loc[k, "unit"]), _pdf_fmt(h.loc[k, "target"], h.loc[k, "unit"]), f"{h.loc[k,'attainment_pct']:.0f}%", h.loc[k, "status"]] for k in pk]
    t = Table(rows, repeatRows=1); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2f8f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .3, colors.grey)]))
    st += [Paragraph("Appendix: 15 Priority KPIs", H1), t]; d = OUT / "board_reports"; d.mkdir(exist_ok=True, parents=True); p = d / f"board_report_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    SimpleDocTemplate(str(p), pagesize=A4, topMargin=30, bottomMargin=30, title="ExecuAI Board Report", author="ExecuAI").build(st); return p
def board_deck(role="CEO"):
    o, dom, h, tr, rk = _ctx(role); sl = []
    def add(title, pts, chart, talk): sl.append(dict(slide=len(sl) + 1, title=title, key_points=pts[:3], recommended_chart=chart, speaker_talking_points=talk))
    add("ExecuAI Board Review", [f"KPI Health Index {o:.0f}/100", f"{len(h)} KPIs tracked", "Synthetic demonstration data"], "Gauge", "Open with the overall health index and scope.")
    add("Executive Summary", [f"{int((h.status=='Green').sum())} Green / {int((h.status=='Amber').sum())} Amber / {int((h.status=='Red').sum())} Red", f"Weakest domain: {dom.sort_values('domain_score').iloc[0].domain}", f"Strongest: {dom.sort_values('domain_score').iloc[-1].domain}"], "Stacked bar", "Summarise status mix and where to focus.")
    add("KPI Health by Domain", [f"{r.domain}: {r.domain_score:.0f}" for r in dom.itertuples()][:3], "Bar chart", "Walk through domain scores; weights are configurable.")
    for d, ch in [("finance", "Line chart"), ("sales", "Funnel"), ("marketing", "Line chart"), ("operations", "Bar chart"), ("hr", "Line chart"), ("customer", "Line chart")]:
        ks = [k for k in h.index if h.loc[k, "domain"] == d][:3]
        if ks: add(f"{d.title()} Performance", [f"{h.loc[k,'display_name']}: {fmt(h.loc[k,'actual'],h.loc[k,'unit'])} vs {fmt(h.loc[k,'target'],h.loc[k,'unit'])}" for k in ks], ch, f"Explain {d} attainment ({', '.join(f'{h.loc[k,chr(97)+chr(116)+chr(116)+chr(97)+chr(105)+chr(110)+chr(109)+chr(101)+chr(110)+chr(116)+chr(95)+chr(112)+chr(99)+chr(116)]:.0f}%' for k in ks)}) and drivers.")
    add("Top Risks", [f"{r.display_name} ({r.severity})" for r in rk.head(3).itertuples()], "Risk matrix", "Discuss likelihood and impact; mitigation owners.")
    fc = pd.read_csv(OUT / "forecasts.csv"); k0 = rbac.priority_for(role)[0]; f0 = fc[fc.kpi == k0]
    add("Forecast Outlook", [f"{db.metrics()[k0]['display_name']} M+1: {fmt(f0.forecast.iloc[0], db.metrics()[k0]['unit'])}", "Prophet forecasts with 80% intervals", "Holdout MAPE reported in appendix"], "Line with CI band", "Forecasts are statistical, not guarantees.")
    add("Strategic Recommendations", [f"Recover {r.display_name} ({OWN[r.domain]})" for r in rk.head(3).itertuples()], "Table", "Assign owners and 30-day timelines.")
    add("Decisions Requested", ["Approve recovery plans", "Confirm target changes", "Agree review cadence"], "None", "Close with explicit asks.")
    add("Q&A and Next Steps", ["Monthly KPI review", "Risk radar refresh weekly", "Re-forecast quarterly"], "None", "Invite questions.")
    p = OUT / "board_decks" / f"board_deck_{datetime.now():%Y%m%d_%H%M%S}.json"; p.parent.mkdir(exist_ok=True, parents=True); p.write_text(json.dumps(sl, indent=2), encoding="utf-8"); return sl, p
