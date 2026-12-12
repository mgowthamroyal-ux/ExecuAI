import base64
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from components import ui
from services import anomaly, db, forecast, llm, qa, rbac, reports, risk, sim, sqlguard

st.set_page_config(
    page_title="ExecuAI · Spatial Executive Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OUT = db.OUT
if "role" not in st.session_state:
    st.session_state.update(role=None, user="", t0=0, dark=True, chat=[], page="CEO Cockpit", days=90, pending_qa=None, pending_es=None, es_error=None, login_pending=None, login_error=None, pending_op=None, op_results={}, op_errors={}, adm_notice=None)
for _k_init, _v_init in [("page", "CEO Cockpit"), ("days", 90), ("pending_qa", None), ("pending_es", None), ("es_error", None), ("login_pending", None), ("login_error", None), ("pending_op", None), ("op_results", {}), ("op_errors", {}), ("adm_notice", None)]:
    if _k_init not in st.session_state:
        st.session_state[_k_init] = _v_init

if st.session_state.role and time.time() - st.session_state.t0 > 3600:
    st.session_state.role = None
    for _k in ("pending_qa", "pending_es", "es_error", "sm", "br", "deck", "login_pending", "login_error", "pending_op", "op_results", "op_errors", "adm_notice"):
        st.session_state.pop(_k, None)
    st.session_state.chat = []
    st.warning("Session expired. Please sign in again.")

DARK = st.session_state.dark
ui.css(DARK)
T = ui.tpl(DARK)


def _clear_login_err():
    st.session_state.login_error = None


def login():
    pending_login = st.session_state.login_pending
    login_busy = pending_login is not None

    with st.container(key="auth_shell"):
        _, _, top_r = st.columns([5, 5, 1.4])
        with top_r:
            with ui.glass_panel("topbar_actions"):
                theme_icon = ":material/light_mode:" if DARK else ":material/dark_mode:"
                if st.button("Theme", icon=theme_icon, key="login_theme_btn", help="Toggle Light / Dark mode", **ui.W_BTN, disabled=login_busy):
                    st.session_state.dark = not st.session_state.dark
                    st.rerun()

        st.markdown(
            f"""
            <div style="text-align:center;margin-top:5vh;margin-bottom:1.4rem;">
                <div style="display:inline-flex;align-items:center;justify-content:center;margin-bottom:0.7rem;">
                    {ui.LOGO}
                </div>
                <div class="sp-eyebrow" style="margin-bottom:0.25rem;">EXECUAI SPATIAL INTELLIGENCE</div>
                <h1 style="font-size:2.2rem;font-weight:700;letter-spacing:-0.03em;margin:0;">ExecuAI Workspace</h1>
                <p style="opacity:0.80;font-size:0.92rem;margin-top:0.35rem;">
                    Enterprise KPI governance, forecasting &amp; executive decision support · synthetic demo data
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, c, _ = st.columns([1.05, 1.15, 1.05])
        with c:
            with ui.glass_panel("sglass_login"):
                ui.section_head("Executive Sign In", "Authenticate to open your role-scoped spatial workspace.")
                u = st.text_input(
                    "Username",
                    placeholder="ceo, cfo, cmo, coo, chro, board, analyst, admin",
                    key="login_user",
                    disabled=login_busy,
                    on_change=_clear_login_err,
                )
                p = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter password",
                    key="login_pass",
                    disabled=login_busy,
                    on_change=_clear_login_err,
                )

                status_slot = st.empty()
                if st.session_state.login_error and not login_busy:
                    status_slot.error(st.session_state.login_error)
                elif login_busy:
                    status_slot.markdown(ui.login_status_html("Verifying credentials...", tone="loading"), unsafe_allow_html=True)

                btn_label = "Signing in..." if login_busy else "Sign in"
                if st.button(btn_label, type="primary", **ui.W_BTN, disabled=login_busy, key="login_submit_btn"):
                    st.session_state.login_error = None
                    u_clean = (u or "").strip()
                    if not u_clean or not p:
                        st.session_state.login_error = "Please enter your username and password."
                        st.rerun()
                    else:
                        st.session_state.login_pending = {"u": u_clean, "p": p}
                        st.rerun()

                if login_busy:
                    r = rbac.authenticate(pending_login["u"], pending_login["p"])
                    if r:
                        status_slot.markdown(
                            ui.login_status_html("Login successful. Loading your dashboard...", tone="success"),
                            unsafe_allow_html=True,
                        )
                        for _k in ("pending_qa", "pending_es", "es_error", "sm", "br", "deck", "pending_op", "op_results", "op_errors", "adm_notice"):
                            st.session_state.pop(_k, None)
                        st.session_state.chat = []
                        st.session_state.update(
                            role=r,
                            user=pending_login["u"].lower(),
                            t0=time.time(),
                            page="CEO Cockpit",
                            login_pending=None,
                            login_error=None,
                        )
                        time.sleep(0.15)
                        st.rerun()
                    else:
                        st.session_state.login_pending = None
                        st.session_state.login_error = "Invalid username or password. Please try again."
                        status_slot.empty()
                        st.rerun()


if not st.session_state.role:
    login()
    st.stop()

role, user = st.session_state.role, st.session_state.user
allowed = rbac.allowed_kpis(role)
M = db.metrics()

if not (OUT / "kpi_health.csv").exists() or not (OUT / "forecasts.csv").exists() or not (OUT / "risk_radar.csv").exists():
    with st.spinner("First run: computing KPIs, anomalies, forecasts and risks…"):
        from scripts.run_pipeline import main
        main()


@st.cache_data(show_spinner=False)
def cached(ver, name, *a):
    return {
        "health": lambda: db.health(list(a[0])),
        "anom": lambda: pd.read_csv(OUT / "anomalies.csv", parse_dates=["date"]),
    }[name]()


ver = db.data_version()
LAST_DT = db.last_date()
pages = [
    "CEO Cockpit",
    "KPI Deep-Dive",
    "Anomalies",
    "Trends & Forecasts",
    "Ask ExecuAI",
    "Executive Summary",
    "Board Report",
    "Board Deck",
    "Risk & Benchmarks",
    "What-If Simulator",
] + (["Admin"] if role in rbac.ADMIN_ONLY else [])

if st.session_state.page not in pages:
    st.session_state.page = pages[0]

busy_qa = st.session_state.pending_qa is not None
busy_op = st.session_state.pending_op is not None
busy_any = busy_qa or busy_op or (st.session_state.pending_es is not None)

# Top Floating Pill Navigation Bar (matching reference)
with ui.glass_panel("spatial_topbar"):
    tb_l, tb_c, tb_r = st.columns([1.2, 2.2, 1.1], vertical_alignment="center")
    with tb_l:
        llm_s = llm.status()
        ai_tag = "Live AI" if llm_s["live"] else "Demo Mode"
        st.markdown(
            f"""
            <div class="topbar-brand">
                {ui.LOGO}
                <div>
                    <div class="topbar-title">EXECUAI</div>
                    <div class="topbar-sub">{role} Workspace · {ai_tag}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tb_c:
        with ui.glass_panel("topbar_search"):
            with st.form("topbar_search_form", clear_on_submit=True, enter_to_submit=True, border=False):
                sc_orb, sc_inp, sc_btn = st.columns([0.14, 0.74, 0.12], vertical_alignment="center")
                with sc_orb:
                    st.markdown(f'<div style="display:flex;align-items:center;justify-content:center;">{ui.ORB_SVG}</div>', unsafe_allow_html=True)
                with sc_inp:
                    quick_q = st.text_input(
                        "Quick AI Query",
                        placeholder="Show me what needs attention.",
                        label_visibility="collapsed",
                        key="topbar_ai_input",
                        disabled=busy_qa,
                    )
                with sc_btn:
                    go_q = st.form_submit_button("", icon=":material/search:", key="topbar_ai_submit", help="Ask ExecuAI", disabled=busy_qa)
                if go_q and quick_q.strip() and not busy_qa:
                    q_str = quick_q.strip()
                    st.session_state.chat.append(("user", q_str, None))
                    st.session_state.pending_qa = {"question": q_str, "idx": None}
                    st.session_state.page = "Ask ExecuAI"
                    st.rerun()

    with tb_r:
        with ui.glass_panel("topbar_actions"):
            a1, a2, a3, a4 = st.columns(4, vertical_alignment="center")
            with a1:
                with st.popover("", icon=":material/apps:", help="All workspace views"):
                    st.caption(f"Signed in as **{user}** ({role})")
                    for p_item in pages:
                        if st.button(
                            p_item,
                            icon=ui.NAV_ICONS.get(p_item, ":material/circle:"),
                            key=f"pop_nav_{p_item}",
                            **ui.W_BTN,
                            type="primary" if st.session_state.page == p_item else "secondary",
                        ):
                            st.session_state.page = p_item
                            st.rerun()
            with a2:
                theme_ico = ":material/light_mode:" if DARK else ":material/dark_mode:"
                if st.button("", icon=theme_ico, key="topbar_theme", help="Switch Light / Dark mode", **ui.W_BTN):
                    st.session_state.dark = not st.session_state.dark
                    st.rerun()
            with a3:
                if st.button("", icon=":material/notifications:", key="topbar_alerts", help="View Anomalies & Alerts", **ui.W_BTN):
                    st.session_state.page = "Anomalies"
                    st.rerun()
            with a4:
                if st.button("", icon=":material/logout:", key="topbar_signout", help=f"Sign out ({user})", **ui.W_BTN):
                    st.session_state.role = None
                    for _k in ("pending_qa", "pending_es", "es_error", "sm", "br", "deck", "login_pending", "login_error", "login_user", "login_pass", "pending_op", "op_results", "op_errors", "adm_notice"):
                        st.session_state.pop(_k, None)
                    st.session_state.chat = []
                    st.rerun()


def need(kp):
    if not kp:
        st.info("No KPIs available for your role.")
        st.stop()


def banner(mode):
    if mode != "live":
        msg = llm.DEMO_LABEL if mode == "demo" else "Live AI call failed — showing template output"
        st.markdown(f'<div class="banner">⚠ {msg}</div>', unsafe_allow_html=True)


def run_op(kind: str, fn):
    p_op = st.session_state.pending_op
    if p_op is not None and p_op.get("kind") == kind:
        slot = st.empty()
        slot.markdown(ui.loading_bubble_html(p_op["msg"]), unsafe_allow_html=True)
        try:
            st.session_state.op_results[kind] = fn(p_op.get("payload", {}))
            st.session_state.op_errors.pop(kind, None)
        except Exception as exc:
            st.session_state.op_errors[kind] = f"Operation failed: {exc}"
        finally:
            st.session_state.pending_op = None
        slot.empty()
        st.rerun()


# Spatial Split: Floating Vertical Icon Dock + Large Frosted-Glass Workspace
dock_col, ws_col = st.columns([0.075, 0.925], gap="medium")

with dock_col:
    with ui.glass_panel("spatial_dock"):
        for p_name in pages:
            is_active = st.session_state.page == p_name
            if st.button(
                "",
                icon=ui.NAV_ICONS.get(p_name, ":material/circle:"),
                key=f"nav_{p_name}",
                help=p_name,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.page = p_name
                st.rerun()

page = st.session_state.page

with ws_col:
    with ui.glass_panel("spatial_workspace"):
        if page == "CEO Cockpit":
            need(allowed)
            all_domains = sorted({M[k]["owner_domain"] for k in allowed})
            if "cockpit_depts" not in st.session_state or not set(st.session_state.cockpit_depts).issubset(set(all_domains)):
                st.session_state.cockpit_depts = all_domains

            hdr_l, hdr_r = st.columns([1.15, 1.25], vertical_alignment="center")
            with hdr_l:
                ui.page_header(
                    "Command Center",
                    "Revenue, KPI health, and what needs your attention.",
                    eyebrow=f"CEO COCKPIT · {role.upper()} SCOPE · UPDATED {LAST_DT:%d %b %Y}",
                )
            with hdr_r:
                with ui.glass_panel("seg_days"):
                    dc = st.columns(4)
                    for idx, d_opt in enumerate([30, 90, 180, 365]):
                        if dc[idx].button(
                            f"{d_opt} days",
                            key=f"seg_d_{d_opt}",
                            type="primary" if st.session_state.days == d_opt else "secondary",
                            **ui.W_BTN,
                        ):
                            st.session_state.days = d_opt
                            st.rerun()

            days = st.session_state.days
            f_c1, f_c2 = st.columns([3.2, 1], vertical_alignment="center")
            dept = f_c1.multiselect("Departments", all_domains, default=st.session_state.cockpit_depts, label_visibility="collapsed")
            st.session_state.cockpit_depts = dept
            ks = [k for k in allowed if M[k]["owner_domain"] in dept]
            need(ks)
            f_c2.markdown(
                f'<div style="text-align:right;"><span class="unit-chip">{len(ks)} active KPIs · synthetic data</span></div>',
                unsafe_allow_html=True,
            )

            o, dom, h = db.health(ks)
            pk = [k for k in rbac.priority_for(role) if k in ks]
            hh = h.set_index("kpi")
            tr_df = pd.read_csv(OUT / "trends.csv").set_index("kpi")

            # Hero Row (matching reference: Left large hero revenue card + Right 2x2 KPI cluster)
            hero_k = "revenue" if "revenue" in ks else pk[0]
            hr = hh.loc[hero_k]
            hero_mom = tr_df.loc[hero_k, "mom_pct"] if hero_k in tr_df.index else None

            # Pick 3 complementary sub-metrics for bottom strip inside hero card
            sub_candidates = [k for k in ["ebitda", "arr", "cash_balance", "gross_margin_pct", "bookings", "nps"] if k in ks and k != hero_k]
            for k_alt in pk:
                if k_alt != hero_k and k_alt not in sub_candidates:
                    sub_candidates.append(k_alt)
            sub_3 = sub_candidates[:3]

            # Pick 4 KPIs for 2x2 cluster
            cluster_candidates = [k for k in pk if k != hero_k and k not in sub_3]
            for k_alt in pk:
                if k_alt != hero_k and k_alt not in cluster_candidates:
                    cluster_candidates.append(k_alt)
            cluster_4 = cluster_candidates[:4]

            hero_l, hero_r = st.columns([1.02, 1.18], gap="medium")
            with hero_l:
                with ui.glass_panel("sglass_hero_primary"):
                    sub_html = "".join(
                        f'<div><div class="hero-sub-lbl">{hh.loc[sk, "display_name"]}</div>'
                        f'<div class="hero-sub-val">{ui.fmt(hh.loc[sk, "actual"], hh.loc[sk, "unit"])}</div></div>'
                        for sk in sub_3
                    )
                    st.markdown(
                        f"""
                        <div class="hero-top">
                            <span class="hero-label">{hr.display_name}</span>
                            <span class="unit-chip">{hr.unit}</span>
                        </div>
                        <div class="hero-val">{ui.fmt(hr.actual, hr.unit)}</div>
                        <div class="kpi-meta" style="margin-bottom:0.95rem;">
                            {ui.delta_pill(hero_mom, hr.direction)}
                            <span>vs prior month · {hr.attainment_pct:.0f}% target</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    cta1, cta2 = st.columns(2)
                    if cta1.button("View trends ↗", key="hero_trends_btn", type="primary", **ui.W_BTN):
                        st.session_state.page = "Trends & Forecasts"
                        st.rerun()
                    if cta2.button("View metrics →", key="hero_metrics_btn", type="secondary", **ui.W_BTN):
                        st.session_state.page = "KPI Deep-Dive"
                        st.rerun()

                    st.markdown(f'<div class="hero-sub-grid">{sub_html}</div>', unsafe_allow_html=True)

            with hero_r:
                with ui.glass_panel("sglass_hero_cluster"):
                    glyphs = ["⚡", "◈", "↘", "☰"]
                    row1 = st.columns(2, gap="small")
                    row2 = st.columns(2, gap="small")
                    grid_cols = [row1[0], row1[1], row2[0], row2[1]]
                    for idx, ck in enumerate(cluster_4):
                        cr = hh.loc[ck]
                        cmom = tr_df.loc[ck, "mom_pct"] if ck in tr_df.index else None
                        ui.spatial_kpi_tile(
                            grid_cols[idx],
                            cr.display_name,
                            cr.actual,
                            cr.unit,
                            cr.status,
                            cmom,
                            cr.direction,
                            cr.attainment_pct,
                            glyphs[idx % len(glyphs)],
                            DARK,
                            highlight=(idx == 0),
                            key_suffix=f"cluster_{ck}",
                        )

            # Row 2: Activity Chart + Health Index Capacity Card (matching reference bottom row)
            act_l, cap_r = st.columns([1.02, 1.18], gap="medium")
            with act_l:
                with ui.glass_panel("sglass_activity"):
                    fin_key = "revenue" if "revenue" in ks else pk[0]
                    fin_name = M[fin_key]["display_name"]
                    ui.section_head(f"{fin_name} activity", f"Completed monthly performance vs target · {days}-day context")
                    s_fin_raw = db.series(fin_key, "month")
                    s_fin, fin_note = ui.completed_period_series(s_fin_raw, M[fin_key]["rollup"], "month", LAST_DT)
                    f_fin = go.Figure(
                        [
                            go.Bar(x=s_fin.period, y=s_fin.value, name=fin_name, marker_color="#34d399"),
                            go.Scatter(
                                x=s_fin.period,
                                y=[db.target_for(fin_key)] * len(s_fin),
                                name="Target",
                                line=dict(color="#fbbf24", dash="dash", width=2),
                            ),
                        ]
                    )
                    ui.style_fig(f_fin, DARK, height=230)
                    st.plotly_chart(f_fin, **ui.W_CHART, config={"displayModeBar": False})
                    if fin_note:
                        st.caption(fin_note)

            with cap_r:
                with ui.glass_panel("sglass_capacity"):
                    g_cnt = int((h.status == "Green").sum())
                    a_cnt = int((h.status == "Amber").sum())
                    r_cnt = int((h.status == "Red").sum())
                    ui.section_head("KPI Health capacity", f"Weighted composite score across {len(dom)} domains")
                    st.markdown(
                        f"""
                        <div class="cap-bar-bg">
                            <div class="cap-bar-fill" style="width:{min(100.0, max(0.0, o)):.1f}%;"></div>
                        </div>
                        <div class="cap-foot">
                            <span><strong>{o:.1f}</strong> / 100 Health Index ({db.band(o)})</span>
                            <span>{g_cnt} Green · {a_cnt} Amber · {r_cnt} Red</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    f_dom = px.bar(
                        dom,
                        x="domain",
                        y="domain_score",
                        color="domain_score",
                        color_continuous_scale=["#f87171", "#fbbf24", "#34d399"],
                        range_color=[0, 100],
                    )
                    f_dom.update_traces(marker_line_width=0)
                    f_dom.update_layout(coloraxis_showscale=False)
                    ui.style_fig(f_dom, DARK, height=175)
                    st.plotly_chart(f_dom, **ui.W_CHART, config={"displayModeBar": False})

            # Priority KPIs Sparkline Matrix (all authorized priority KPIs)
            ui.section_head("Priority KPIs", f"30-day actuals & {days}-day trendlines across {len(pk)} priority KPIs")
            cols = st.columns(5)
            for i, k in enumerate(pk):
                r = hh.loc[k]
                sp = db.series(k, "day").value.tail(days).values
                ui.kpi_card(cols[i % 5], r.display_name, r.actual, r.unit, r.status, r.attainment_pct, sp, DARK)

            # Financial / Secondary KPI Chart + Health Gauge
            fin_l, fin_r = st.columns(2, gap="medium")
            sec_key = "ebitda" if "ebitda" in ks else (pk[1] if len(pk) > 1 else pk[0])
            with fin_l:
                with ui.glass_panel("sglass_cockpit_ebitda"):
                    sec_name = M[sec_key]["display_name"]
                    ui.section_head(f"{sec_name} vs Monthly Target", "Completed monthly trajectory against semantic target")
                    s_eb_raw = db.series(sec_key, "month")
                    s_eb, eb_note = ui.completed_period_series(s_eb_raw, M[sec_key]["rollup"], "month", LAST_DT)
                    f_eb = go.Figure(
                        [
                            go.Bar(x=s_eb.period, y=s_eb.value, name=sec_name, marker_color="#60a5fa"),
                            go.Scatter(
                                x=s_eb.period,
                                y=[db.target_for(sec_key)] * len(s_eb),
                                name="Target",
                                line=dict(color="#fbbf24", dash="dash", width=2),
                            ),
                        ]
                    )
                    ui.style_fig(f_eb, DARK, height=250)
                    st.plotly_chart(f_eb, **ui.W_CHART, key="cockpit_sec_chart")
                    if eb_note:
                        st.caption(eb_note)

            with fin_r:
                with ui.glass_panel("sglass_cockpit_gauge"):
                    ui.section_head("Health Index Gauge", "Composite domain-weighted score")
                    st.plotly_chart(ui.gauge(o, DARK), **ui.W_CHART, config={"displayModeBar": False}, key="cockpit_gauge_chart")

            # Risks & Anomalies
            rk_col, an_col = st.columns(2, gap="medium")
            with rk_col:
                with ui.glass_panel("sglass_cockpit_risk"):
                    ui.section_head("Business risk overview", "Top active risks in your role scope")
                    rk = pd.read_csv(OUT / "risk_radar.csv")
                    rk = rk[rk.kpi.isin(ks)]
                    st.dataframe(rk.head(5)[["display_name", "severity", "risk_score", "trajectory"]], hide_index=True, **ui.W_DF)

            with an_col:
                with ui.glass_panel("sglass_cockpit_anom"):
                    ui.section_head("Recent anomalies", "Medium & High severity statistical detections")
                    an = cached(ver, "anom")
                    an = an[an.kpi.isin(ks) & an.severity.isin(["Medium", "High"])].head(6)
                    st.dataframe(an[["date", "kpi", "severity", "score", "method"]], hide_index=True, **ui.W_DF)

            with ui.glass_panel("sglass_cockpit_summary"):
                ui.section_head("Weekly executive summary", "Role-scoped narrative briefing generated from DuckDB semantic metrics")
                if st.button("Generate weekly summary", type="primary", key="cockpit_wk_btn", disabled=busy_op):
                    st.session_state.op_errors.pop("cockpit_summary", None)
                    st.session_state.pending_op = {"kind": "cockpit_summary", "msg": "Generating executive summary...", "payload": {"role": role}}
                    st.rerun()
                run_op("cockpit_summary", lambda p: reports.summary(p["role"], "weekly"))
                if "cockpit_summary" in st.session_state.op_errors:
                    st.error(st.session_state.op_errors["cockpit_summary"])
                elif "cockpit_summary" in st.session_state.op_results:
                    md, mode, _ = st.session_state.op_results["cockpit_summary"]
                    banner(mode)
                    st.markdown(md)

        elif page == "KPI Deep-Dive":
            need(allowed)
            ui.page_header(
                "KPI Deep-Dive",
                "Granular time-series diagnostics, dimensional breakdowns, cross-metric correlations, and short-term forecasts.",
                eyebrow="DIAGNOSTIC ANALYTICS",
            )

            with ui.glass_panel("sglass_filter_dd"):
                c1, c2 = st.columns([1.4, 1])
                k = c1.selectbox("KPI", allowed, format_func=lambda x: M[x]["display_name"])
                m = M[k]
                g = c2.radio("Granularity", ["day", "week", "month", "quarter"], index=2, horizontal=True)

            s_raw = rbac.series(role, k, g, user)
            s, dd_note = ui.completed_period_series(s_raw, m["rollup"], g, LAST_DT)
            with ui.glass_panel("sglass_dd_trend"):
                f = go.Figure(
                    [
                        go.Scatter(
                            x=s.period,
                            y=s.value,
                            name="Actual",
                            line=dict(color="#34d399", width=2.5),
                            fill="tozeroy",
                            fillcolor="rgba(52, 211, 153, 0.12)",
                        ),
                        go.Scatter(
                            x=s.period,
                            y=[db.target_for(k, g)] * len(s),
                            name="Target",
                            line=dict(dash="dash", color="#fbbf24", width=2),
                        ),
                    ]
                )
                ui.style_fig(f, DARK, height=330, title=f"{m['display_name']} ({g.title()})")
                st.plotly_chart(f, **ui.W_CHART)
                if dd_note:
                    st.caption(dd_note)

            tr = pd.read_csv(OUT / "trends.csv").set_index("kpi").loc[k]
            m_l, m_r = st.columns([2, 1], gap="medium")
            with m_l:
                with ui.glass_panel("sglass_dd_momentum"):
                    ui.section_head("Period-over-Period Momentum", "Percentage change across rolling horizons")
                    st.dataframe(
                        pd.DataFrame({"WoW": [tr.wow_pct], "MoM": [tr.mom_pct], "QoQ": [tr.qoq_pct], "YoY": [tr.yoy_pct]})
                        .round(1)
                        .astype(str)
                        + "%",
                        hide_index=True,
                        **ui.W_DF,
                    )
            with m_r:
                st.metric("Trajectory score (0-100)", f"{tr.trajectory_score:.0f}", tr.trajectory)

            b_l, b_r = st.columns(2, gap="medium")
            with b_l:
                with ui.glass_panel("sglass_dd_breakdown"):
                    ui.section_head("Dimensional Breakdown", "Segment distribution from semantic source")
                    dim = st.selectbox("Breakdown", m["dimensions"][:3] + m["dimensions"][3:])
                    raw = db.q(f"select date, {m['sql']} as v from {m['table']} group by 1")
                    raw["date"] = pd.to_datetime(raw.date)
                    if dim == "channel":
                        bd = db.q("select sum(spend_search) Search, sum(spend_social) Social, sum(spend_email) Email, sum(spend_events) Events from marketing").T.reset_index()
                        bd.columns = ["dimension", "value"]
                    elif dim == "department":
                        bd = db.q("select sum(leavers_engineering) Engineering, sum(leavers_sales) Sales, sum(leavers_support) Support from hr").T.reset_index()
                        bd.columns = ["dimension", "value"]
                    else:
                        raw["dimension"] = (
                            raw.date.dt.day_name()
                            if dim == "weekday"
                            else raw.date.dt.to_period(dim[0].upper() if dim == "quarter" else "M").astype(str)
                        )
                        bd = raw.groupby("dimension").v.mean().reset_index().rename(columns={"v": "value"})
                    f_bd = px.bar(bd, x="dimension", y="value", color_discrete_sequence=["#60a5fa"])
                    ui.style_fig(f_bd, DARK, height=290, title=f"By {dim}")
                    st.plotly_chart(f_bd, **ui.W_CHART)

            with b_r:
                with ui.glass_panel("sglass_dd_corr"):
                    ui.section_head("Correlation Matrix", "Weekly association (correlation ≠ causation)")
                    W = pd.DataFrame({x: db.series(x, "week").set_index("period").value for x in allowed}).iloc[:-1]
                    C = W.corr()
                    rel = C[k].drop(k).abs().sort_values(ascending=False).head(8).index
                    f_hm = px.imshow(
                        C.loc[[k, *rel], [k, *rel]].round(2),
                        text_auto=True,
                        color_continuous_scale="RdBu",
                        zmin=-1,
                        zmax=1,
                    )
                    ui.style_fig(f_hm, DARK, height=340, title="Top Correlated KPIs")
                    st.plotly_chart(f_hm, **ui.W_CHART)

            fc = pd.read_csv(OUT / "forecasts.csv")
            fc = fc[fc.kpi == k]
            f_l, f_r = st.columns([1.2, 1], gap="medium")
            with f_l:
                with ui.glass_panel("sglass_dd_fc"):
                    ui.section_head("3-Month Forecast", "30-day blocks with 80% prediction interval")
                    st.dataframe(ui.format_forecast_table(fc, m["unit"]), hide_index=True, **ui.W_DF)
            with f_r:
                with ui.glass_panel("sglass_dd_explain"):
                    ui.section_head("Executive Brief", "4-line data-grounded KPI explanation")
                    if st.button("Generate 4-line explanation", type="primary", key="dd_exp_btn", disabled=busy_op):
                        ch = tr.mom_pct
                        top3 = [(x, C.loc[k, x]) for x in rel[:3]]
                        _, _, hh = db.health([k])
                        r = hh.iloc[0]
                        tr_all = pd.read_csv(OUT / "trends.csv").set_index("kpi")
                        facts = (
                            f"1) What changed: {m['display_name']} is {ui.fmt(r.actual, m['unit'])} ({ch:+.1f}% MoM, {r.attainment_pct:.0f}% of target).\n"
                            f"2) Top associated factors (correlation, not proof of cause): "
                            + ", ".join(f"{M[x]['display_name']} (r={v:+.2f})" for x, v in top3)
                            + ".\n3) Related movements: "
                            + ", ".join(f"{M[x]['display_name']} {tr_all.loc[x,'mom_pct']:+.1f}% MoM" for x, _ in top3)
                            + f".\n4) Recommended action: {qa.ACTIONS[m['owner_domain']]}"
                        )
                        st.session_state.op_errors.pop("dd_explain", None)
                        st.session_state.pending_op = {"kind": "dd_explain", "msg": "ExecuAI is analysing your data...", "payload": {"kpi": k, "facts": facts, "role": role}}
                        st.rerun()

                    def _do_dd(p):
                        txt, mode = llm.generate("Rewrite as exactly four lines. Use only the numbers given. Do not claim causation.", p["facts"], p["role"], "drilldown", p["facts"])
                        (OUT / "drill_downs").mkdir(exist_ok=True)
                        (OUT / "drill_downs" / f"{p['kpi']}_{p['role']}.md").write_text(txt, encoding="utf-8")
                        return {"kpi": p["kpi"], "txt": txt, "mode": mode}

                    run_op("dd_explain", _do_dd)
                    if "dd_explain" in st.session_state.op_errors:
                        st.error(st.session_state.op_errors["dd_explain"])
                    elif st.session_state.op_results.get("dd_explain", {}).get("kpi") == k:
                        dd_res = st.session_state.op_results["dd_explain"]
                        banner(dd_res["mode"])
                        st.markdown(dd_res["txt"].replace("\n", "  \n"))

        elif page == "Anomalies":
            ui.page_header(
                "Anomaly Detection",
                "Dual-method statistical monitoring (Z-score & Isolation Forest) across authorized metrics.",
                eyebrow="EARLY WARNING SYSTEM",
            )
            an = cached(ver, "anom")
            an = an[an.kpi.isin(allowed)]

            with ui.glass_panel("sglass_filter_anom"):
                fc1, fc2 = st.columns(2)
                sv = fc1.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium"])
                mt = fc2.multiselect("Method", ["zscore", "isolation_forest"], default=["zscore", "isolation_forest"])

            d = an[an.severity.isin(sv) & an.method.isin(mt)]

            s1, s2, s3 = st.columns(3)
            s1.metric("Flagged Events", f"{len(d):,}")
            s2.metric("High Severity", f"{int((d.severity == 'High').sum()):,}")
            s3.metric("Medium Severity", f"{int((d.severity == 'Medium').sum()):,}")

            with ui.glass_panel("sglass_anom_table"):
                ui.section_head("Detected Anomalies", "Filtered events sorted by recency and severity")
                st.dataframe(
                    d[["date", "kpi", "domain", "severity", "score", "method", "related_kpis"]].head(300),
                    hide_index=True,
                    **ui.W_DF,
                )

            if len(d):
                with ui.glass_panel("sglass_anom_inspect"):
                    ui.section_head("Anomaly Inspector", "Inspect signal context and generate AI root-cause hypotheses")
                    i = st.selectbox(
                        "Inspect",
                        range(min(len(d), 50)),
                        format_func=lambda idx: f"{d.iloc[idx].date:%Y-%m-%d} · {d.iloc[idx].kpi} · {d.iloc[idx].severity}",
                    )
                    r = d.iloc[i]
                    s_anom = db.series(r.kpi, "day")
                    f = go.Figure(
                        go.Scatter(
                            x=s_anom.period,
                            y=s_anom.value,
                            name=r.kpi,
                            line=dict(color="#60a5fa", width=2),
                            fill="tozeroy",
                            fillcolor="rgba(96, 165, 250, 0.12)",
                        )
                    )
                    f.add_vline(x=r.date, line_color="#f87171", line_width=2, line_dash="dash")
                    ui.style_fig(f, DARK, height=300, title=f"{M.get(r.kpi, {}).get('display_name', r.kpi)} — Flagged {r.date:%d %b %Y}")
                    st.plotly_chart(f, **ui.W_CHART)

                    sig_id = f"{r.kpi}_{r.date:%Y-%m-%d}_{r.method}"
                    if st.button("Explain with AI", type="primary", key="anom_exp_btn", disabled=busy_op):
                        rel_val = "" if pd.isna(r.related_kpis) else str(r.related_kpis).strip()
                        if rel_val:
                            facts = f"{r.kpi} on {r.date:%Y-%m-%d}: z/score {r.score:+.1f} ({r.severity}, {r.method}). Related KPIs (|r|>=0.6): {rel_val}."
                            sys_msg = "Explain this anomaly, possible causes (hedged as association only) and recommended actions in <=80 words using only given data."
                            dm = f"{facts} Possible causes: see related KPIs (association only). Action: {qa.ACTIONS[r.domain]}"
                        else:
                            facts = f"{r.kpi} on {r.date:%Y-%m-%d}: z/score {r.score:+.1f} ({r.severity}, {r.method}). Related KPIs (|r|>=0.6): none available."
                            sys_msg = "No correlated KPI evidence is available. State clearly that the underlying cause is unknown from available metrics without speculating, and provide the recommended action in <=80 words using only given data."
                            dm = f"{facts} Underlying cause is unknown from available metrics (no correlated KPIs with |r| >= 0.6). Recommended action: {qa.ACTIONS[r.domain]}"
                        st.session_state.op_errors.pop("anom_explain", None)
                        st.session_state.pending_op = {
                            "kind": "anom_explain",
                            "msg": "ExecuAI is analysing your data...",
                            "payload": {"sig": sig_id, "sys": sys_msg, "facts": facts, "dm": dm, "role": role},
                        }
                        st.rerun()

                    run_op(
                        "anom_explain",
                        lambda p: {"sig": p["sig"], **dict(zip(("txt", "mode"), llm.generate(p["sys"], p["facts"], p["role"], "anomaly", p["dm"])))},
                    )
                    if "anom_explain" in st.session_state.op_errors:
                        st.error(st.session_state.op_errors["anom_explain"])
                    elif st.session_state.op_results.get("anom_explain", {}).get("sig") == sig_id:
                        an_res = st.session_state.op_results["anom_explain"]
                        banner(an_res["mode"])
                        st.markdown(an_res["txt"])

            ev = OUT / "anomaly_eval.json"
            if ev.exists():
                ev_data = json.loads(ev.read_text(encoding="utf-8"))
                m_all = ev_data.get("medium_high_all_methods", {})
                with ui.glass_panel("sglass_anom_eval"):
                    ui.section_head("Detection Evaluation (Synthetic Labelled Events)", f"Evaluated against {ev_data.get('n_labelled_events', 0)} synthetic shock events (±1 day tolerance)")
                    e1, e2, e3, e4 = st.columns(4)
                    e1.metric("Precision", f"{m_all.get('precision', 0.0) * 100:.1f}%")
                    e2.metric("Recall", f"{m_all.get('recall', 0.0) * 100:.1f}%")
                    e3.metric("Flagged Days", f"{m_all.get('flagged_days', 0)}")
                    e4.metric("True Positives", f"{m_all.get('true_positive_days', 0)} / {ev_data.get('n_labelled_events', 0)}")
                    ew_path = OUT / "early_warning_eval.json"
                    if ew_path.exists():
                        ew = json.loads(ew_path.read_text(encoding="utf-8"))
                        st.caption(f"30-day early-warning check: {ew.get('events_with_prior_warning', 0)}/{ew.get('events', 0)} prior flags ({ew.get('rate', 0.0) * 100:.0f}%) — not evidence of 30-day early warning on synthetic one-day shocks.")

        elif page == "Trends & Forecasts":
            ui.page_header(
                "Trends & Forecasts",
                "Multi-horizon momentum matrix and Prophet 90-day predictive outlook with 80% confidence intervals.",
                eyebrow="PREDICTIVE INTELLIGENCE",
            )
            tr = pd.read_csv(OUT / "trends.csv")
            tr = tr[tr.kpi.isin(allowed)]
            ar = {"up": "▲", "down": "▼", "flat": "▬", "n/a": "–"}
            v = tr.assign(
                WoW=tr.wow_pct.round(1).astype(str) + "% " + tr.wow_dir.map(ar),
                MoM=tr.mom_pct.round(1).astype(str) + "% " + tr.mom_dir.map(ar),
                QoQ=tr.qoq_pct.round(1).astype(str) + "% " + tr.qoq_dir.map(ar),
                YoY=tr.yoy_pct.round(1).astype(str) + "% " + tr.yoy_dir.map(ar),
            )

            with ui.glass_panel("sglass_tf_trends"):
                ui.section_head("KPI Momentum Matrix", "Rolling directional trends across authorized KPIs")
                st.dataframe(v[["kpi", "WoW", "MoM", "QoQ", "YoY", "trajectory"]], hide_index=True, **ui.W_DF)

            with ui.glass_panel("sglass_tf_forecast"):
                ui.section_head("3-Month Statistical Forecast", "Completed monthly actuals and projected 30-day blocks")
                k = st.selectbox("Forecast KPI", allowed, format_func=lambda x: M[x]["display_name"])
                s_fc_raw = db.series(k, "month")
                s_fc, fc_note = ui.completed_period_series(s_fc_raw, M[k]["rollup"], "month", LAST_DT)
                f_df = pd.read_csv(OUT / "forecasts.csv")
                f_df = f_df[f_df.kpi == k]
                fig = go.Figure(
                    [
                        go.Scatter(x=s_fc.period, y=s_fc.value, name="History", line=dict(color="#60a5fa", width=2.4)),
                        go.Scatter(
                            x=pd.to_datetime(f_df.period_end),
                            y=f_df.forecast,
                            name="Forecast",
                            line=dict(color="#34d399", width=2.5, dash="dot"),
                        ),
                        go.Scatter(x=pd.to_datetime(f_df.period_end), y=f_df.upper, line=dict(width=0), showlegend=False),
                        go.Scatter(
                            x=pd.to_datetime(f_df.period_end),
                            y=f_df.lower,
                            fill="tonexty",
                            fillcolor="rgba(52, 211, 153, 0.16)",
                            line=dict(width=0),
                            name="80% CI",
                        ),
                    ]
                )
                ui.style_fig(fig, DARK, height=350, title=f"{M[k]['display_name']} — 90-Day Outlook")
                st.plotly_chart(fig, **ui.W_CHART)
                if fc_note:
                    st.caption(fc_note)
                st.dataframe(ui.format_forecast_table(f_df, M[k]["unit"]), hide_index=True, **ui.W_DF)

            ev = pd.read_csv(OUT / "forecast_eval.csv")
            with ui.glass_panel("sglass_tf_eval"):
                ui.section_head("Backtest Accuracy", f"Chronological 90-day holdout MAPE for {M[k]['display_name']}: {ev[ev.kpi == k].mape.iloc[0] * 100:.2f}%")
                ev_disp = ev[ev.kpi.isin(allowed)].assign(
                    mape=ev.mape.map(lambda x: f"{x * 100:,.2f}%"),
                    target=ev.target.map(lambda x: f"{x * 100:,.2f}%"),
                ).rename(columns={"kpi": "KPI", "domain": "Domain", "mape": "Holdout MAPE", "model": "Model", "target": "Target", "meets_target": "Meets Target"})
                st.dataframe(ev_disp, hide_index=True, **ui.W_DF)

        elif page == "Ask ExecuAI":
            ui.page_header(
                "ExecuAI Assistant",
                "Role-scoped conversational BI powered by deterministic semantic-layer tools and read-only SQL.",
                eyebrow="CONVERSATIONAL ANALYTICS",
            )
            banner("live" if llm.status()["live"] else "demo")

            sug = [
                "What happened to gross margin in Q3?",
                "Why did revenue decrease?",
                "Which department is underperforming?",
                "What are our biggest business risks?",
                "Forecast revenue for the next three months",
                "Compare marketing performance with sales performance",
            ]
            with ui.glass_panel("sglass_qa_prompts"):
                hd_l, hd_r = st.columns([3, 1])
                hd_l.markdown('<div class="sec-title">Suggested Executive Queries</div><div class="sec-sub">Click any prompt to query live role-scoped data</div>', unsafe_allow_html=True)
                if hd_r.button("Clear chat", icon=":material/delete_sweep:", **ui.W_BTN, disabled=busy_qa):
                    st.session_state.chat = []
                    st.rerun()
                cc = st.columns(3)
                pick = None
                for i, q_txt in enumerate(sug):
                    if cc[i % 3].button(q_txt, key=f"s{i}", **ui.W_BTN, disabled=busy_qa):
                        pick = q_txt

            inp = st.chat_input("Ask about your KPIs…", disabled=busy_qa, key="qa_chat_input") or pick
            if inp and inp.strip() and not busy_qa:
                q_str = inp.strip()
                st.session_state.chat.append(("user", q_str, None))
                st.session_state.pending_qa = {"question": q_str, "idx": None}
                st.rerun()

            pending = st.session_state.pending_qa
            loader_slot = None

            for i, (who, q_txt, r) in enumerate(st.session_state.chat):
                with st.chat_message(who):
                    if who == "user":
                        st.write(q_txt)
                        continue
                    if pending is not None and pending.get("idx") == i:
                        loader_slot = st.empty()
                        loader_slot.markdown(ui.loading_bubble_html(), unsafe_allow_html=True)
                        continue
                    st.markdown(r["answer"])
                    if r["chart"]:
                        c_obj = r["chart"]
                        if c_obj["kind"] == "forecast":
                            fig_c = px.line(c_obj["df"], x="period_end", y=["forecast", "lower", "upper"])
                        elif c_obj["kind"] == "bar":
                            fig_c = px.bar(c_obj["df"], x=c_obj["x"], y=c_obj["y"], title=c_obj["title"])
                        else:
                            fig_c = px.line(c_obj["df"], x=c_obj["x"], y=c_obj["y"], title=c_obj["title"])
                        ui.style_fig(fig_c, DARK, height=290)
                        st.plotly_chart(fig_c, **ui.W_CHART, key=f"c{i}")
                    if r["sources"]:
                        st.caption("Sources: " + " | ".join(r["sources"]))
                    if r["sql"]:
                        st.code(r["sql"], language="sql")
                    if r["actions"]:
                        st.write("**Recommended actions:** " + " ".join(r["actions"]))
                    if st.button("Regenerate", key=f"r{i}", disabled=busy_qa):
                        st.session_state.pending_qa = {"question": q_txt, "idx": i}
                        st.rerun()

            if pending is not None and pending.get("idx") is None:
                with st.chat_message("assistant"):
                    loader_slot = st.empty()
                    loader_slot.markdown(ui.loading_bubble_html(), unsafe_allow_html=True)

            if pending is not None:
                try:
                    res = qa.ask(role, pending["question"], user)
                except Exception:
                    res = dict(
                        answer="Unable to complete analysis right now due to a service timeout or error. Please try again.",
                        mode="error",
                        sources=[],
                        sql=None,
                        chart=None,
                        actions=[],
                        denied=False,
                    )
                finally:
                    st.session_state.pending_qa = None
                if pending.get("idx") is None:
                    st.session_state.chat.append(("assistant", pending["question"], res))
                else:
                    st.session_state.chat[pending["idx"]] = ("assistant", pending["question"], res)
                if loader_slot is not None:
                    loader_slot.empty()
                st.rerun()

            if role in ("Analyst", "Admin", "CEO"):
                with st.expander("Secure SQL console (read-only, role-scoped: tables kpi_daily, kpi_monthly)"):
                    sql = st.text_area("SQL", "SELECT kpi, month, value FROM kpi_monthly ORDER BY month DESC")
                    if st.button("Run SQL", type="primary"):
                        try:
                            st.dataframe(sqlguard.run(role, sql, user), **ui.W_DF)
                        except Exception as e:
                            st.error(f"Rejected: {e}")

        elif page == "Executive Summary":
            ui.page_header(
                "Executive Summary Generator",
                "Automated periodic briefings with domain commentary, risk highlights, and exportable PDF/Markdown.",
                eyebrow="EXECUTIVE REPORTING",
            )
            busy_es = st.session_state.pending_es is not None
            with ui.glass_panel("sglass_es_ctrl"):
                c1, c2 = st.columns([2, 1], vertical_alignment="center")
                per = c1.radio("Reporting Period", ["weekly", "monthly", "quarterly"], horizontal=True, key="es_period", disabled=busy_es)
                if c2.button("Generate Summary", type="primary", **ui.W_BTN, key="es_gen_btn", disabled=busy_es):
                    st.session_state.pending_es = {"period": per, "role": role}
                    st.session_state.es_error = None
                    st.rerun()

            pending_es = st.session_state.pending_es
            if pending_es is not None:
                if pending_es.get("role") != role:
                    st.session_state.pending_es = None
                    st.rerun()
                with ui.glass_panel("sglass_es_doc"):
                    es_loader = st.empty()
                    es_loader.markdown(ui.loading_bubble_html("Generating executive summary..."), unsafe_allow_html=True)
                try:
                    md, mode, p_path = reports.summary(role, pending_es["period"])
                    pdfp = Path(reports.md_to_pdf(md, str(p_path).replace(".md", ".pdf")))
                    st.session_state.sm = {
                        "md": md,
                        "mode": mode,
                        "path": p_path,
                        "pdf_path": pdfp,
                        "pdf_bytes": pdfp.read_bytes(),
                        "role": role,
                        "period": pending_es["period"],
                    }
                except Exception as exc:
                    st.session_state.es_error = f"Unable to generate executive summary: {exc}"
                finally:
                    st.session_state.pending_es = None
                es_loader.empty()
                st.rerun()

            if st.session_state.es_error:
                st.error(st.session_state.es_error)

            sm = st.session_state.get("sm")
            if isinstance(sm, dict) and sm.get("role") == role and not busy_es:
                banner(sm["mode"])
                with ui.glass_panel("sglass_es_doc"):
                    st.markdown(sm["md"])
                    st.caption(f"{len(sm['md'].split())} words · {sm['period'].title()} briefing · saved to {sm['path']}")
                    c1, c2 = st.columns(2)
                    c1.download_button("Download Markdown", sm["md"], file_name=sm["path"].name, mime="text/markdown", **ui.W_DL, key="es_dl_md")
                    c2.download_button("Download PDF", sm["pdf_bytes"], file_name=sm["pdf_path"].name, mime="application/pdf", **ui.W_DL, type="primary", key="es_dl_pdf")

        elif page == "Board Report":
            ui.page_header(
                "Board Report Generator",
                "Comprehensive multi-page board packet combining financial charts, domain commentary, and strategic actions.",
                eyebrow="BOARD GOVERNANCE",
            )
            if role not in ("CEO", "Board", "Admin"):
                st.error("Board reports are limited to CEO, Board and Admin roles.")
                rbac.log_security(user, role, "board_report", "page", "DENY")
                st.stop()

            with ui.glass_panel("sglass_br_ctrl"):
                ui.section_head("Generate Board Packet", "Compiles live metrics, Prophet outlook, and risk appendix into a formatted PDF.")
                if st.button("Generate PDF", type="primary", key="br_gen_btn", disabled=busy_op):
                    st.session_state.op_errors.pop("board_report", None)
                    st.session_state.pending_op = {"kind": "board_report", "msg": "Preparing board report...", "payload": {"role": role}}
                    st.rerun()
                run_op("board_report", lambda p: reports.board_report(p["role"]))

            if "board_report" in st.session_state.op_errors:
                st.error(st.session_state.op_errors["board_report"])
            elif "board_report" in st.session_state.op_results:
                st.session_state.br = st.session_state.op_results["board_report"]

            if "br" in st.session_state and not busy_op:
                data = Path(st.session_state.br).read_bytes()
                with ui.glass_panel("sglass_br_view"):
                    st.download_button("Download Board Report PDF", data, file_name=Path(st.session_state.br).name, mime="application/pdf", type="primary", key="br_dl_pdf")
                    st.markdown(
                        f'<iframe src="data:application/pdf;base64,{base64.b64encode(data).decode()}" width="100%" height="660" style="border:none;border-radius:14px;margin-top:0.75rem;"></iframe>',
                        unsafe_allow_html=True,
                    )

        elif page == "Board Deck":
            ui.page_header(
                "Narrative Board Deck",
                "Structured board presentation outline with key takeaways, chart recommendations, and speaker notes.",
                eyebrow="BOARD GOVERNANCE",
            )
            if role not in ("CEO", "Board", "Admin"):
                st.error("Limited to CEO, Board and Admin.")
                st.stop()

            with ui.glass_panel("sglass_bd_ctrl"):
                c1, c2 = st.columns(2)
                if c1.button("Generate deck", type="primary", **ui.W_BTN, key="bd_gen_btn", disabled=busy_op):
                    st.session_state.op_errors.pop("board_deck", None)
                    st.session_state.pending_op = {"kind": "board_deck", "msg": "Generating board deck...", "payload": {"role": role}}
                    st.rerun()
                run_op("board_deck", lambda p: reports.board_deck(p["role"]))
                if "board_deck" in st.session_state.op_errors:
                    st.error(st.session_state.op_errors["board_deck"])
                elif "board_deck" in st.session_state.op_results:
                    st.session_state.deck = st.session_state.op_results["board_deck"]
                if "deck" in st.session_state and not busy_op:
                    sl, p_deck = st.session_state.deck
                    c2.download_button("Download JSON", json.dumps(sl, indent=2), file_name=p_deck.name, mime="application/json", **ui.W_DL, key="bd_dl_json")

            if "deck" in st.session_state and not busy_op:
                sl, p_deck = st.session_state.deck
                with ui.glass_panel("sglass_bd_slide"):
                    n = st.slider("Slide", 1, len(sl), 1)
                    s_slide = sl[n - 1]
                    pts_html = "".join(
                        f'<div class="slide-point"><span class="slide-bullet"></span><span>{x}</span></div>'
                        for x in s_slide["key_points"]
                    )
                    st.markdown(
                        f"""
                        <div>
                            <div class="slide-num">SLIDE {s_slide['slide']} OF {len(sl)}</div>
                            <div class="slide-title">{s_slide['title']}</div>
                            {pts_html}
                            <div style="margin-top:0.85rem;">
                                {ui.status_pill(f"Recommended chart: {s_slide['recommended_chart']}", "neutral")}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.info("Speaker talking points: " + s_slide["speaker_talking_points"])

        elif page == "Risk & Benchmarks":
            ui.page_header(
                "Risk Radar & Peer Comparison",
                "Composite likelihood-impact risk scoring, AI mitigation actions, and mock peer benchmarks.",
                eyebrow="ENTERPRISE RISK MANAGEMENT",
            )
            rk = pd.read_csv(OUT / "risk_radar.csv")
            rk = rk[rk.kpi.isin(allowed)]

            with ui.glass_panel("sglass_rb_filter"):
                dm = st.multiselect("Domain", sorted(rk.domain.unique()), default=sorted(rk.domain.unique()))
            rk = rk[rk.domain.isin(dm)]

            with ui.glass_panel("sglass_rb_matrix"):
                ui.section_head("Risk Matrix", "Likelihood vs impact sized by composite risk score")
                f = px.scatter(
                    rk,
                    x="likelihood",
                    y="impact",
                    size="risk_score",
                    color="severity",
                    hover_name="display_name",
                    color_discrete_map={"Critical": "#f87171", "High": "#fb923c", "Medium": "#fbbf24", "Low": "#34d399"},
                )
                ui.style_fig(f, DARK, height=330)
                st.plotly_chart(f, **ui.W_CHART)

            with ui.glass_panel("sglass_rb_table"):
                ui.section_head("Risk Register", "Prioritized operational and financial risks in scope")
                st.dataframe(rk[["display_name", "domain", "severity", "risk_score", "shortfall_pct", "trajectory"]].round(1), hide_index=True, **ui.W_DF)
                if len(rk) and st.button("AI mitigation recommendations", type="primary", key="risk_ai_btn", disabled=busy_op):
                    t5 = rk.head(3)
                    facts = "\n".join(
                        f"- {r.display_name} ({r.severity}, domain {r.domain}, shortfall {r.shortfall_pct:.1f}%, MoM {r.mom_pct:+.1f}%): {qa.ACTIONS[r.domain]}"
                        for r in t5.itertuples()
                    )
                    st.session_state.op_errors.pop("risk_mitigation", None)
                    st.session_state.pending_op = {"kind": "risk_mitigation", "msg": "ExecuAI is analysing your data...", "payload": {"facts": facts, "role": role}}
                    st.rerun()
                run_op(
                    "risk_mitigation",
                    lambda p: dict(zip(("txt", "mode"), llm.generate("Write one specific mitigation per named KPI risk using only the data provided.", p["facts"], p["role"], "risk", p["facts"]))),
                )
                if "risk_mitigation" in st.session_state.op_errors:
                    st.error(st.session_state.op_errors["risk_mitigation"])
                elif "risk_mitigation" in st.session_state.op_results:
                    rk_res = st.session_state.op_results["risk_mitigation"]
                    banner(rk_res["mode"])
                    st.markdown(rk_res["txt"])

            with ui.glass_panel("sglass_rb_bench"):
                ui.section_head("Peer Benchmarks (Synthetic Mock Industry Data)", "Synthetic mock peer distribution generated for demonstration only — not real market data.")
                bm = pd.read_csv(OUT / "benchmarks.csv")
                bm = bm[bm.kpi.isin(allowed)]
                st.dataframe(bm.round(2), hide_index=True, **ui.W_DF)

        elif page == "What-If Simulator":
            ui.page_header(
                "What-If Simulator",
                "Non-destructive financial & customer sensitivity modeling against the latest 30-day baseline.",
                eyebrow="SCENARIO PLANNING",
            )
            st.caption("Hypothetical scenario — original datasets are never modified. Assumptions: price elasticity −0.6, personnel = 60% of opex, marketing spend scales with volume×CAC, NPS effect is a heuristic estimate.")
            if not all(k in allowed for k in ["revenue", "ebitda", "cash_balance", "gross_margin_pct", "opex", "marketing_spend", "headcount", "cac", "nps"]):
                st.error("What-If needs full finance, marketing and customer access (CEO/Admin).")
                st.stop()

            b = sim.baseline()
            with ui.glass_panel("sglass_sim_ctrl"):
                ui.section_head("Scenario Levers", "Adjust strategic drivers to model 30-day P&L and runway impact")
                c = st.columns(3)
                v = dict(
                    growth=c[0].slider("Revenue growth %", -30.0, 50.0, 0.0),
                    price=c[1].slider("Pricing %", -20.0, 20.0, 0.0),
                    gm_pp=c[2].slider("Gross margin (percentage points)", -10.0, 10.0, 0.0),
                    opex=c[0].slider("Operating expenses %", -30.0, 30.0, 0.0),
                    hc=c[1].slider("Headcount %", -30.0, 30.0, 0.0),
                    cac=c[2].slider("Customer acquisition cost %", -30.0, 50.0, 0.0),
                )

            r = sim.whatif(b, **v)
            rows = [
                ("Revenue (30d)", b["revenue"], r["revenue"], "INR"),
                ("EBITDA (30d)", b["ebitda"], r["ebitda"], "INR"),
                ("Gross margin", b["gm_pct"] * 100, r["gross_margin_pct"], "%"),
                ("Opex", b["opex"], r["opex"], "INR"),
                ("NPS (estimate)", b["nps"], r["nps"], "n"),
            ]

            runway_txt = "Cash-generative (no burn)" if r["cash_runway_months"] == float("inf") else f"{r['cash_runway_months']:.1f} months"
            sim_l, sim_r = st.columns([1.2, 1], gap="medium")
            with sim_l:
                with ui.glass_panel("sglass_sim_tbl"):
                    ui.section_head("Projected Impact", "Baseline vs simulated 30-day outcomes")
                    st.dataframe(
                        pd.DataFrame([dict(Metric=n, Baseline=ui.fmt(x, u), Simulated=ui.fmt(y, u)) for n, x, y, u in rows]),
                        hide_index=True,
                        **ui.W_DF,
                    )
                    st.metric("Cash runway", runway_txt)

            with sim_r:
                with ui.glass_panel("sglass_sim_chart"):
                    ui.section_head("Revenue & EBITDA Comparison", "30-day financial delta")
                    f = go.Figure(
                        [
                            go.Bar(name="Baseline", x=[x[0] for x in rows[:2]], y=[x[1] for x in rows[:2]], marker_color="#60a5fa"),
                            go.Bar(name="Simulated", x=[x[0] for x in rows[:2]], y=[x[2] for x in rows[:2]], marker_color="#34d399"),
                        ]
                    )
                    ui.style_fig(f, DARK, height=300)
                    st.plotly_chart(f, **ui.W_CHART)

            with ui.glass_panel("sglass_sim_ai"):
                if st.button("Explain scenario", type="primary", key="whatif_ai_btn", disabled=busy_op):
                    scenario_desc = (
                        f"Revenue growth {v['growth']:+.1f}%, Pricing {v['price']:+.1f}%, "
                        f"Gross margin {v['gm_pp']:+.1f} percentage points, Operating expenses {v['opex']:+.1f}%, "
                        f"Headcount {v['hc']:+.1f}%, Customer acquisition cost {v['cac']:+.1f}%"
                    )
                    facts = (
                        f"Assumptions ({scenario_desc}): estimated revenue {ui.fmt(r['revenue'],'INR')} vs baseline {ui.fmt(b['revenue'],'INR')}, "
                        f"estimated EBITDA {ui.fmt(r['ebitda'],'INR')} vs baseline {ui.fmt(b['ebitda'],'INR')}, "
                        f"estimated gross margin {r['gross_margin_pct']:.1f}% vs {b['gm_pct']*100:.1f}%, "
                        f"cash runway {runway_txt}, estimated NPS {r['nps']:.1f}. Hypothetical estimates under stated assumptions."
                    )
                    st.session_state.op_errors.pop("whatif_explain", None)
                    st.session_state.pending_op = {"kind": "whatif_explain", "msg": "ExecuAI is analysing your data...", "payload": {"facts": facts, "role": role}}
                    st.rerun()
                run_op(
                    "whatif_explain",
                    lambda p: dict(zip(("txt", "mode"), llm.generate("Explain this hypothetical scenario in 3 sentences using only given numbers and readable business terms; label as estimates.", p["facts"], p["role"], "whatif", p["facts"]))),
                )
                if "whatif_explain" in st.session_state.op_errors:
                    st.error(st.session_state.op_errors["whatif_explain"])
                elif "whatif_explain" in st.session_state.op_results:
                    wi_res = st.session_state.op_results["whatif_explain"]
                    banner(wi_res["mode"])
                    st.markdown(wi_res["txt"])

        elif page == "Admin":
            ui.page_header(
                "Admin Panel",
                "Semantic target governance, health index weighting, RBAC audit inspection, and synthetic pipeline controls.",
                eyebrow="SYSTEM ADMINISTRATION",
            )
            rbac.log_audit(user, role, "open_admin")
            t = st.tabs(["KPIs & Targets", "Health weights", "Roles", "Data & Simulator", "Models", "Logs", "System", "Change Password"])

            with t[0]:
                with ui.glass_panel("sglass_adm_0"):
                    df = pd.DataFrame([dict(kpi=k, display=m["display_name"], domain=m["owner_domain"], target=m["target_value"], direction=m["direction"]) for k, m in M.items()])
                    ed = st.data_editor(df, disabled=["kpi", "display", "domain", "direction"], hide_index=True, **ui.W_ED)
                    if st.button("Save targets", type="primary", key="adm_save_targets"):
                        p = db.ROOT / "semantic_layer/metrics.yml"
                        y = yaml.safe_load(p.read_text(encoding="utf-8"))
                        for m in y["metrics"]:
                            m["target_value"] = float(ed.set_index("kpi").loc[m["name"], "target"])
                        p.write_text(yaml.safe_dump(y, sort_keys=False, allow_unicode=True), encoding="utf-8")
                        db.clear_cache()
                        rbac.log_audit(user, role, "targets_updated")
                        db.persist_health()
                        st.success("Targets saved and Health Index recomputed")

            with t[1]:
                with ui.glass_panel("sglass_adm_1"):
                    w = db.weights()
                    nw = {k: st.number_input(k, 0.0, 1.0, float(v), 0.05) for k, v in w.items()}
                    st.caption(f"Sum = {sum(nw.values()):.2f} (normalised automatically)")
                    if st.button("Save weights", type="primary", key="adm_save_weights"):
                        (db.ROOT / "config/health_weights.json").write_text(json.dumps(nw, indent=2), encoding="utf-8")
                        db.persist_health()
                        rbac.log_audit(user, role, "weights_updated")
                        st.success("Saved")

            with t[2]:
                with ui.glass_panel("sglass_adm_2"):
                    st.dataframe(pd.DataFrame([dict(role=r, kpi_count=len(rbac.allowed_kpis(r)), kpis=", ".join(rbac.allowed_kpis(r))) for r in rbac.RULES]), hide_index=True, **ui.W_DF)
                    st.caption("Role mapping is defined in services/rbac.py and enforced in the data-access layer.")

            with t[3]:
                with ui.glass_panel("sglass_adm_3"):
                    st.write(f"Latest data date: **{LAST_DT:%Y-%m-%d}**")
                    confirm_reset = st.checkbox(
                        "Confirm reset to original synthetic dataset (overwrites injected days)",
                        key="adm_confirm_reset",
                        disabled=busy_op,
                    )
                    c1, c2 = st.columns(2)
                    if c1.button("➕ Inject New Day", type="primary", **ui.W_BTN, key="adm_inject_btn", disabled=busy_op):
                        st.session_state.op_errors.pop("adm_data", None)
                        st.session_state.pending_op = {"kind": "adm_inject", "msg": "Updating business data...", "payload": {}}
                        st.rerun()
                    if c2.button("Reset synthetic dataset", **ui.W_BTN, key="adm_reset_btn", disabled=busy_op or not confirm_reset):
                        st.session_state.op_errors.pop("adm_data", None)
                        st.session_state.pending_op = {"kind": "adm_reset", "msg": "Updating business data...", "payload": {}}
                        st.rerun()

                    def _do_inject(_p):
                        res = sim.inject_day()
                        st.cache_data.clear()
                        rbac.log_audit(user, role, "inject_day", res)
                        st.session_state.adm_notice = f"New day {res['last_date']} · Health {res['health']:.1f} · {res['anomalies']} anomaly rows"
                        return res

                    def _do_reset(_p):
                        res = sim.reset()
                        st.cache_data.clear()
                        rbac.log_audit(user, role, "reset_data")
                        st.session_state.adm_notice = f"Dataset reset to original synthetic data ({res['last_date']}; forecasts not retrained)"
                        return res

                    run_op("adm_inject", _do_inject)
                    run_op("adm_reset", _do_reset)
                    if "adm_inject" in st.session_state.op_errors:
                        st.error(st.session_state.op_errors["adm_inject"])
                    if "adm_reset" in st.session_state.op_errors:
                        st.error(st.session_state.op_errors["adm_reset"])
                    if st.session_state.adm_notice:
                        st.success(st.session_state.adm_notice)
                    st.download_button("Export KPI health CSV", (OUT / "kpi_health.csv").read_bytes(), file_name="kpi_health.csv", mime="text/csv", key="adm_dl_health")

            with t[4]:
                with ui.glass_panel("sglass_adm_4"):
                    if st.button("Retrain forecasts + anomaly models", type="primary", key="adm_retrain_btn", disabled=busy_op):
                        st.session_state.op_errors.pop("adm_retrain", None)
                        st.session_state.pending_op = {"kind": "adm_retrain", "msg": "Retraining forecasting models...", "payload": {}}
                        st.rerun()

                    def _do_retrain(_p):
                        from scripts.run_pipeline import main
                        main()
                        st.cache_data.clear()
                        rbac.log_audit(user, role, "retrain")
                        return "Forecasting and anomaly models retrained."

                    run_op("adm_retrain", _do_retrain)
                    if "adm_retrain" in st.session_state.op_errors:
                        st.error(st.session_state.op_errors["adm_retrain"])
                    elif "adm_retrain" in st.session_state.op_results:
                        st.success(st.session_state.op_results["adm_retrain"])

            with t[5]:
                with ui.glass_panel("sglass_adm_5"):
                    for n in ["audit_log", "security_log", "genai_log"]:
                        f = db.ROOT / "logs" / f"{n}.csv"
                        st.write(f"**{n}**")
                        st.dataframe(pd.read_csv(f).tail(100) if f.exists() else pd.DataFrame(), **ui.W_DF)

            with t[6]:
                with ui.glass_panel("sglass_adm_6"):
                    s_sys = llm.status()
                    prophet_ok = importlib.util.find_spec("prophet") is not None
                    kaleido_ok = importlib.util.find_spec("kaleido") is not None
                    ui.section_head("Runtime & AI Diagnostics", "Configured provider, optional dependencies, and active dataset volume")
                    sc1, sc2, sc3 = st.columns(3)
                    sc1.metric("AI Provider", s_sys["provider"].upper(), "Live AI" if s_sys["live"] else "Demo Mode")
                    sc2.metric("Active Model", s_sys["model"], "Key configured" if s_sys["key_configured"] else "No API key")
                    sc3.metric("Engines", "Prophet OK" if prophet_ok else "Holt-Winters", "Kaleido OK" if kaleido_ok else "ReportLab fallback")
                    row_df = pd.DataFrame([{"Dataset": x, "Rows": int(db.q(f"select count(*) c from {x}").c[0])} for x in db.TABLES])
                    st.dataframe(row_df, hide_index=True, **ui.W_DF)

            with t[7]:
                with ui.glass_panel("sglass_adm_pwd"):
                    ui.section_head("Change Password", f"Update credentials for the signed-in account ({user}).")
                    cur_pw = st.text_input("Current password", type="password", key="adm_cur_pw", placeholder="Enter current password")
                    new_pw = st.text_input("New password", type="password", key="adm_new_pw", placeholder="Minimum 8 characters")
                    cfm_pw = st.text_input("Confirm new password", type="password", key="adm_cfm_pw", placeholder="Re-enter new password")
                    if st.button("Update password", type="primary", key="adm_upd_pw_btn"):
                        ok, msg = rbac.change_password(user, cur_pw, new_pw, cfm_pw)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
