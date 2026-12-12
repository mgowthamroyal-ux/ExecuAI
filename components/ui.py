import base64
import functools
import inspect
import re
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"

LOGO = (
    '<svg width="34" height="34" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<linearGradient id="execuai_g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#f3ede4"/>'
    '<stop offset="1" stop-color="#dbe4f3"/>'
    '</linearGradient>'
    '</defs>'
    '<circle cx="24" cy="24" r="23" fill="url(#execuai_g)"/>'
    '<path d="M14 31 L20.5 22.5 L26.5 27 L34 16" stroke="#111827" stroke-width="3.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="34" cy="16" r="2.5" fill="#111827"/>'
    '</svg>'
)

ORB_SVG = (
    '<svg width="24" height="24" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<radialGradient id="ex_orb" cx="35%" cy="30%" r="70%">'
    '<stop offset="0%" stop-color="#e0e7ff"/>'
    '<stop offset="45%" stop-color="#818cf8"/>'
    '<stop offset="85%" stop-color="#3b82f6"/>'
    '<stop offset="100%" stop-color="#1e1b4b"/>'
    '</radialGradient>'
    '</defs>'
    '<circle cx="16" cy="16" r="14" fill="url(#ex_orb)"/>'
    '<ellipse cx="12" cy="10" rx="5" ry="2.8" fill="rgba(255,255,255,0.45)" transform="rotate(-25 12 10)"/>'
    '</svg>'
)

PALETTE = ["#34d399", "#60a5fa", "#a78bfa", "#f59e0b", "#38bdf8", "#f472b6"]

NAV_ICONS = {
    "CEO Cockpit": ":material/grid_view:",
    "KPI Deep-Dive": ":material/show_chart:",
    "Anomalies": ":material/crisis_alert:",
    "Trends & Forecasts": ":material/trending_up:",
    "Ask ExecuAI": ":material/auto_awesome:",
    "Executive Summary": ":material/summarize:",
    "Board Report": ":material/description:",
    "Board Deck": ":material/co_present:",
    "Risk & Benchmarks": ":material/shield:",
    "What-If Simulator": ":material/tune:",
    "Admin": ":material/admin_panel_settings:",
}


@functools.lru_cache(maxsize=1)
def _bg_data_uri() -> str:
    for name in ("office_bg.jpg", "office_bg.png"):
        p = ASSETS / name
        if p.exists():
            mime = "image/jpeg" if p.suffix == ".jpg" else "image/png"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return ""


def _stretch_kw(fn) -> dict:
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


W_BTN = _stretch_kw(st.button)
W_DL = _stretch_kw(st.download_button)
W_DF = _stretch_kw(st.dataframe)
W_ED = _stretch_kw(st.data_editor)
W_CHART = _stretch_kw(st.plotly_chart)
W_FORM_BTN = _stretch_kw(st.form_submit_button)


def completed_period_series(df: pd.DataFrame, rollup: str, grain: str, last_date: pd.Timestamp):
    """Exclude incomplete trailing calendar month/quarter for additive/period_ratio rollups."""
    if df.empty or grain not in ("month", "quarter") or rollup not in ("sum", "period_ratio"):
        return df, None
    offset = pd.offsets.MonthEnd(0) if grain == "month" else pd.offsets.QuarterEnd(0)
    mask = (df["period"] + offset) <= pd.Timestamp(last_date)
    if mask.all() or not mask.any():
        return df, None
    return df[mask].copy(), f"Partial {grain} (through {pd.Timestamp(last_date):%d %b %Y}) excluded from completed-{grain} comparison."


def fmt_inr(v):
    if v is None or pd.isna(v):
        return "–"
    a = abs(v)
    s = "-" if v < 0 else ""
    if a >= 1e7:
        return f"{s}₹{a / 1e7:,.2f} Cr"
    if a >= 1e5:
        return f"{s}₹{a / 1e5:,.2f} L"
    return f"{s}₹{a:,.0f}"


def fmt(v, unit):
    if v is None or pd.isna(v):
        return "–"
    if unit == "INR":
        return fmt_inr(v)
    if unit == "%":
        return f"{v:,.1f}%"
    if unit == "x":
        return f"{v:,.2f}x"
    return f"{v:,.1f}"


def fmt_forecast_val(v, unit: str) -> str:
    """Format forecast numeric values for display according to KPI unit."""
    if v is None or pd.isna(v):
        return "–"
    val = float(v)
    if unit == "INR":
        a = abs(val)
        s = "-" if val < 0 else ""
        if a >= 1e7:
            return f"{s}₹{a / 1e7:,.2f} Cr"
        if a >= 1e5:
            return f"{s}₹{a / 1e5:,.2f} L"
        return f"{s}₹{a:,.2f}"
    if unit == "%":
        return f"{val:,.2f}%"
    if unit == "count":
        return f"{round(val):,}"
    if unit == "x":
        return f"{val:,.2f}x"
    return f"{val:,.2f}"


def format_forecast_table(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Format a forecast dataframe with readable column names and unit-aware strings."""
    out = pd.DataFrame()
    if "block" in df.columns:
        out["Block"] = df["block"].astype(str)
    out["Period"] = pd.to_datetime(df["period_end"]).dt.strftime("%d %b %Y")
    out["Forecast"] = [fmt_forecast_val(v, unit) for v in df["forecast"]]
    out["Lower Bound"] = [fmt_forecast_val(v, unit) for v in df["lower"]]
    out["Upper Bound"] = [fmt_forecast_val(v, unit) for v in df["upper"]]
    if "model" in df.columns:
        out["Model"] = df["model"].astype(str).str.title()
    return out


def _tokens(dark: bool) -> dict:
    if dark:
        return {
            "overlay": "linear-gradient(155deg, rgba(10, 17, 29, 0.56) 0%, rgba(16, 25, 40, 0.44) 50%, rgba(8, 13, 24, 0.60) 100%)",
            "workspace_bg": "rgba(22, 31, 46, 0.46)",
            "pill_bg": "rgba(22, 31, 46, 0.48)",
            "card_bg": "rgba(255, 255, 255, 0.045)",
            "card_hover": "rgba(255, 255, 255, 0.085)",
            "highlight_bg": "linear-gradient(145deg, rgba(15, 118, 102, 0.58) 0%, rgba(12, 88, 84, 0.44) 100%)",
            "highlight_border": "rgba(94, 234, 212, 0.30)",
            "input_bg": "rgba(12, 18, 30, 0.48)",
            "subtle_bg": "rgba(255, 255, 255, 0.06)",
            "border": "rgba(255, 255, 255, 0.17)",
            "border_illu": "rgba(255, 255, 255, 0.26)",
            "specular": "rgba(255, 255, 255, 0.22)",
            "inner_shadow": "rgba(0, 0, 0, 0.24)",
            "shadow": "0 24px 60px rgba(3, 8, 20, 0.44)",
            "card_shadow": "0 10px 28px rgba(3, 8, 20, 0.22)",
            "fg": "#eef2f7",
            "fg_strong": "#ffffff",
            "fg_muted": "rgba(226, 234, 245, 0.72)",
            "fg_soft": "rgba(241, 245, 249, 0.88)",
            "ivory": "#f3ede4",
            "ivory_fg": "#111827",
            "grid": "rgba(255, 255, 255, 0.08)",
            "tooltip_bg": "rgba(16, 24, 39, 0.94)",
            "tooltip_border": "rgba(255, 255, 255, 0.22)",
            "bar_track": "rgba(255, 255, 255, 0.14)",
            "banner_bg": "rgba(245, 158, 11, 0.14)",
            "banner_border": "rgba(251, 191, 36, 0.36)",
            "banner_fg": "#fde68a",
        }
    return {
        "overlay": "linear-gradient(155deg, rgba(228, 237, 248, 0.46) 0%, rgba(218, 229, 244, 0.34) 50%, rgba(212, 224, 240, 0.48) 100%)",
        "workspace_bg": "rgba(248, 251, 255, 0.56)",
        "pill_bg": "rgba(248, 251, 255, 0.62)",
        "card_bg": "rgba(255, 255, 255, 0.48)",
        "card_hover": "rgba(255, 255, 255, 0.68)",
        "highlight_bg": "linear-gradient(145deg, rgba(16, 150, 128, 0.26) 0%, rgba(13, 125, 110, 0.18) 100%)",
        "highlight_border": "rgba(13, 148, 136, 0.38)",
        "input_bg": "rgba(255, 255, 255, 0.65)",
        "subtle_bg": "rgba(15, 23, 42, 0.055)",
        "border": "rgba(255, 255, 255, 0.55)",
        "border_illu": "rgba(255, 255, 255, 0.78)",
        "specular": "rgba(255, 255, 255, 0.92)",
        "inner_shadow": "rgba(15, 23, 42, 0.06)",
        "shadow": "0 24px 60px rgba(15, 23, 42, 0.14)",
        "card_shadow": "0 8px 24px rgba(15, 23, 42, 0.07)",
        "fg": "#1e293b",
        "fg_strong": "#0f172a",
        "fg_muted": "#475569",
        "fg_soft": "#334155",
        "ivory": "#111827",
        "ivory_fg": "#ffffff",
        "grid": "rgba(15, 23, 42, 0.08)",
        "tooltip_bg": "rgba(255, 255, 255, 0.96)",
        "tooltip_border": "rgba(15, 23, 42, 0.14)",
        "bar_track": "rgba(15, 23, 42, 0.10)",
        "banner_bg": "rgba(245, 158, 11, 0.14)",
        "banner_border": "rgba(217, 119, 6, 0.36)",
        "banner_fg": "#92400e",
    }


def css(dark: bool):
    t = _tokens(dark)
    bg_uri = _bg_data_uri()
    bg_layer = (
        f"{t['overlay']}, url('{bg_uri}')"
        if bg_uri
        else f"{t['overlay']}, linear-gradient(145deg, #273549 0%, #1a2434 100%)"
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Hide default Streamlit sidebar/chrome for pure spatial layout */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stToolbar"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
        }}

        /* Spatial Office Skyline Canvas */
        .stApp {{
            background: {bg_layer} !important;
            background-size: cover !important;
            background-position: center center !important;
            background-attachment: fixed !important;
            color: {t['fg']} !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            overflow-x: clip !important;
        }}
        [data-testid="stMain"] {{
            overflow-x: clip !important;
        }}

        /* Typography (preserve Material Symbols icons) */
        .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stMarkdown, .stCaption, [data-testid="stCaptionContainer"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            color: {t['fg']};
        }}
        .stApp button p, .stApp button span, .stApp button div {{
            color: inherit !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {t['fg_strong']} !important;
            letter-spacing: -0.025em;
        }}
        [data-testid="stCaptionContainer"] p, .stCaption {{
            color: {t['fg_muted']} !important;
            font-size: 0.78rem !important;
        }}

        /* Outer Canvas Spacing */
        [data-testid="stMainBlockContainer"],
        .main .block-container {{
            padding: 1.1rem 2rem 2.4rem 2rem !important;
            max-width: 1440px !important;
        }}

        /* 1. FLOATING PILL TOP NAVBAR */
        [class*="st-key-spatial_topbar"] {{
            background: {t['pill_bg']} !important;
            backdrop-filter: blur(28px) saturate(155%) !important;
            -webkit-backdrop-filter: blur(28px) saturate(155%) !important;
            border: 1px solid {t['border_illu']} !important;
            border-radius: 999px !important;
            padding: 0.42rem 0.9rem !important;
            box-shadow: {t['shadow']}, inset 0 1px 1px {t['specular']}, inset 0 -1px 2px {t['inner_shadow']} !important;
            margin-bottom: 1.05rem !important;
        }}
        .topbar-brand {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding-left: 2px;
        }}
        .topbar-title {{
            font-size: 0.84rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: {t['fg_strong']};
            line-height: 1.15;
        }}
        .topbar-sub {{
            font-size: 0.72rem;
            color: {t['fg_muted']};
            line-height: 1.2;
        }}

        /* Embedded Center Search Capsule */
        [class*="st-key-topbar_search"] {{
            background: {t['subtle_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 999px !important;
            padding: 0.12rem 0.35rem 0.12rem 0.6rem !important;
            box-shadow: inset 0 1px 2px {t['inner_shadow']} !important;
        }}
        [class*="st-key-topbar_search"] [data-testid="stForm"] {{
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
        }}
        [class*="st-key-topbar_search"] div[data-baseweb="input"] > div {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            min-height: 2.1rem !important;
        }}
        [class*="st-key-topbar_search"] input {{
            font-size: 0.85rem !important;
            color: {t['fg_strong']} !important;
        }}
        [class*="st-key-topbar_search"] input::placeholder {{
            color: {t['fg_muted']} !important;
        }}
        [class*="st-key-topbar_search"] button,
        [class*="st-key-topbar_actions"] button {{
            border-radius: 999px !important;
            min-height: 2.25rem !important;
            height: 2.25rem !important;
            padding: 0 0.55rem !important;
            background: {t['subtle_bg']} !important;
            border: 1px solid {t['border']} !important;
            color: {t['fg_soft']} !important;
            box-shadow: none !important;
        }}
        [class*="st-key-topbar_search"] button {{
            background: transparent !important;
            border: none !important;
        }}
        [class*="st-key-topbar_actions"] [data-testid="stPopover"],
        [class*="st-key-topbar_actions"] [data-testid="stPopover"] > button {{
            width: 100% !important;
        }}
        [class*="st-key-topbar_actions"] button:hover {{
            background: {t['card_hover']} !important;
            border-color: {t['border_illu']} !important;
            color: {t['fg_strong']} !important;
            transform: translateY(-1px);
        }}

        /* 2. FLOATING VERTICAL ICON NAVIGATION DOCK */
        @media (min-width: 769px) {{
            [data-testid="stColumn"]:has([class*="st-key-spatial_dock"]) {{
                min-width: 64px !important;
                align-self: stretch !important;
            }}
        }}
        [class*="st-key-spatial_dock"] {{
            background: {t['pill_bg']} !important;
            backdrop-filter: blur(28px) saturate(155%) !important;
            -webkit-backdrop-filter: blur(28px) saturate(155%) !important;
            border: 1px solid {t['border_illu']} !important;
            border-radius: 999px !important;
            padding: 0.62rem 0.44rem !important;
            box-shadow: {t['shadow']}, inset 0 1px 1px {t['specular']}, inset 0 -1px 2px {t['inner_shadow']} !important;
            margin-top: 0.35rem !important;
            width: fit-content !important;
            margin-left: auto !important;
            margin-right: auto !important;
            position: fixed !important;
top: 9rem !important;
left: clamp(12px, 3.3vw, 56px) !important;
transform: none !important;
z-index: 999 !important;
max-height: calc(100dvh - 10rem) !important;
overflow-y: auto !important;
scrollbar-width: thin !important;
margin: 0 !important;
        }}
        [class*="st-key-spatial_dock"] div[data-testid="stVerticalBlock"] {{
            gap: 0.36rem !important;
            align-items: center !important;
        }}
        [class*="st-key-spatial_dock"] button {{
            width: 38px !important;
            min-width: 38px !important;
            height: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            border-radius: 50% !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        [class*="st-key-spatial_dock"] button[kind="secondary"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            color: {t['fg_muted']} !important;
            box-shadow: none !important;
        }}
        [class*="st-key-spatial_dock"] button[kind="secondary"]:hover {{
            background: {t['card_hover']} !important;
            border-color: {t['border']} !important;
            color: {t['fg_strong']} !important;
            transform: scale(1.06);
        }}
        [class*="st-key-spatial_dock"] button[kind="primary"] {{
            background: {t['ivory']} !important;
            border: 1px solid rgba(255, 255, 255, 0.65) !important;
            color: {t['ivory_fg']} !important;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.24) !important;
        }}

        /* 3. LARGE FLOATING FROSTED-GLASS WORKSPACE */
        [class*="st-key-spatial_workspace"] {{
            background: {t['workspace_bg']} !important;
            backdrop-filter: blur(32px) saturate(148%) !important;
            -webkit-backdrop-filter: blur(32px) saturate(148%) !important;
            border: 1px solid {t['border_illu']} !important;
            border-radius: 28px !important;
            padding: 1.55rem 1.75rem 1.75rem 1.75rem !important;
            box-shadow: {t['shadow']}, inset 0 1px 1px {t['specular']}, inset 0 -1px 3px {t['inner_shadow']} !important;
        }}

        /* Login Centered Glass Panel */
        [class*="st-key-sglass_login"] {{
            border-radius: 28px !important;
            padding: 1.9rem 1.85rem 1.65rem 1.85rem !important;
            background: {t['workspace_bg']} !important;
            backdrop-filter: blur(32px) saturate(150%) !important;
            -webkit-backdrop-filter: blur(32px) saturate(150%) !important;
            border: 1px solid {t['border_illu']} !important;
            box-shadow: {t['shadow']}, inset 0 1px 1px {t['specular']} !important;
        }}

        /* 4. LAYERED INNER GLASS PANELS & KPI CARDS */
        [class*="st-key-sglass_"] {{
            background: {t['card_bg']} !important;
            backdrop-filter: blur(18px) saturate(135%) !important;
            -webkit-backdrop-filter: blur(18px) saturate(135%) !important;
            border: 1px solid {t['border']} !important;
            border-radius: 20px !important;
            padding: 1.05rem 1.2rem !important;
            box-shadow: {t['card_shadow']}, inset 0 1px 0 {t['specular']} !important;
            transition: transform 0.2s ease, background 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
            margin-bottom: 0.7rem;
        }}
        [class*="st-key-sglass_"]:hover {{
            border-color: {t['border_illu']} !important;
        }}

        /* Highlighted Teal-Emerald KPI Card (matching reference) */
        [class*="st-key-sglass_kpi_highlight"] {{
            background: {t['highlight_bg']} !important;
            border: 1px solid {t['highlight_border']} !important;
        }}
        [class*="st-key-sglass_kpi_"]:hover {{
            transform: translateY(-2px);
            background: {t['card_hover']} !important;
        }}
        [class*="st-key-sglass_kpi_highlight"]:hover {{
            background: {t['highlight_bg']} !important;
            filter: brightness(1.06);
        }}

        /* Segmented Pill Switcher (matching [7 days | 30 days | 90 days]) */
        [class*="st-key-seg_"] {{
            background: {t['subtle_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 999px !important;
            padding: 0.24rem !important;
            box-shadow: inset 0 1px 2px {t['inner_shadow']} !important;
            width: 100% !important;
        }}
        [class*="st-key-seg_"] [data-testid="stHorizontalBlock"] {{
            display: grid !important;
            grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
            gap: 4px !important;
            width: 100% !important;
        }}
        [class*="st-key-seg_"] [data-testid="stColumn"] {{
            width: 100% !important;
            min-width: 0 !important;
            flex: none !important;
        }}
        [class*="st-key-seg_"] [data-testid="stButton"] {{
            width: 100% !important;
        }}
        [class*="st-key-seg_"] button {{
            border-radius: 999px !important;
            min-height: 2.1rem !important;
            width: 100% !important;
            padding: 0.22rem 0.45rem !important;
            font-size: 0.79rem !important;
            font-weight: 500 !important;
            white-space: nowrap !important;
            box-shadow: none !important;
        }}
        [class*="st-key-seg_"] button p {{
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }}
        [class*="st-key-seg_"] button[kind="secondary"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            color: {t['fg_muted']} !important;
        }}
        [class*="st-key-seg_"] button[kind="secondary"]:hover {{
            color: {t['fg_strong']} !important;
            background: {t['card_hover']} !important;
        }}
        [class*="st-key-seg_"] button[kind="primary"] {{
            background: {t['ivory']} !important;
            border: 1px solid transparent !important;
            color: {t['ivory_fg']} !important;
            font-weight: 600 !important;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.18) !important;
        }}

        /* Workspace Headings */
        .sp-head {{
            margin-bottom: 0.85rem;
        }}
        .sp-eyebrow {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: {t['fg_muted']};
            margin-bottom: 0.2rem;
        }}
        .sp-title {{
            font-size: 2.0rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: {t['fg_strong']};
            line-height: 1.12;
            margin: 0;
        }}
        .sp-sub {{
            font-size: 0.88rem;
            color: {t['fg_muted']};
            margin-top: 0.28rem;
        }}

        /* Section Titles inside Cards */
        .sec-head {{
            margin-bottom: 0.55rem;
        }}
        .sec-title {{
            font-size: 0.98rem;
            font-weight: 600;
            letter-spacing: -0.015em;
            color: {t['fg_strong']};
            line-height: 1.25;
        }}
        .sec-sub {{
            font-size: 0.77rem;
            color: {t['fg_muted']};
            margin-top: 2px;
        }}

        /* Hero Financial Card Typography */
        .hero-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.55rem;
        }}
        .hero-label {{
            font-size: 0.92rem;
            font-weight: 500;
            color: {t['fg_soft']};
        }}
        .unit-chip {{
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            padding: 3px 10px;
            border-radius: 999px;
            background: {t['subtle_bg']};
            border: 1px solid {t['border']};
            color: {t['fg_muted']};
        }}
        .hero-val {{
            font-size: 2.75rem;
            font-weight: 700;
            letter-spacing: -0.035em;
            font-variant-numeric: tabular-nums;
            color: {t['fg_strong']};
            line-height: 1.08;
            margin-bottom: 0.55rem;
        }}
        .hero-sub-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            margin-top: 0.95rem;
            padding-top: 0.85rem;
            border-top: 1px solid {t['border']};
        }}
        .hero-sub-lbl {{
            font-size: 0.73rem;
            color: {t['fg_muted']};
            margin-bottom: 2px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .hero-sub-val {{
            font-size: 0.98rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: {t['fg_strong']};
        }}

        /* Compact 2x2 & Grid KPI Cards */
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            margin-bottom: 0.4rem;
        }}
        .kpi-label {{
            font-size: 0.80rem;
            font-weight: 500;
            color: {t['fg_soft']};
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}
        .kpi-icon-badge {{
            width: 28px;
            height: 28px;
            border-radius: 9px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: {t['subtle_bg']};
            border: 1px solid {t['border']};
            font-size: 0.78rem;
            color: {t['fg_soft']};
            flex-shrink: 0;
        }}
        .kpi-val {{
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            color: {t['fg_strong']};
            line-height: 1.15;
            margin-bottom: 0.42rem;
        }}
        .kpi-meta {{
            display: flex;
            align-items: center;
            gap: 7px;
            flex-wrap: wrap;
            font-size: 0.74rem;
            color: {t['fg_muted']};
        }}

        /* Delta & Status Pills */
        .delta-pill {{
            display: inline-flex;
            align-items: center;
            gap: 3px;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        .pill-green {{
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.34);
            color: {'#6ee7b7' if dark else '#047857'};
        }}
        .pill-amber {{
            background: rgba(245, 158, 11, 0.18);
            border: 1px solid rgba(251, 191, 36, 0.34);
            color: {'#fcd34d' if dark else '#b45309'};
        }}
        .pill-red {{
            background: rgba(239, 68, 68, 0.18);
            border: 1px solid rgba(248, 113, 113, 0.34);
            color: {'#fca5a5' if dark else '#b91c1c'};
        }}
        .pill-neutral {{
            background: {t['subtle_bg']};
            border: 1px solid {t['border']};
            color: {t['fg_soft']};
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.68rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        .G {{ color: {'#6ee7b7' if dark else '#047857'} !important; }}
        .A {{ color: {'#fcd34d' if dark else '#b45309'} !important; }}
        .R {{ color: {'#fca5a5' if dark else '#b91c1c'} !important; }}

        /* Capacity Bar (matching Automation capacity card) */
        .cap-bar-bg {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: {t['bar_track']};
            overflow: hidden;
            margin: 0.75rem 0 0.5rem 0;
        }}
        .cap-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #34d399 0%, #2dd4bf 100%);
            transition: width 0.4s ease;
        }}
        .cap-foot {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.78rem;
            color: {t['fg_muted']};
            font-variant-numeric: tabular-nums;
        }}
        .cap-foot strong {{
            color: {t['fg_strong']};
        }}

        /* Pill CTA & Standard Buttons inside Workspace */
        [class*="st-key-spatial_workspace"] button[kind="primary"],
        [class*="st-key-sglass_login"] button[kind="primary"] {{
            background: {t['ivory']} !important;
            border: 1px solid rgba(255, 255, 255, 0.55) !important;
            color: {t['ivory_fg']} !important;
            border-radius: 999px !important;
            font-weight: 600 !important;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.20) !important;
            transition: all 0.18s ease !important;
        }}
        [class*="st-key-spatial_workspace"] button[kind="primary"]:hover,
        [class*="st-key-sglass_login"] button[kind="primary"]:hover {{
            transform: translateY(-1px);
            filter: brightness(1.03);
            box-shadow: 0 9px 22px rgba(0, 0, 0, 0.28) !important;
        }}
        [class*="st-key-spatial_workspace"] button[kind="secondary"],
        [class*="st-key-sglass_login"] button[kind="secondary"] {{
            background: {t['subtle_bg']} !important;
            border: 1px solid {t['border']} !important;
            color: {t['fg_strong']} !important;
            border-radius: 999px !important;
            font-weight: 500 !important;
            transition: all 0.18s ease !important;
        }}
        [class*="st-key-spatial_workspace"] button[kind="secondary"]:hover,
        [class*="st-key-sglass_login"] button[kind="secondary"]:hover {{
            background: {t['card_hover']} !important;
            border-color: {t['border_illu']} !important;
            transform: translateY(-1px);
        }}

        /* Inputs, Selects, Multiselects */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > div,
        textarea {{
            background: {t['input_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            color: {t['fg']} !important;
        }}
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within,
        textarea:focus {{
            border-color: {t['border_illu']} !important;
            box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.12) !important;
        }}
        span[data-baseweb="tag"] {{
            background: {t['subtle_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"] {{
            background: {t['tooltip_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            color: {t['fg']} !important;
            backdrop-filter: blur(20px) !important;
        }}

        /* Metrics, DataFrames, Tabs, Expanders, Chat */
        [data-testid="stMetric"] {{
            background: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 18px !important;
            padding: 0.85rem 1rem !important;
            backdrop-filter: blur(16px) !important;
        }}
        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums !important;
            font-weight: 700 !important;
            color: {t['fg_strong']} !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            font-size: clamp(1.05rem, 1.75vw, 1.50rem) !important;
            line-height: 1.22 !important;
        }}
        [data-testid="stDataFrame"] {{
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            overflow-x: auto !important;
            overflow-y: hidden !important;
            max-width: 100% !important;
            background: {t['input_bg']} !important;
        }}
        [data-baseweb="tab-list"] {{
            flex-wrap: wrap !important;
            gap: 4px !important;
        }}
        button[data-baseweb="tab"] {{
            font-weight: 500 !important;
            color: {t['fg_muted']} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {t['fg_strong']} !important;
        }}
        [data-testid="stExpander"] {{
            background: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 18px !important;
        }}
        [data-testid="stChatMessage"] {{
            background: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 18px !important;
            padding: 0.9rem 1.1rem !important;
            backdrop-filter: blur(18px) !important;
        }}
        [data-testid="stChatInput"] > div {{
            background: {t['card_hover']} !important;
            border: 1px solid {t['border_illu']} !important;
            border-radius: 999px !important;
            backdrop-filter: blur(20px) !important;
        }}

        /* Animated Frosted-Glass Chat Loading Bubble */
        .qa-loading-wrap {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 0.25rem 0.1rem;
        }}
        .qa-loading-dots {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 7px 11px;
            border-radius: 999px;
            background: {t['subtle_bg']};
            border: 1px solid {t['border']};
        }}
        .qa-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34d399;
            animation: qaPulse 1.3s ease-in-out infinite;
        }}
        .qa-dot:nth-child(2) {{
            animation-delay: 0.18s;
            background: #60a5fa;
        }}
        .qa-dot:nth-child(3) {{
            animation-delay: 0.36s;
            background: #a78bfa;
        }}
        .qa-loading-text {{
            font-size: 0.88rem;
            font-weight: 500;
            color: {t['fg_soft']};
            letter-spacing: -0.01em;
        }}
        @keyframes qaPulse {{
            0%, 80%, 100% {{
                transform: scale(0.65);
                opacity: 0.38;
            }}
            40% {{
                transform: scale(1.12);
                opacity: 1;
            }}
        }}

        /* Login Status & Alert Glass Styling */
        .login-status-card {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0.65rem 0.9rem;
            border-radius: 14px;
            margin: 0.35rem 0 0.75rem 0;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            font-size: 0.85rem;
            font-weight: 500;
        }}
        .login-status-loading {{
            background: {t['subtle_bg']};
            border: 1px solid {t['border_illu']};
            color: {t['fg_soft']};
        }}
        .login-status-success {{
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.38);
            color: {'#6ee7b7' if dark else '#065f46'};
        }}
        [data-testid="stAlert"] {{
            border-radius: 14px !important;
            backdrop-filter: blur(16px) !important;
            -webkit-backdrop-filter: blur(16px) !important;
        }}

        /* Banner & Slide Card */
        .banner {{
            border-radius: 12px;
            padding: 0.55rem 0.95rem;
            font-size: 0.80rem;
            font-weight: 500;
            background: {t['banner_bg']};
            border: 1px solid {t['banner_border']};
            color: {t['banner_fg']};
            margin: 0.35rem 0 0.75rem 0;
        }}
        .slide-num {{
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {t['fg_muted']};
            margin-bottom: 0.3rem;
        }}
        .slide-title {{
            font-size: 1.4rem;
            font-weight: 700;
            color: {t['fg_strong']};
            margin-bottom: 0.85rem;
        }}
        .slide-point {{
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 0.6rem 0.85rem;
            margin-bottom: 0.45rem;
            border-radius: 12px;
            background: {t['subtle_bg']};
            border: 1px solid {t['border']};
            font-size: 0.92rem;
            color: {t['fg']};
        }}
        .slide-bullet {{
            width: 7px; height: 7px; border-radius: 50%;
            background: #34d399;
            margin-top: 7px;
            flex-shrink: 0;
        }}

        /* Responsive Mobile & Tablet (Desktop > 768px unchanged) */
        .stPlotlyChart, [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stForm"], iframe {{
            max-width: 100% !important;
        }}
        @media (max-width: 1024px) {{
            [data-testid="stHorizontalBlock"]:has([class*="st-key-sglass_kpi_"]) {{
                flex-wrap: wrap !important;
            }}
            [data-testid="stHorizontalBlock"]:has([class*="st-key-sglass_kpi_"]) > [data-testid="stColumn"] {{
                min-width: 175px !important;
                flex: 1 1 175px !important;
            }}
        }}
        @media (max-width: 768px) {{
            [data-testid="stMainBlockContainer"],
            .main .block-container {{
                padding: 0.6rem 0.7rem 1.25rem 0.7rem !important;
            }}
            [data-testid="stDataFrame"] {{
                overflow-x: auto !important;
            }}
            /* Compact 2-row floating topbar: Brand + Horizontal Actions on Row 1, Full-width Search on Row 2 */
            [class*="st-key-spatial_topbar"] {{
                border-radius: 20px !important;
                padding: 0.5rem 0.6rem !important;
                margin-bottom: 0.7rem !important;
            }}
            .topbar-brand, .topbar-brand > div {{
                min-width: 0 !important;
                overflow: hidden !important;
            }}
            .topbar-sub {{
                white-space: nowrap !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
            }}
            [class*="st-key-spatial_topbar"] > div > [data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: minmax(0, 1fr) auto !important;
                gap: 0.45rem 0.45rem !important;
                align-items: center !important;
            }}
            [class*="st-key-spatial_topbar"] > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {{
                order: 1;
                width: auto !important;
                min-width: 0 !important;
            }}
            [class*="st-key-spatial_topbar"] > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{
                order: 2;
                width: auto !important;
                min-width: 146px !important;
            }}
            [class*="st-key-spatial_topbar"] > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
                order: 3;
                grid-column: 1 / -1 !important;
                width: 100% !important;
                min-width: 0 !important;
            }}
            [class*="st-key-topbar_search"] {{
                padding: 0.08rem 0.25rem 0.08rem 0.45rem !important;
            }}
            [class*="st-key-topbar_search"] [data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: 26px minmax(0, 1fr) 36px !important;
                gap: 4px !important;
                align-items: center !important;
            }}
            [class*="st-key-topbar_actions"] [data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: minmax(36px, auto) repeat(3, minmax(0, 1fr)) !important;
                gap: 4px !important;
                align-items: center !important;
            }}
            [class*="st-key-topbar_actions"] [data-testid="stColumn"],
            [class*="st-key-topbar_search"] [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 0 !important;
                flex: none !important;
            }}
            [class*="st-key-topbar_actions"] button {{
                height: 2.05rem !important;
                min-height: 2.05rem !important;
                min-width: 0 !important;
                padding: 0 0.2rem !important;
            }}
            [class*="st-key-topbar_actions"] [data-testid="stPopover"] > button {{
                gap: 1px !important;
                padding: 0 0.26rem !important;
            }}
            div[data-baseweb="popover"],
            [data-testid="stPopoverBody"] {{
                max-width: calc(100vw - 1.2rem) !important;
                max-height: calc(100dvh - 5.5rem) !important;
                overflow-y: auto !important;
            }}
            [data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] {{
                gap: 0.32rem !important;
            }}
            [data-testid="stPopoverBody"] button {{
                justify-content: flex-start !important;
                text-align: left !important;
                white-space: nowrap !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
                min-height: 2.15rem !important;
            }}
            [class*="st-key-auth_shell"] [class*="st-key-topbar_actions"] {{
                width: fit-content !important;
                margin-left: auto !important;
                padding: 0.18rem 0.5rem !important;
            }}
            [class*="st-key-auth_shell"] [class*="st-key-topbar_actions"] button {{
                width: auto !important;
                padding: 0 0.7rem !important;
            }}

            /* Completely hide desktop spatial dock and remove reserved sidebar column space; use topbar grid dropdown */
            [class*="st-key-spatial_dock"] {{
                display: none !important;
            }}
            [data-testid="stColumn"]:has([class*="st-key-spatial_dock"]) {{
                display: none !important;
                width: 0 !important;
                min-width: 0 !important;
                max-width: 0 !important;
                padding: 0 !important;
                margin: 0 !important;
                flex: 0 0 0 !important;
            }}
            [data-testid="stHorizontalBlock"]:has([class*="st-key-spatial_dock"]) {{
                gap: 0 !important;
            }}
            [data-testid="stColumn"]:has([class*="st-key-spatial_workspace"]) {{
                width: 100% !important;
                max-width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 0 !important;
            }}

            [class*="st-key-spatial_workspace"] {{
                padding: 0.95rem 0.85rem !important;
                border-radius: 20px !important;
            }}
            [class*="st-key-sglass_"] {{
                padding: 0.85rem 0.9rem !important;
                border-radius: 16px !important;
            }}
            [class*="st-key-seg_"] {{
                border-radius: 16px !important;
            }}
            [class*="st-key-seg_"] [data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 4px !important;
            }}
            [class*="st-key-seg_"] [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 0 !important;
                flex: none !important;
            }}
            [class*="st-key-seg_"] button {{
                font-size: 0.76rem !important;
                padding: 0.22rem 0.35rem !important;
                white-space: nowrap !important;
            }}
            .unit-chip {{
                white-space: nowrap !important;
                display: inline-block !important;
                font-size: 0.68rem !important;
            }}
            .sp-title {{ font-size: 1.42rem !important; }}
            .hero-val {{ font-size: 1.95rem !important; }}
            .slide-title {{ font-size: 1.15rem !important; }}
        }}
        @media (max-width: 640px) {{
            [data-testid="stHorizontalBlock"]:has([class*="st-key-sglass_kpi_"]) > [data-testid="stColumn"] {{
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}
            [data-testid="stHorizontalBlock"]:has([class*="st-key-sglass_login"]) > [data-testid="stColumn"]:not(:has([class*="st-key-sglass_login"])),
            [class*="st-key-auth_shell"] [data-testid="stHorizontalBlock"]:has([class*="st-key-topbar_actions"]) > [data-testid="stColumn"]:not(:has([class*="st-key-topbar_actions"])) {{
                display: none !important;
            }}
            [class*="st-key-auth_shell"] div[style*="margin-top:5vh"] {{
                margin-top: 0.6rem !important;
                margin-bottom: 0.9rem !important;
            }}
            .hero-sub-grid {{
                grid-template-columns: 1fr;
            }}
            iframe {{
                height: 440px !important;
            }}
            [class*="st-key-auth_shell"] h1 {{
                font-size: 1.55rem !important;
            }}
            [class*="st-key-sglass_login"] {{
                padding: 1.25rem 1rem !important;
                border-radius: 20px !important;
            }}
        }}
        @media (max-width: 430px) {{
            [data-testid="stMainBlockContainer"],
            .main .block-container {{
                padding: 0.45rem 0.45rem 1.1rem 0.45rem !important;
            }}
            .topbar-title {{
                font-size: 0.76rem !important;
                letter-spacing: 0.12em !important;
            }}
            .topbar-sub {{
                font-size: 0.65rem !important;
            }}
            [class*="st-key-spatial_topbar"] > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{
                min-width: 138px !important;
            }}
            .sp-title {{ font-size: 1.25rem !important; }}
            .hero-val {{ font-size: 1.65rem !important; }}
            .kpi-val {{ font-size: 1.22rem !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def tpl(dark: bool) -> str:
    return "plotly_dark" if dark else "plotly_white"


def style_fig(fig, dark: bool, height: int | None = None, title: str | None = None):
    t = _tokens(dark)
    layout_kwargs = dict(
        template=tpl(dark),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=t["fg"], size=12),
        colorway=PALETTE,
        hoverlabel=dict(
            bgcolor=t["tooltip_bg"],
            bordercolor=t["tooltip_border"],
            font=dict(family="Inter, sans-serif", color=t["fg_strong"], size=12),
        ),
        margin=dict(l=10, r=10, t=40 if title else 22, b=14),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=t["fg_muted"]),
        ),
    )
    if height is not None:
        layout_kwargs["height"] = height
    if title is not None:
        layout_kwargs["title"] = dict(
            text=title,
            x=0.0,
            xanchor="left",
            font=dict(size=14, weight=600, color=t["fg_strong"]),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], tickfont=dict(color=t["fg_muted"], size=11))
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], tickfont=dict(color=t["fg_muted"], size=11))
    return fig


@contextmanager
def glass_panel(key: str):
    with st.container(key=key):
        yield


def page_header(title: str, subtitle: str = "", badge: str | None = None, eyebrow: str = "EXECUAI WORKSPACE"):
    badge_html = f'<span class="unit-chip">{badge}</span>' if badge else ""
    sub_html = f'<div class="sp-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="sp-head" style="display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;">
            <div>
                <div class="sp-eyebrow">{eyebrow}</div>
                <h1 class="sp-title">{title}</h1>
                {sub_html}
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_head(title: str, subtitle: str = ""):
    sub_html = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="sec-head"><div class="sec-title">{title}</div>{sub_html}</div>', unsafe_allow_html=True)


def loading_bubble_html(text: str = "ExecuAI is analysing your data...") -> str:
    return (
        '<div class="qa-loading-wrap" role="status" aria-live="polite">'
        '<div class="qa-loading-dots">'
        '<span class="qa-dot"></span><span class="qa-dot"></span><span class="qa-dot"></span>'
        '</div>'
        f'<span class="qa-loading-text">{text}</span>'
        '</div>'
    )


def login_status_html(text: str, tone: str = "loading") -> str:
    if tone == "success":
        return (
            '<div class="login-status-card login-status-success" role="status" aria-live="polite">'
            '<span>✓</span>'
            f'<span>{text}</span>'
            '</div>'
        )
    return (
        '<div class="login-status-card login-status-loading" role="status" aria-live="polite">'
        '<div class="qa-loading-dots">'
        '<span class="qa-dot"></span><span class="qa-dot"></span><span class="qa-dot"></span>'
        '</div>'
        f'<span>{text}</span>'
        '</div>'
    )


def status_pill(text: str, tone: str = "neutral") -> str:
    cls = {
        "Green": "pill-green",
        "Amber": "pill-amber",
        "Red": "pill-red",
        "green": "pill-green",
        "amber": "pill-amber",
        "red": "pill-red",
        "Low": "pill-green",
        "Medium": "pill-amber",
        "High": "pill-red",
        "Critical": "pill-red",
    }.get(tone, "pill-neutral")
    return f'<span class="status-pill {cls}">● {text}</span>'


def delta_pill(pct: float | None, direction: str = "higher_better") -> str:
    if pct is None or pd.isna(pct):
        return '<span class="delta-pill pill-neutral">–</span>'
    arrow = "↗" if pct > 0.5 else "↘" if pct < -0.5 else "→"
    good = (pct >= 0) if direction == "higher_better" else (pct <= 0)
    cls = "pill-green" if good else "pill-red"
    return f'<span class="delta-pill {cls}">{arrow} {pct:+.1f}%</span>'


def spatial_kpi_tile(col, name, val, unit, status, mom_pct, direction, att, icon_glyph, dark, highlight=False, key_suffix=None):
    safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", key_suffix or name)
    container_key = f"sglass_kpi_highlight_{safe_key}" if highlight else f"sglass_kpi_{safe_key}"
    pill_html = delta_pill(mom_pct, direction)
    with col:
        with st.container(key=container_key):
            st.markdown(
                f"""
                <div class="kpi-top">
                    <div class="kpi-label" title="{name}">{name}</div>
                    <span class="kpi-icon-badge">{icon_glyph}</span>
                </div>
                <div class="kpi-val">{fmt(val, unit)}</div>
                <div class="kpi-meta">
                    {pill_html}
                    <span>{att:.0f}% target · {status}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def kpi_card(col, name, val, unit, status, att, spark, dark, key_suffix=None):
    pill_cls = {"Green": "pill-green", "Amber": "pill-amber", "Red": "pill-red"}.get(status, "pill-neutral")
    line_col = {"Green": "#34d399", "Amber": "#fbbf24", "Red": "#f87171"}.get(status, "#60a5fa")
    fill_col = {
        "Green": "rgba(52, 211, 153, 0.14)",
        "Amber": "rgba(251, 191, 36, 0.14)",
        "Red": "rgba(248, 113, 113, 0.14)",
    }.get(status, "rgba(96, 165, 250, 0.14)")
    safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", key_suffix or name)
    att_text = f"{att:.0f}% target" if att is not None and not pd.isna(att) else "–"

    with col:
        with st.container(key=f"sglass_kpi_{safe_key}"):
            st.markdown(
                f"""
                <div class="kpi-top">
                    <div class="kpi-label" title="{name}">{name}</div>
                    <span class="status-pill {pill_cls}">● {status}</span>
                </div>
                <div class="kpi-val" style="font-size:1.35rem;">{fmt(val, unit)}</div>
                <div class="kpi-meta" style="margin-bottom:0.2rem;">
                    <span>{att_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            f = go.Figure(
                go.Scatter(
                    y=spark,
                    mode="lines",
                    line=dict(width=2, color=line_col, shape="spline", smoothing=0.6),
                    fill="tozeroy",
                    fillcolor=fill_col,
                    hoverinfo="skip",
                )
            )
            f.update_layout(
                height=38,
                margin=dict(l=0, r=0, t=2, b=0),
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                template=tpl(dark),
            )
            st.plotly_chart(f, **W_CHART, config={"displayModeBar": False}, key=f"sp_{name}")


def gauge(v, dark):
    t = _tokens(dark)
    bar_col = "#34d399" if v >= 75 else "#fbbf24" if v >= 50 else "#f87171"
    f = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=v,
            number={"suffix": "/100", "font": {"size": 30, "color": t["fg_strong"], "family": "Inter, sans-serif"}},
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=t["fg_muted"], tickfont=dict(color=t["fg_muted"], size=10)),
                bar=dict(color=bar_col, thickness=0.28),
                bgcolor="rgba(255, 255, 255, 0.06)",
                borderwidth=1,
                bordercolor=t["border"],
                steps=[
                    dict(range=[0, 50], color="rgba(239, 68, 68, 0.16)"),
                    dict(range=[50, 75], color="rgba(245, 158, 11, 0.16)"),
                    dict(range=[75, 100], color="rgba(52, 211, 153, 0.16)"),
                ],
            ),
        )
    )
    f.update_layout(
        height=205,
        margin=dict(l=18, r=18, t=18, b=4),
        template=tpl(dark),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=t["fg"]),
    )
    return f
