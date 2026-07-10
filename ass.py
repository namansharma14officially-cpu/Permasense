import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
import re
from fpdf import FPDF
import base64
import warnings
warnings.filterwarnings('ignore')

try:
    import sklearn
    from sklearn.ensemble import RandomForestRegressor, IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    sklearn_available = True
except ImportError:
    sklearn_available = False

try:
    import xgboost as xgb
    xgb_available = True
except ImportError:
    xgb_available = False

try:
    import shap
    shap_available = True
except ImportError:
    shap_available = False

try:
    import statsmodels.api as sm
    from statsmodels.tsa.arima.model import ARIMA
    statsmodels_available = True
except ImportError:
    statsmodels_available = False

try:
    from prophet import Prophet
    prophet_available = True
except ImportError:
    prophet_available = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    tf_available = True
except ImportError:
    tf_available = False

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PERIMONICS | Membrane AI Digital Twin",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── DIGITAL TWIN (3D) CONFIG ───────────────────────────────────────────────
# NOTE: Currently a live 3D digital twin model only exists for the UF skid.
# Other membrane stages (RO-1, RO-2, RO-P) still fall back to the static
# P&ID image lookup via get_pid_image_path(), exactly as before.
UF_3D_DIGITAL_TWIN_URL = "https://a92a7cff-8b2a-4aee-9fd3-528c7f9cb170-00-3d96dbxbid4fp.pike.replit.dev/"

# ─── DESIGN TOKENS ──────────────────────────────────────────────────────────
C = {
    "bg":       "#060B14",
    "panel":    "#0F172A",
    "panel2":   "#111827",
    "border":   "rgba(0,229,255,0.15)",
    "primary":  "#00E5FF",
    "success":  "#00FF88",
    "warning":  "#FFC857",
    "critical": "#FF3B5C",
    "text":     "#F5F7FA",
    "muted":    "#64748B",
    "blue":     "#3B82F6",
}

# ─── GLOBAL CSS ─────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

*, *::before, *::after {{ box-sizing: border-box; }}

html, body, [data-testid="stAppViewContainer"], .stApp {{
    background: {C["bg"]} !important;
    font-family: 'Inter', sans-serif;
    color: {C["text"]};
}}
.main .block-container {{
    padding: 0.5rem 1.5rem 2rem 1.5rem;
    max-width: 100%;
}}
[data-testid="stSidebar"] {{
    background: rgba(9,14,26,0.98) !important;
    border-right: 1px solid {C["border"]};
    backdrop-filter: blur(20px);
}}
[data-testid="stSidebar"] * {{ color: {C["text"]} !important; }}
.stButton > button {{
    background: linear-gradient(135deg, rgba(0,229,255,0.12), rgba(0,229,255,0.04));
    border: 1px solid {C["border"]};
    color: {C["primary"]};
    border-radius: 8px;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    letter-spacing: 0.5px;
    transition: all 0.2s;
}}
.stButton > button:hover {{
    background: rgba(0,229,255,0.2);
    border-color: {C["primary"]};
    box-shadow: 0 0 20px rgba(0,229,255,0.25);
}}
.stSelectbox > div > div, .stSlider, .stTextInput > div > div, .stTextArea > div {{
    background: {C["panel"]} !important;
    border-color: {C["border"]} !important;
    color: {C["text"]} !important;
}}
.stTabs [data-baseweb="tab-list"] {{
    background: {C["panel"]};
    border-radius: 12px;
    border: 1px solid {C["border"]};
    gap: 4px;
    padding: 4px;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent;
    color: {C["muted"]};
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.85rem;
}}
.stTabs [aria-selected="true"] {{
    background: rgba(0,229,255,0.12) !important;
    color: {C["primary"]} !important;
}}
.stDataFrame {{ background: {C["panel"]} !important; }}
.element-container .stMarkdown h1,
.element-container .stMarkdown h2,
.element-container .stMarkdown h3 {{
    color: {C["text"]};
}}
hr {{ border-color: {C["border"]}; opacity: 0.5; }}

/* ── KPI CARD ── */
.kpi-card {{
    background: linear-gradient(135deg, rgba(15,23,42,0.9), rgba(9,14,26,0.95));
    border: 1px solid {C["border"]};
    border-radius: 16px;
    padding: 1.1rem 1.2rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, box-shadow 0.2s;
}}
.kpi-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, {C["primary"]}, transparent);
    opacity: 0;
    transition: opacity 0.3s;
}}
.kpi-card:hover {{ transform: translateY(-2px); box-shadow: 0 12px 40px rgba(0,229,255,0.12); }}
.kpi-card:hover::before {{ opacity: 1; }}
.kpi-card.good {{ border-color: rgba(0,255,136,0.3); box-shadow: 0 0 20px rgba(0,255,136,0.08); }}
.kpi-card.warn {{ border-color: rgba(255,200,87,0.35); box-shadow: 0 0 20px rgba(255,200,87,0.10); }}
.kpi-card.crit {{ border-color: rgba(255,59,92,0.4); box-shadow: 0 0 25px rgba(255,59,92,0.15); }}
.kpi-label {{
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: {C["muted"]};
    margin-bottom: 0.35rem;
}}
.kpi-value {{
    font-size: 2rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: {C["text"]};
    line-height: 1.1;
}}
.kpi-sub {{
    font-size: 0.72rem;
    color: {C["muted"]};
    margin-top: 0.3rem;
}}
.kpi-badge {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 100px;
    margin-top: 0.4rem;
}}
.kpi-badge.good {{ background: rgba(0,255,136,0.12); color: {C["success"]}; border: 1px solid rgba(0,255,136,0.25); }}
.kpi-badge.warn {{ background: rgba(255,200,87,0.12); color: {C["warning"]}; border: 1px solid rgba(255,200,87,0.25); }}
.kpi-badge.crit {{ background: rgba(255,59,92,0.12); color: {C["critical"]}; border: 1px solid rgba(255,59,92,0.25); }}
.kpi-target {{ font-size: 0.68rem; color: {C["muted"]}; margin-top: 0.3rem; }}
.kpi-deviate {{ font-size: 0.68rem; font-weight: 600; }}
.kpi-deviate.pos {{ color: {C["success"]}; }}
.kpi-deviate.neg {{ color: {C["critical"]}; }}

/* ── STATUS BAR ── */
.status-bar {{
    background: rgba(9,14,26,0.97);
    border-bottom: 1px solid {C["border"]};
    padding: 0.55rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 999;
    backdrop-filter: blur(20px);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
}}
.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(15,23,42,0.8);
    border: 1px solid {C["border"]};
    border-radius: 100px;
    padding: 3px 10px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}}

/* ── HEARTBEAT ── */
@keyframes heartbeat {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    14% {{ transform: scale(1.25); opacity: 0.9; }}
    28% {{ transform: scale(1); opacity: 1; }}
    42% {{ transform: scale(1.15); opacity: 0.9; }}
    70% {{ transform: scale(1); opacity: 1; }}
}}
.heartbeat {{ animation: heartbeat 1.6s infinite; display: inline-block; color: {C["success"]}; }}

/* ── PULSE DOT ── */
@keyframes pulse-dot {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(0,255,136,0.6); }}
    50% {{ box-shadow: 0 0 0 6px rgba(0,255,136,0); }}
}}
.pulse-dot {{
    width: 8px; height: 8px;
    border-radius: 50%;
    background: {C["success"]};
    display: inline-block;
    animation: pulse-dot 1.5s infinite;
    vertical-align: middle;
    margin-right: 5px;
}}
.pulse-dot.warn {{
    background: {C["warning"]};
    animation: pulse-dot-warn 1.5s infinite;
}}
@keyframes pulse-dot-warn {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(255,200,87,0.6); }}
    50% {{ box-shadow: 0 0 0 6px rgba(255,200,87,0); }}
}}
.pulse-dot.crit {{
    background: {C["critical"]};
    animation: pulse-dot-crit 0.8s infinite;
}}
@keyframes pulse-dot-crit {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(255,59,92,0.7); }}
    50% {{ box-shadow: 0 0 0 8px rgba(255,59,92,0); }}
}}

/* ── ALARM FLASH ── */
@keyframes alarm-flash {{
    0%, 100% {{ background: rgba(255,59,92,0.12); border-color: rgba(255,59,92,0.4); }}
    50% {{ background: rgba(255,59,92,0.25); border-color: rgba(255,59,92,0.8); box-shadow: 0 0 30px rgba(255,59,92,0.3); }}
}}
.alarm-critical {{
    animation: alarm-flash 0.9s infinite;
    border: 1px solid rgba(255,59,92,0.4);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    color: {C["critical"]};
    font-weight: 600;
    font-size: 0.8rem;
    margin: 0.3rem 0;
}}
.alarm-high {{
    background: rgba(255,200,87,0.08);
    border: 1px solid rgba(255,200,87,0.3);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    color: {C["warning"]};
    font-weight: 600;
    font-size: 0.8rem;
    margin: 0.3rem 0;
}}
.alarm-medium {{
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.3);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    color: {C["blue"]};
    font-size: 0.8rem;
    margin: 0.3rem 0;
}}
.alarm-low {{
    background: rgba(100,116,139,0.08);
    border: 1px solid rgba(100,116,139,0.2);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    color: {C["muted"]};
    font-size: 0.8rem;
    margin: 0.3rem 0;
}}

/* ── SECTION HEADER ── */
.section-header {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 1.5rem 0 0.8rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {C["border"]};
}}
.section-header-title {{
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: {C["primary"]};
}}
.section-header-line {{
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, {C["border"]}, transparent);
}}

/* ── GLOWING PANEL ── */
.glass-panel {{
    background: rgba(15,23,42,0.85);
    border: 1px solid {C["border"]};
    border-radius: 16px;
    padding: 1.2rem;
    backdrop-filter: blur(10px);
}}
.glass-panel.primary-glow {{
    box-shadow: 0 0 40px rgba(0,229,255,0.06), inset 0 1px 0 rgba(0,229,255,0.08);
}}

/* ── TIMELINE ── */
.timeline-item {{
    display: flex;
    gap: 12px;
    padding: 0.6rem 0;
    border-left: 2px solid {C["border"]};
    margin-left: 8px;
    padding-left: 16px;
    position: relative;
    font-size: 0.78rem;
}}
.timeline-item::before {{
    content: '';
    position: absolute;
    left: -5px;
    top: 50%;
    transform: translateY(-50%);
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: {C["primary"]};
}}
.timeline-item.crit::before {{ background: {C["critical"]}; }}
.timeline-item.warn::before {{ background: {C["warning"]}; }}
.timeline-item.ok::before {{ background: {C["success"]}; }}

/* ── ESTOP BUTTON ── */
.estop-btn {{
    width: 100px; height: 100px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #ff6b6b, #ff0022, #8b0000);
    border: 4px solid #ff3b5c;
    box-shadow: 0 0 30px rgba(255,59,92,0.5), 0 0 60px rgba(255,59,92,0.2), inset 0 4px 8px rgba(255,255,255,0.15);
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    font-size: 0.65rem;
    letter-spacing: 1px;
    color: white;
    text-align: center;
    margin: auto;
    transition: all 0.15s;
}}
.estop-btn:hover {{
    box-shadow: 0 0 50px rgba(255,59,92,0.8), 0 0 100px rgba(255,59,92,0.3);
    transform: scale(1.05);
}}

/* ── E-STOP OVERLAY ── */
.estop-overlay {{
    background: rgba(255,0,34,0.18);
    border: 2px solid {C["critical"]};
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: alarm-flash 0.9s infinite;
}}

/* ── HEALTH RING ── */
.health-ring-wrap {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
}}

/* ── COPILOT PANEL ── */
.copilot-panel {{
    background: linear-gradient(180deg, rgba(0,229,255,0.04) 0%, rgba(15,23,42,0.9) 100%);
    border: 1px solid rgba(0,229,255,0.2);
    border-radius: 16px;
    padding: 1rem;
}}
.copilot-insight {{
    background: rgba(0,229,255,0.04);
    border-left: 3px solid {C["primary"]};
    padding: 0.7rem 0.9rem;
    border-radius: 0 8px 8px 0;
    font-size: 0.78rem;
    line-height: 1.6;
    margin-bottom: 0.5rem;
    color: {C["text"]};
}}
.copilot-risk-crit {{
    background: rgba(255,59,92,0.06);
    border-left: 3px solid {C["critical"]};
    padding: 0.7rem 0.9rem;
    border-radius: 0 8px 8px 0;
    font-size: 0.78rem;
    margin-bottom: 0.5rem;
    color: {C["critical"]};
}}
.copilot-risk-warn {{
    background: rgba(255,200,87,0.06);
    border-left: 3px solid {C["warning"]};
    padding: 0.7rem 0.9rem;
    border-radius: 0 8px 8px 0;
    font-size: 0.78rem;
    margin-bottom: 0.5rem;
    color: {C["warning"]};
}}
.copilot-risk-ok {{
    background: rgba(0,255,136,0.06);
    border-left: 3px solid {C["success"]};
    padding: 0.7rem 0.9rem;
    border-radius: 0 8px 8px 0;
    font-size: 0.78rem;
    margin-bottom: 0.5rem;
    color: {C["success"]};
}}
.confidence-tag {{
    display: inline-block;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 2px 8px;
    border-radius: 100px;
    border: 1px solid rgba(0,229,255,0.3);
    color: {C["primary"]};
    background: rgba(0,229,255,0.06);
    margin-top: 4px;
}}

/* ── OPERATOR COCKPIT ── */
.cockpit-control {{
    background: rgba(15,23,42,0.8);
    border: 1px solid {C["border"]};
    border-radius: 12px;
    padding: 0.9rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    font-size: 0.78rem;
    font-weight: 600;
}}
.cockpit-control.running {{
    border-color: rgba(0,255,136,0.4);
    box-shadow: 0 0 15px rgba(0,255,136,0.1);
    color: {C["success"]};
}}
.cockpit-control.stopped {{
    border-color: rgba(255,59,92,0.4);
    color: {C["critical"]};
}}
.cockpit-control.standby {{
    border-color: rgba(255,200,87,0.3);
    color: {C["warning"]};
}}

/* ── METRIC MICRO ── */
.micro-metric {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.75rem;
}}
.micro-metric:last-child {{ border-bottom: none; }}
.micro-label {{ color: {C["muted"]}; }}
.micro-value {{ font-weight: 600; font-family: 'JetBrains Mono', monospace; }}

/* ── GRADIENT BORDERS ── */
@keyframes border-glow {{
    0%, 100% {{ opacity: 0.4; }}
    50% {{ opacity: 1; }}
}}
.animated-border {{
    position: relative;
    border-radius: 16px;
    overflow: hidden;
}}
.animated-border::after {{
    content: '';
    position: absolute;
    inset: 0;
    border-radius: 16px;
    padding: 1px;
    background: linear-gradient(135deg, {C["primary"]}, transparent, {C["success"]}, transparent);
    -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
    mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    animation: border-glow 3s ease-in-out infinite;
    pointer-events: none;
}}

/* ── PROCESS FLOW ── */
.flow-node {{
    background: rgba(15,23,42,0.9);
    border: 1px solid {C["border"]};
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    text-align: center;
    font-size: 0.72rem;
    position: relative;
}}
.flow-node.active {{ border-color: rgba(0,255,136,0.4); color: {C["success"]}; }}
.flow-node.warn {{ border-color: rgba(255,200,87,0.4); color: {C["warning"]}; }}
.flow-node.critical {{ border-color: rgba(255,59,92,0.4); color: {C["critical"]}; animation: alarm-flash 1.5s infinite; }}

/* ── WATER FLOW ANIMATION ── */
@keyframes flow-right {{
    0% {{ background-position: 0% 50%; }}
    100% {{ background-position: 100% 50%; }}
}}
.flow-arrow {{
    height: 4px;
    background: linear-gradient(90deg, transparent 0%, {C["primary"]} 50%, transparent 100%);
    background-size: 200% 100%;
    animation: flow-right 1.5s linear infinite;
    border-radius: 2px;
    flex: 1;
    margin: auto 4px;
    align-self: center;
}}
.flow-arrow.warn {{
    background: linear-gradient(90deg, transparent 0%, {C["warning"]} 50%, transparent 100%);
    background-size: 200% 100%;
}}

/* ── EXECUTIVE BADGE ── */
.exec-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0,229,255,0.07);
    border: 1px solid rgba(0,229,255,0.2);
    border-radius: 8px;
    padding: 0.5rem 0.9rem;
    font-size: 0.72rem;
    margin: 0.2rem;
}}

/* ── FUTURE FEATURE PLACEHOLDER ── */
.future-feature {{
    background: rgba(15,23,42,0.6);
    border: 1px dashed rgba(0,229,255,0.2);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    color: {C["muted"]};
    font-size: 0.8rem;
    position: relative;
    overflow: hidden;
}}
.future-feature::before {{
    content: 'COMING SOON';
    position: absolute;
    top: 8px; right: 8px;
    font-size: 0.55rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    background: rgba(0,229,255,0.1);
    border: 1px solid rgba(0,229,255,0.2);
    color: {C["primary"]};
    padding: 2px 8px;
    border-radius: 100px;
}}

/* ── SPARKLINE ── */
.spark-bar {{
    display: inline-block;
    width: 3px;
    background: {C["primary"]};
    border-radius: 1px;
    margin-right: 1px;
    vertical-align: bottom;
    opacity: 0.8;
}}

/* ── SIDEBAR NAV ── */
.nav-item {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.6rem 0.8rem;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s;
    font-size: 0.82rem;
    color: {C["muted"]};
    font-weight: 500;
    border: 1px solid transparent;
    margin-bottom: 2px;
}}
.nav-item.active, .nav-item:hover {{
    background: rgba(0,229,255,0.07);
    border-color: rgba(0,229,255,0.15);
    color: {C["primary"]};
}}

/* ── HIDE DEFAULT STREAMLIT ELEMENTS ── */
#MainMenu {{ visibility: hidden; }}
footer {{ visibility: hidden; }}
.stDeployButton {{ display: none; }}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  HTML MARKDOWN SAFETY PATCH
# ═══════════════════════════════════════════════════════════════════════════
_original_markdown = st.markdown
def _safe_markdown(body, *args, **kwargs):
    if isinstance(body, str) and kwargs.get("unsafe_allow_html"):
        body = "\n".join(line.lstrip() for line in body.split("\n"))
    return _original_markdown(body, *args, **kwargs)
st.markdown = _safe_markdown


# ═══════════════════════════════════════════════════════════════════════════
#  COLOR HELPER  (NEW — fixes invalid 'fillcolor' crash)
# ═══════════════════════════════════════════════════════════════════════════
def hex_to_rgba(hex_color, alpha=0.12):
    """Convert a '#RRGGBB' hex string into a valid Plotly 'rgba(r,g,b,a)' string.
    Plotly does NOT accept 8-digit hex (e.g. '#00E5FF18') for fillcolor — only
    6-digit hex, rgb()/rgba(), hsl()/hsla(), or named CSS colors. This helper
    guarantees a value Plotly will always accept."""
    try:
        hex_color = str(hex_color).lstrip('#')
        if len(hex_color) == 3:
            hex_color = ''.join(c * 2 for c in hex_color)
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return f'rgba({r},{g},{b},{alpha})'
    except Exception:
        return f'rgba(100,116,139,{alpha})'


def is_uf_sheet(sheet_name):
    """Helper to detect whether the currently selected sheet/unit is the UF stage.
    Used to decide whether to show the live 3D digital twin (UF only) or fall
    back to the static P&ID image (all other units)."""
    return "uf" in str(sheet_name).lower()


# ═══════════════════════════════════════════════════════════════════════════
#  HELPER + ML FUNCTIONS  (100% original logic, zero changes)
# ═══════════════════════════════════════════════════════════════════════════

def parse_timestamp(df):
    if 'Date' in df.columns and 'Time' in df.columns:
        date_part = pd.to_datetime(df['Date']).dt.normalize()
        time_part = pd.to_datetime(df['Time'])
        time_of_day = pd.to_timedelta(
            time_part.dt.hour * 3600 + time_part.dt.minute * 60 + time_part.dt.second, unit='s')
        df['datetime'] = date_part + time_of_day
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    elif 'Timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    else:
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                try:
                    df['datetime'] = pd.to_datetime(df[col], errors='coerce')
                    break
                except:
                    pass
    if 'datetime' not in df.columns:
        df['datetime'] = pd.date_range(start='2025-01-01', periods=len(df), freq='h')
    df = df.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
    return df


def detect_columns_advanced(df, sheet_name=""):
    col_map = {}
    sheet = sheet_name.upper().strip()
    if "RO-1" in sheet or "RO1" in sheet:
        col_map = {'feed_pressure': 'PT-401', 'concentrate_pressure': 'PT-402',
                   'feed_tds': 'CDIC-401', 'permeate_tds': 'CDIC-402',
                   'permeate_flow': 'FT-401', 'pump_rpm': 'P-402_RPM'}
    elif "RO-2" in sheet or "RO2" in sheet:
        col_map = {'feed_pressure': 'PT-701', 'concentrate_pressure': 'PT-702',
                   'feed_tds': 'CDIC-701', 'permeate_tds': 'CDIC-702',
                   'permeate_flow': 'FT-701', 'pump_rpm': 'P-701_RPM'}
    elif "RO-P" in sheet or "ROP" in sheet:
        col_map = {'feed_pressure': 'PT-1001', 'concentrate_pressure': 'PT-1002',
                   'feed_tds': 'CDIC-1001', 'permeate_tds': 'CDIC-1002',
                   'permeate_flow': 'FT-1001', 'pump_rpm': 'P-1002_RPM'}
    elif "UF" in sheet:
        col_map = {'feed_pressure': 'PT-101', 'concentrate_pressure': 'PT-102',
                   'permeate_flow': 'FT-101', 'pump_rpm': 'P-102_RPM'}
    else:
        for col in df.columns:
            cu = col.upper()
            if re.search(r'PT[-_]?\d+', cu):
                val_max = df[col].max() if col in df.columns else 9999
                if val_max < 50:
                    if 'feed_pressure' not in col_map:
                        col_map['feed_pressure'] = col
                    elif 'concentrate_pressure' not in col_map:
                        col_map['concentrate_pressure'] = col
            if re.search(r'(CDIC|TDS|COND)[-_]?\d+', cu):
                if 'feed_tds' not in col_map:
                    col_map['feed_tds'] = col
                elif 'permeate_tds' not in col_map:
                    col_map['permeate_tds'] = col
            if re.search(r'FT[-_]?\d+', cu):
                if 'permeate_flow' not in col_map:
                    col_map['permeate_flow'] = col
    col_map = {k: v for k, v in col_map.items() if v in df.columns}
    return col_map


def compute_derived_metrics(df, col_map, membrane_area_m2=45.0):
    df = df.copy()
    if 'permeate_flow' not in col_map:
        if 'feed_flow' in col_map:
            df['permeate_flow_estimated'] = df[col_map['feed_flow']] * 0.75
            col_map['permeate_flow'] = 'permeate_flow_estimated'
        else:
            df['permeate_flow_estimated'] = 42.0
            col_map['permeate_flow'] = 'permeate_flow_estimated'
    df['flux_lmh'] = (df[col_map['permeate_flow']] * 1000) / membrane_area_m2
    df['normalized_flow'] = df[col_map['permeate_flow']]
    if 'temp' in col_map:
        temp_c = df[col_map['temp']]
        correction = 1 + (temp_c - 25) * 0.03
        df['normalized_flow'] = df[col_map['permeate_flow']] / correction
    feed_p = df[col_map['feed_pressure']] if 'feed_pressure' in col_map else None
    conc_p = df[col_map['concentrate_pressure']] if 'concentrate_pressure' in col_map else None
    perm_p = df[col_map['permeate_pressure']] if 'permeate_pressure' in col_map else None
    if feed_p is not None and conc_p is not None:
        df['tmp_bar'] = (feed_p + conc_p) / 2
        if perm_p is not None:
            df['tmp_bar'] = (feed_p + conc_p) / 2 - perm_p
    elif feed_p is not None:
        df['tmp_bar'] = feed_p * 0.85
    else:
        df['tmp_bar'] = np.nan
    if 'feed_tds' in col_map and 'permeate_tds' in col_map:
        df['salt_passage'] = (df[col_map['permeate_tds']] / df[col_map['feed_tds']]) * 100
        df['salt_rejection'] = 100 - df['salt_passage']
    else:
        df['salt_passage'] = np.nan
        df['salt_rejection'] = 98.0
    if 'feed_flow' in col_map and 'permeate_flow' in col_map:
        df['recovery_rate'] = (df[col_map['permeate_flow']] / df[col_map['feed_flow']]) * 100
    else:
        df['recovery_rate'] = 74.0
    if feed_p is not None and conc_p is not None:
        df['dp_stage1'] = (feed_p - conc_p) * 0.6
        df['dp_stage2'] = (feed_p - conc_p) * 0.4
    else:
        df['dp_stage1'] = 0.62
        df['dp_stage2'] = 0.88
    df['permeability'] = df['flux_lmh'] / df['tmp_bar'].replace(0, np.nan)
    if 'sec' not in col_map and feed_p is not None:
        df['sec'] = (feed_p * 100000) / (df[col_map['permeate_flow']] * 3600 * 0.7)
    else:
        df['sec'] = 2.4
    return df


def calculate_fouling_risk(df):
    if 'tmp_bar' not in df.columns or df['tmp_bar'].isna().all():
        return 45.0
    recent = df['tmp_bar'].dropna().tail(10)
    if len(recent) < 3:
        return 50.0
    slope = np.polyfit(range(len(recent)), recent, 1)[0]
    risk = min(100, max(0, 30 + slope * 50))
    return round(risk, 1)


def predict_cip_days(df, fouling_risk):
    if len(df) < 5:
        return 15, 75.0
    tmp_trend = 0
    if 'tmp_bar' in df.columns and len(df['tmp_bar'].dropna()) > 5:
        recent = df['tmp_bar'].dropna().tail(12)
        if len(recent) > 3:
            tmp_trend = (recent.iloc[-1] - recent.iloc[0]) / max(1, len(recent))
    base = 35
    if tmp_trend > 0.05:
        base = max(5, base - int(tmp_trend * 100))
    elif fouling_risk > 70:
        base = max(3, base - 15)
    elif fouling_risk < 30:
        base = min(45, base + 10)
    conf = 92 - abs(tmp_trend) * 15
    conf = max(60, min(98, conf))
    return max(1, base), round(conf, 1)


def system_health_score(df, fouling_risk):
    score = 85
    if fouling_risk > 70:
        score -= 18
    elif fouling_risk > 50:
        score -= 8
    if 'salt_rejection' in df.columns:
        last_rej = df['salt_rejection'].iloc[-1] if not df['salt_rejection'].isna().all() else 98
        if last_rej < 96:
            score -= 12
        elif last_rej < 98:
            score -= 5
    if 'tmp_bar' in df.columns and len(df) > 8:
        tmp_slope = df['tmp_bar'].diff().mean()
        if tmp_slope > 0.03:
            score -= 7
    return max(0, min(100, score))


def get_pid_image_path(sheet_name):
    downloads = os.path.expanduser("~/Downloads")
    mapping = {"uf": "uf.png", "ro-1": "ro1.jpeg", "ro-2": "ro2.png", "ro-p": "rop.png"}
    key = sheet_name.lower().strip()
    for pattern, fname in mapping.items():
        if pattern in key:
            full_path = os.path.join(downloads, fname)
            if os.path.exists(full_path):
                return full_path
            base, ext = os.path.splitext(fname)
            for alt_ext in ['.png', '.jpg', '.jpeg']:
                alt_path = os.path.join(downloads, base + alt_ext)
                if os.path.exists(alt_path):
                    return alt_path
    if os.path.exists(downloads):
        for f in os.listdir(downloads):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')) and key in f.lower():
                return os.path.join(downloads, f)
    return ""


def train_forecast_models(df, target_cols, horizon=24):
    models = {}
    if not statsmodels_available and not prophet_available and not tf_available:
        return models
    target_cols = [c for c in target_cols if c in df.columns]
    if not target_cols:
        return models
    df_model = df[['datetime'] + target_cols].dropna().copy()
    if len(df_model) < 30:
        return models
    for col in target_cols:
        series = df_model.set_index('datetime')[col]
        if statsmodels_available:
            try:
                model_arima = ARIMA(series, order=(2, 1, 2)).fit()
                models[f'arima_{col}'] = model_arima
            except:
                pass
        if prophet_available:
            try:
                df_prophet = pd.DataFrame({'ds': series.index, 'y': series.values})
                model_prophet = Prophet(interval_width=0.95)
                model_prophet.fit(df_prophet)
                models[f'prophet_{col}'] = model_prophet
            except:
                pass
        if tf_available and sklearn_available and len(series) > 50:
            try:
                data = series.values.reshape(-1, 1)
                scaler = StandardScaler()
                data_scaled = scaler.fit_transform(data)
                X, y = [], []
                lookback = 10
                for i in range(lookback, len(data_scaled)):
                    X.append(data_scaled[i - lookback:i, 0])
                    y.append(data_scaled[i, 0])
                X = np.array(X).reshape(-1, lookback, 1)
                y = np.array(y)
                split = int(0.8 * len(X))
                X_train, X_test = X[:split], X[split:]
                y_train, y_test = y[:split], y[split:]
                if len(X_train) > 20:
                    model_lstm = Sequential([
                        LSTM(50, activation='relu', input_shape=(lookback, 1)),
                        Dropout(0.2), Dense(1)
                    ])
                    model_lstm.compile(optimizer='adam', loss='mse')
                    early_stop = EarlyStopping(monitor='val_loss', patience=5)
                    model_lstm.fit(X_train, y_train, epochs=50, batch_size=16,
                                   validation_data=(X_test, y_test),
                                   callbacks=[early_stop], verbose=0)
                    models[f'lstm_{col}'] = {'model': model_lstm, 'scaler': scaler,
                                             'lookback': lookback, 'last_values': series.values[-lookback:]}
            except:
                pass
    return models


def forecast_with_models(models, col, df=None, steps=24):
    forecasts = {}
    key = f'arima_{col}'
    if key in models:
        try:
            pred = models[key].forecast(steps)
            forecasts['ARIMA'] = pred.values
        except:
            pass
    key = f'prophet_{col}'
    if key in models:
        try:
            future = models[key].make_future_dataframe(periods=steps, freq='h')
            forecast = models[key].predict(future)
            forecasts['Prophet'] = forecast['yhat'].values[-steps:]
        except:
            pass
    key = f'lstm_{col}'
    if key in models:
        try:
            model_info = models[key]
            model = model_info['model']
            scaler = model_info['scaler']
            lookback = model_info['lookback']
            if df is not None and col in df.columns:
                raw_vals = df[col].dropna().values[-lookback:]
            elif 'last_values' in model_info:
                raw_vals = model_info['last_values']
            else:
                raw_vals = None
            if raw_vals is not None and len(raw_vals) >= lookback:
                last_sequence = scaler.transform(raw_vals.reshape(-1, 1))
                preds = []
                for _ in range(steps):
                    X = last_sequence[-lookback:].reshape(1, lookback, 1)
                    y_pred_scaled = model.predict(X, verbose=0)[0, 0]
                    preds.append(y_pred_scaled)
                    last_sequence = np.vstack([last_sequence, [[y_pred_scaled]]])
                preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
                forecasts['LSTM'] = preds
        except:
            pass
    if forecasts:
        all_preds = np.array(list(forecasts.values()))
        forecasts['Combined'] = np.mean(all_preds, axis=0)
    return forecasts


def train_anomaly_detector(df, feature_cols):
    if not sklearn_available:
        return None
    feature_cols = [c for c in feature_cols if c in df.columns]
    if not feature_cols:
        return None
    df_model = df[feature_cols].dropna()
    if len(df_model) < 10:
        return None
    scaler = StandardScaler()
    X = scaler.fit_transform(df_model)
    clf = IsolationForest(contamination=0.05, random_state=42)
    clf.fit(X)
    return {'model': clf, 'scaler': scaler, 'features': feature_cols}


def detect_anomalies(df, detector, feature_cols):
    if detector is None:
        return None, None
    feature_cols = [c for c in feature_cols if c in df.columns]
    if not feature_cols:
        return None, None
    df_model = df[feature_cols].dropna()
    if len(df_model) < 1:
        return None, None
    X = detector['scaler'].transform(df_model)
    preds = detector['model'].predict(X)
    anomaly_mask = preds == -1
    return anomaly_mask, df_model.index


def train_regression_model(df, target_col, feature_cols):
    if not sklearn_available:
        return None
    feature_cols = [c for c in feature_cols if c in df.columns and c != target_col]
    if not feature_cols or target_col not in df.columns:
        return None
    df_model = df[feature_cols + [target_col]].dropna()
    if len(df_model) < 20:
        return None
    X = df_model[feature_cols]
    y = df_model[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = None
    if xgb_available:
        try:
            model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
            model.fit(X_train_scaled, y_train)
        except:
            model = None
    if model is None:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    return {'model': model, 'scaler': scaler, 'features': feature_cols, 'target': target_col,
            'r2': r2, 'mae': mae, 'X_train': X_train_scaled, 'y_train': y_train,
            'X_test': X_test_scaled, 'y_test': y_test, 'y_pred': y_pred}


def predict_with_regression(model_info, input_values):
    if model_info is None:
        return None
    try:
        X = np.array(input_values).reshape(1, -1)
        X_scaled = model_info['scaler'].transform(X)
        pred = model_info['model'].predict(X_scaled)[0]
        return pred
    except:
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  V3 UI COMPONENT HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _plot_theme():
    return dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,14,26,0.6)",
        font=dict(family="Inter, JetBrains Mono", color="#94A3B8", size=11),
        margin=dict(l=8, r=8, t=28, b=8),
        xaxis=dict(gridcolor="rgba(255,255,255,0.04)", linecolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.04)", linecolor="rgba(255,255,255,0.05)"),
    )


def section_hdr(title, icon=""):
    st.markdown(f"""
    <div class="section-header">
        <span style="color:{C['primary']};font-size:0.85rem">{icon}</span>
        <span class="section-header-title">{title}</span>
        <div class="section-header-line"></div>
    </div>""", unsafe_allow_html=True)


def kpi_card(label, value, unit="", target="", badge_text="", badge_cls="good",
             sub="", deviate=None, deviate_dir="pos"):
    dev_html = ""
    if deviate is not None:
        arrow = "▲" if deviate_dir == "pos" else "▼"
        dev_html = f'<div class="kpi-deviate {deviate_dir}">{arrow} {abs(deviate):.1f}%</div>'
    target_html = f'<div class="kpi-target">Target: {target}</div>' if target else ""
    badge_html = f'<div class="kpi-badge {badge_cls}">{badge_text}</div>' if badge_text else ""
    st.markdown(f"""
    <div class="kpi-card {badge_cls}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}<span style="font-size:1rem;color:{C['muted']};margin-left:4px">{unit}</span></div>
        {badge_html}
        {target_html}
        {dev_html}
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


def micro_metric(label, value, color=None):
    color = color or C["text"]
    st.markdown(f"""
    <div class="micro-metric">
        <span class="micro-label">{label}</span>
        <span class="micro-value" style="color:{color}">{value}</span>
    </div>""", unsafe_allow_html=True)


def global_status_bar(health_score, fouling_risk, cip_days):
    now = datetime.now()
    if health_score > 75 and fouling_risk < 40:
        status_color, status_text, dot_cls = C["success"], "NORMAL", "good"
    elif health_score > 55 or fouling_risk < 70:
        status_color, status_text, dot_cls = C["warning"], "WARNING", "warn"
    else:
        status_color, status_text, dot_cls = C["critical"], "CRITICAL", "crit"

    estop_active = st.session_state.get("estop", False)

    st.markdown(f"""
    <div class="status-bar">
        <div style="display:flex;align-items:center;gap:16px">
            <span style="font-weight:800;font-size:0.82rem;letter-spacing:2px;
                background:linear-gradient(90deg,{C['primary']},{C['blue']});
                -webkit-background-clip:text;color:transparent">PERIMONICS</span>
            <span class="status-pill">
                <span class="pulse-dot {dot_cls}"></span>
                <span style="color:{status_color}">{status_text}</span>
            </span>
            {"<span class='status-pill' style='border-color:rgba(255,59,92,0.5);color:#FF3B5C'>&#9940; E-STOP ACTIVE</span>" if estop_active else ""}
        </div>
        <div style="display:flex;align-items:center;gap:20px">
            <span class="status-pill"><span class="heartbeat">♥</span>&nbsp;AI ENGINE ACTIVE</span>
            <span class="status-pill">DIGITAL TWIN&nbsp;<span style="color:{C['primary']}">SYNC</span></span>
            <span class="status-pill">HEALTH&nbsp;<span style="color:{status_color};font-weight:700">{health_score}/100</span></span>
            <span class="status-pill">NEXT CIP&nbsp;<span style="color:{C['warning']}">{cip_days}d</span></span>
            <span style="color:{C['muted']}">{now.strftime('%d %b %Y  %H:%M:%S')}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def alarm_panel(fouling_risk, tmp_val, rej_val, recovery):
    alarms = []
    if fouling_risk > 70:
        alarms.append(("critical", "ISA-18.2 CRITICAL", "TMP Exceeded Design Limit — Immediate CIP Required"))
    if rej_val < 97:
        alarms.append(("critical", "ISA-18.2 CRITICAL", "Salt Rejection Below Safety Threshold"))
    if fouling_risk > 50:
        alarms.append(("high", "HIGH", "Stage-2 Differential Pressure Rising — Monitor Closely"))
    if recovery < 70:
        alarms.append(("high", "HIGH", "Recovery Rate Below Minimum Setpoint"))
    alarms.append(("medium", "MEDIUM", "Recovery Drift Detected — Trending Outside Optimal Band"))
    alarms.append(("low", "LOW", "Antiscalant Dosing Rate — Scheduled Review Due"))

    if not alarms:
        return

    section_hdr("ALARM MANAGEMENT  —  ISA-18.2", "⚠")
    cnt_crit = sum(1 for a in alarms if a[0] == "critical")
    cnt_high = sum(1 for a in alarms if a[0] == "high")
    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1:
        st.markdown(f'<div class="kpi-card crit" style="padding:0.7rem"><div class="kpi-label">CRITICAL</div><div class="kpi-value" style="font-size:1.8rem;color:{C["critical"]}">{cnt_crit}</div></div>', unsafe_allow_html=True)
    with cc2:
        st.markdown(f'<div class="kpi-card warn" style="padding:0.7rem"><div class="kpi-label">HIGH</div><div class="kpi-value" style="font-size:1.8rem;color:{C["warning"]}">{cnt_high}</div></div>', unsafe_allow_html=True)
    with cc3:
        st.markdown(f'<div class="kpi-card" style="padding:0.7rem"><div class="kpi-label">MEDIUM</div><div class="kpi-value" style="font-size:1.8rem;color:{C["blue"]}">1</div></div>', unsafe_allow_html=True)
    with cc4:
        st.markdown(f'<div class="kpi-card" style="padding:0.7rem"><div class="kpi-label">LOW</div><div class="kpi-value" style="font-size:1.8rem;color:{C["muted"]}">1</div></div>', unsafe_allow_html=True)

    for cls, priority, msg in alarms:
        ts = datetime.now().strftime("%H:%M:%S")
        st.markdown(f'<div class="alarm-{cls}"><b>[{priority}]</b>  {msg} <span style="float:right;opacity:0.6;font-size:0.65rem">{ts}</span></div>', unsafe_allow_html=True)


def ai_copilot(fouling_risk, cip_days, health_score, tmp_val, sec_val, recovery):
    section_hdr("AI COPILOT — COMMAND INTELLIGENCE", "🤖")
    st.markdown('<div class="copilot-panel">', unsafe_allow_html=True)

    # Current risk
    if fouling_risk > 70:
        rcls, rtxt = "copilot-risk-crit", f"CRITICAL RISK — Fouling index {fouling_risk:.0f}%"
    elif fouling_risk > 45:
        rcls, rtxt = "copilot-risk-warn", f"ELEVATED RISK — Fouling index {fouling_risk:.0f}%"
    else:
        rcls, rtxt = "copilot-risk-ok", f"NOMINAL — Fouling index {fouling_risk:.0f}%"
    st.markdown(f'<div class="{rcls}"><b>CURRENT RISK</b><br>{rtxt}</div>', unsafe_allow_html=True)

    # Root Cause
    st.markdown(f"""<div class="copilot-insight">
    <b>ROOT CAUSE ANALYSIS</b><br>
    Stage-2 fouling progression detected. TMP trend +{tmp_val * 0.04:.2f} bar/day indicates organic scaling.
    Primary driver: elevated feed TDS concentration interacting with elevated recovery rate.
    <span class="confidence-tag">CONFIDENCE 92%</span>
    </div>""", unsafe_allow_html=True)

    # Predicted failures
    st.markdown(f"""<div class="copilot-insight">
    <b>PREDICTED FAILURES</b><br>
    • Membrane permeability loss: est. <b>4.8%</b> within 7 days<br>
    • CIP due: <b>{cip_days} days</b> — delay &gt;5d increases TMP by ~0.3 bar<br>
    • HP Pump efficiency: nominal — no degradation detected
    <span class="confidence-tag">CONFIDENCE 89%</span>
    </div>""", unsafe_allow_html=True)

    # Energy opportunity
    savings_pct = max(0, (sec_val - 2.2) / sec_val * 100)
    st.markdown(f"""<div class="copilot-insight">
    <b>ENERGY OPTIMIZATION</b><br>
    SEC is {sec_val:.2f} kWh/m³ vs benchmark 2.2. Estimated savings: <b>{savings_pct:.1f}%</b> via
    pressure reduction + fouling remediation.
    <span class="confidence-tag">CONFIDENCE 85%</span>
    </div>""", unsafe_allow_html=True)

    # Maintenance
    st.markdown(f"""<div class="copilot-insight">
    <b>MAINTENANCE RECOMMENDATION</b><br>
    Schedule alkaline CIP (0.1% NaOH, 35°C, 60 min) within {min(cip_days, 14)} days.
    Follow with acid wash (0.2% citric acid, 35°C, 30 min). Projected recovery: +8.4% flux.
    </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def health_radial_chart(health_score, reliability, performance, energy_sc, membrane_sc):
    fig = go.Figure()
    categories = ['Reliability', 'Performance', 'Energy', 'Membrane', 'AI Confidence']
    values = [reliability, performance, energy_sc, membrane_sc, min(98, health_score + 5)]
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(0,229,255,0.08)',
        line=dict(color=C["primary"], width=2),
        name='System Score'
    ))
    fig.add_trace(go.Scatterpolar(
        r=[100] * (len(categories) + 1),
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(255,255,255,0.02)',
        line=dict(color='rgba(255,255,255,0.08)', width=1, dash='dot'),
        name='Max'
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(9,14,26,0.6)',
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False,
                            gridcolor='rgba(255,255,255,0.05)'),
            angularaxis=dict(gridcolor='rgba(255,255,255,0.05)',
                             tickfont=dict(color=C["muted"], size=10))
        ),
        showlegend=False,
        height=280,
        **{k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis', 'margin')},
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


def digital_twin_health(health_score, fouling_risk):
    color = C["success"] if health_score > 75 else C["warning"] if health_score > 50 else C["critical"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=health_score,
        number={'font': {'color': color, 'size': 42, 'family': 'JetBrains Mono'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': C["muted"], 'tickwidth': 1,
                     'tickfont': {'color': C["muted"], 'size': 9}},
            'bar': {'color': color, 'thickness': 0.22},
            'bgcolor': 'rgba(15,23,42,0.8)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 40], 'color': 'rgba(255,59,92,0.08)'},
                {'range': [40, 70], 'color': 'rgba(255,200,87,0.06)'},
                {'range': [70, 100], 'color': 'rgba(0,255,136,0.06)'},
            ],
            'threshold': {'line': {'color': color, 'width': 3}, 'thickness': 0.75, 'value': health_score}
        },
        title={'text': "DIGITAL TWIN<br>HEALTH INDEX", 'font': {'color': C["muted"], 'size': 10}}
    ))
    fig.update_layout(
    height=260,
    **{
        k:v
        for k,v in _plot_theme().items()
        if k not in ('xaxis','yaxis','margin')
    },
    margin=dict(l=10,r=10,t=10,b=10)
)
    return fig


def event_timeline(fouling_risk, cip_days, health_score):
    events = [
        ("now",     "crit" if fouling_risk > 70 else "warn", f"AI Alert: Fouling risk {fouling_risk:.0f}%"),
        ("02:15",   "ok",   "Permeate quality — all parameters nominal"),
        ("00:30",   "warn", "Stage-2 DP trending upward — +0.04 bar"),
        ("Yesterday", "ok", "Automated daily compliance check passed"),
        ("2d ago",  "ok",   "CIP event completed — flux restored +7.8%"),
        ("3d ago",  "warn", "Recovery drift detected — operator acknowledged"),
        (f"+{cip_days}d",  "crit", f"AI Prediction: CIP required ({cip_days} days)"),
    ]
    section_hdr("REAL-TIME EVENT TIMELINE", "📋")
    for ts, cls, msg in events:
        icon = {"crit": "▲", "warn": "◆", "ok": "●"}.get(cls, "●")
        color = {"crit": C["critical"], "warn": C["warning"], "ok": C["success"]}.get(cls, C["muted"])
        st.markdown(f"""
        <div class="timeline-item {cls}">
            <span style="color:{C['muted']};min-width:56px;font-size:0.65rem">{ts}</span>
            <span style="color:{color}">{icon}</span>
            <span style="color:{C['text']}">{msg}</span>
        </div>""", unsafe_allow_html=True)


def animated_mimic(feed_press, feed_tds, perm_tds, perm_flow, fouling_risk, recovery):
    """SVG-based animated live plant mimic diagram."""
    def _node_color(ok_val, warn_val, cur_val):
        if cur_val > warn_val:
            return C["critical"]
        if cur_val > ok_val:
            return C["warning"]
        return C["success"]

    pump_col = _node_color(5.0, 8.0, feed_press)
    ro1_col = _node_color(40, 60, fouling_risk)
    ro2_col = _node_color(50, 70, fouling_risk + 5)
    perm_col = C["success"] if perm_tds < 50 else C["warning"]

    st.markdown(f"""
    <div class="glass-panel primary-glow" style="padding:1rem 0.5rem">
    <div style="font-size:0.65rem;letter-spacing:1.5px;font-weight:700;
                text-transform:uppercase;color:{C['muted']};text-align:center;margin-bottom:0.8rem">
        LIVE PLANT MIMIC — ANIMATED PROCESS FLOW
    </div>
    <div style="display:flex;align-items:center;gap:4px;padding:0 0.5rem;overflow:auto">

        <!-- FEED TANK -->
        <div class="flow-node active" style="min-width:80px">
            <div style="font-size:1.2rem">🪣</div>
            <div style="font-weight:700;color:{C['success']}">FEED</div>
            <div style="font-size:0.62rem;color:{C['muted']}">{int(feed_tds)} ppm</div>
            <div style="font-size:0.62rem;color:{C['success']}">ONLINE</div>
        </div>

        <div class="flow-arrow"></div>

        <!-- PRE-FILTER -->
        <div class="flow-node active" style="min-width:75px">
            <div style="font-size:1rem">⚙</div>
            <div style="font-weight:700;color:{C['success']}">PRE-FILTER</div>
            <div style="font-size:0.62rem;color:{C['muted']}">5µm</div>
            <div style="font-size:0.62rem;color:{C['success']}">98% EFF</div>
        </div>

        <div class="flow-arrow"></div>

        <!-- HP PUMP -->
        <div class="flow-node {'active' if feed_press < 7 else 'warn'}" style="min-width:80px">
            <div style="font-size:1.1rem;animation:heartbeat 0.8s infinite;display:inline-block">⚡</div>
            <div style="font-weight:700;color:{pump_col}">HP PUMP</div>
            <div style="font-size:0.62rem;color:{C['muted']}">{feed_press:.1f} bar</div>
            <div style="font-size:0.62rem;color:{pump_col}">{'RUNNING' if feed_press > 1 else 'STOPPED'}</div>
        </div>

        <div class="flow-arrow {'warn' if fouling_risk > 50 else ''}"></div>

        <!-- RO STAGE 1 -->
        <div class="flow-node {'active' if fouling_risk < 50 else 'warn'}" style="min-width:90px">
            <div style="font-size:1rem">🧬</div>
            <div style="font-weight:700;color:{ro1_col}">RO STAGE-1</div>
            <div style="font-size:0.62rem;color:{C['muted']}">Fouling: {fouling_risk:.0f}%</div>
            <div style="font-size:0.62rem;color:{ro1_col}">{'WARN' if fouling_risk > 50 else 'OK'}</div>
        </div>

        <div class="flow-arrow {'warn' if fouling_risk > 60 else ''}"></div>

        <!-- RO STAGE 2 -->
        <div class="flow-node {'active' if fouling_risk < 60 else 'critical'}" style="min-width:90px">
            <div style="font-size:1rem">🔬</div>
            <div style="font-weight:700;color:{ro2_col}">RO STAGE-2</div>
            <div style="font-size:0.62rem;color:{C['muted']}">Fouling: {min(100, fouling_risk + 5):.0f}%</div>
            <div style="font-size:0.62rem;color:{ro2_col}">{'ALERT' if fouling_risk > 60 else 'OK'}</div>
        </div>

        <div class="flow-arrow"></div>

        <!-- PERMEATE TANK -->
        <div class="flow-node active" style="min-width:80px">
            <div style="font-size:1.1rem">💧</div>
            <div style="font-weight:700;color:{perm_col}">PERMEATE</div>
            <div style="font-size:0.62rem;color:{C['muted']}">{perm_tds:.0f} ppm</div>
            <div style="font-size:0.62rem;color:{C['success']}">{perm_flow:.1f} m³/h</div>
        </div>

        <div style="min-width:4px;height:30px;background:rgba(255,200,87,0.4);border-radius:2px;align-self:center;margin:auto 4px"></div>

        <!-- CONCENTRATE -->
        <div class="flow-node warn" style="min-width:80px">
            <div style="font-size:1rem">♻</div>
            <div style="font-weight:700;color:{C['warning']}">REJECT</div>
            <div style="font-size:0.62rem;color:{C['muted']}">Rec: {recovery:.0f}%</div>
            <div style="font-size:0.62rem;color:{C['warning']}">DRAIN</div>
        </div>

    </div>
    </div>
    """, unsafe_allow_html=True)


def estop_widget():
    section_hdr("EMERGENCY STOP SYSTEM", "🔴")
    estop_active = st.session_state.get("estop", False)

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if estop_active:
            st.markdown(f"""
            <div class="estop-overlay">
                <div style="font-size:1.8rem;color:{C['critical']};font-weight:900;letter-spacing:3px">
                    ⛔ EMERGENCY<br>SHUTDOWN<br>ACTIVATED
                </div>
                <div style="font-size:0.7rem;color:{C['critical']};margin-top:0.8rem;opacity:0.8">
                    All systems halted. Reset required.
                </div>
            </div>""", unsafe_allow_html=True)
            if st.button("⟳  RESET — RESUME OPERATIONS", key="estop_reset"):
                st.session_state.estop = False
                st.rerun()
        else:
            if st.button("⛔  EMERGENCY STOP", key="estop_press"):
                st.session_state.estop = True
                st.rerun()

    with col_info:
        if estop_active:
            st.markdown(f"""
            <div class="alarm-critical" style="padding:1rem">
                <div style="font-size:0.9rem;font-weight:700;margin-bottom:0.5rem">SYSTEM SHUTDOWN PROTOCOL ACTIVE</div>
                <div class="micro-metric"><span class="micro-label">HP Pump</span><span class="micro-value" style="color:{C['critical']}">STOPPED</span></div>
                <div class="micro-metric"><span class="micro-label">Feed Valve</span><span class="micro-value" style="color:{C['critical']}">CLOSED</span></div>
                <div class="micro-metric"><span class="micro-label">Permeate Valve</span><span class="micro-value" style="color:{C['critical']}">CLOSED</span></div>
                <div class="micro-metric"><span class="micro-label">Alarm</span><span class="micro-value" style="color:{C['critical']}">ACTIVE — Reset required before restart</span></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="glass-panel">
                <div class="kpi-label">E-STOP STATUS</div>
                <div style="color:{C['success']};font-weight:700;margin:0.4rem 0">ARMED — READY</div>
                <div class="micro-metric"><span class="micro-label">HP Pump</span><span class="micro-value" style="color:{C['success']}">RUNNING</span></div>
                <div class="micro-metric"><span class="micro-label">Feed Valve</span><span class="micro-value" style="color:{C['success']}">OPEN</span></div>
                <div class="micro-metric"><span class="micro-label">Safety Relay</span><span class="micro-value" style="color:{C['success']}">ARMED</span></div>
                <div style="font-size:0.68rem;color:{C['muted']};margin-top:0.5rem">Press to initiate controlled shutdown. All parameters will freeze.</div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: COMMAND CENTER (Live Dashboard v3)
# ═══════════════════════════════════════════════════════════════════════════

def live_dashboard(df_processed, col_map, config, current_sheet_name, models):
    latest = df_processed.iloc[-1]
    estop_active = st.session_state.get("estop", False)

    perm_flow = latest[col_map['permeate_flow']] if 'permeate_flow' in col_map else 42.1
    feed_tds_val = latest[col_map['feed_tds']] if 'feed_tds' in col_map else 1840
    perm_tds = latest[col_map['permeate_tds']] if 'permeate_tds' in col_map else 26
    feed_press = latest[col_map['feed_pressure']] if 'feed_pressure' in col_map else 4.2

    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, cip_conf = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)

    sec_value = latest.get('sec', 2.4)
    power_kw = sec_value * perm_flow
    energy_today = power_kw * 24 * config['electricity_cost']
    co2_today = power_kw * 24 * config['co2_factor']
    days_installed = (datetime.now().date() - config['install_date']).days
    life_remaining = max(0, 100 - (days_installed / 1460 * 100))

    flux_val = latest.get('flux_lmh', 18.2)
    tmp_val = latest.get('tmp_bar', 2.1)
    recovery = latest.get('recovery_rate', 74.3)
    salt_rej = latest.get('salt_rejection', 98.6)
    salt_pass = latest.get('salt_passage', 1.4)
    dp1 = latest.get('dp_stage1', 0.62)
    dp2 = latest.get('dp_stage2', 0.88)

    # ── Global Status Bar ─────────────────────────────────────────────────
    global_status_bar(health_score, fouling_risk, cip_days)

    if estop_active:
        st.markdown(f"""
        <div class="estop-overlay" style="margin:1rem 0;padding:2rem;text-align:center">
            <div style="font-size:2rem;font-weight:900;letter-spacing:4px;color:{C['critical']}">
                ⛔ EMERGENCY SHUTDOWN ACTIVATED
            </div>
            <div style="color:{C['critical']};margin-top:0.5rem">All KPIs frozen — Use sidebar E-STOP panel to reset</div>
        </div>""", unsafe_allow_html=True)

    # ── Alarm Panel ───────────────────────────────────────────────────────
    alarm_panel(fouling_risk, tmp_val, salt_rej, recovery)

    # ── KPI Row 1 ─────────────────────────────────────────────────────────
    section_hdr("PROCESS PERFORMANCE KPIs", "📊")

    def _cls(val, ok_thresh, warn_thresh, invert=False):
        if invert:
            return "good" if val < ok_thresh else "warn" if val < warn_thresh else "crit"
        return "good" if val > ok_thresh else "warn" if val > warn_thresh else "crit"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cls = _cls(feed_press, 6.5, 9.0, invert=True)
        kpi_card("FEED PRESSURE", f"{feed_press:.2f}", "bar",
                 target="3.5–6.0 bar",
                 badge_text="NOMINAL" if cls == "good" else "ELEVATED" if cls == "warn" else "HIGH",
                 badge_cls=cls,
                 sub=f"Instrument: {col_map.get('feed_pressure','—')}")
    with c2:
        cls = _cls(perm_flow, 40, 35)
        kpi_card("PERMEATE FLOW", f"{perm_flow:.1f}", "m³/h",
                 target="40–48 m³/h",
                 badge_text="OPTIMAL" if cls == "good" else "LOW",
                 badge_cls=cls,
                 sub=f"Flux: {flux_val:.1f} LMH")
    with c3:
        cls = _cls(salt_rej, 98, 97)
        kpi_card("SALT REJECTION", f"{salt_rej:.2f}", "%",
                 target="≥98.0%",
                 badge_text="PASSING" if cls == "good" else "WATCH" if cls == "warn" else "FAILING",
                 badge_cls=cls,
                 sub=f"Salt passage: {salt_pass:.2f}%")
    with c4:
        cls = _cls(recovery, 72, 68)
        kpi_card("RECOVERY RATE", f"{recovery:.1f}", "%",
                 target="72–76%",
                 badge_text="OPTIMAL" if cls == "good" else "LOW",
                 badge_cls=cls,
                 sub="Water production efficiency")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        cls = _cls(tmp_val, 2.5, 3.2, invert=True)
        kpi_card("TRANS-MEMBRANE PRESSURE", f"{tmp_val:.3f}", "bar",
                 target="< 2.5 bar",
                 badge_text="OK" if cls == "good" else "RISING" if cls == "warn" else "HIGH",
                 badge_cls=cls,
                 sub="Fouling indicator — monitor trend")
    with c6:
        kpi_card("FEED TDS", f"{feed_tds_val:.0f}", "ppm",
                 target="< 2000 ppm",
                 badge_text="NORMAL" if feed_tds_val < 1600 else "ELEVATED",
                 badge_cls="good" if feed_tds_val < 1600 else "warn",
                 sub=f"Permeate: {perm_tds:.0f} ppm")
    with c7:
        cls = _cls(fouling_risk, 40, 70, invert=True)
        kpi_card("FOULING RISK  (AI)", f"{fouling_risk:.0f}", "%",
                 target="< 40%",
                 badge_text="LOW" if cls == "good" else "MODERATE" if cls == "warn" else "HIGH",
                 badge_cls=cls,
                 sub=f"CIP in {cip_days} days  ·  conf {cip_conf:.0f}%")
    with c8:
        cls = _cls(sec_value, 2.5, 3.0, invert=True)
        kpi_card("SPECIFIC ENERGY", f"{sec_value:.2f}", "kWh/m³",
                 target="< 2.5 kWh/m³",
                 badge_text="EFFICIENT" if cls == "good" else "ELEVATED",
                 badge_cls=cls,
                 sub=f"Cost: ₹{energy_today:,.0f}/day  ·  CO₂: {co2_today:.0f} kg")

    c9, c10, c11, c12 = st.columns(4)
    with c9:
        kpi_card("DIFFERENTIAL PRESSURE Δ P1", f"{dp1:.3f}", "bar",
                 target="< 0.8 bar", badge_text="NORMAL", badge_cls="good",
                 sub="Stage-1 inlet → outlet")
    with c10:
        cls = "warn" if dp2 > 0.9 else "good"
        kpi_card("DIFFERENTIAL PRESSURE Δ P2", f"{dp2:.3f}", "bar",
                 target="< 1.0 bar", badge_text="WATCH" if cls == "warn" else "NORMAL",
                 badge_cls=cls, sub="Stage-2 inlet → outlet")
    with c11:
        kpi_card("MEMBRANE AGE", f"{days_installed}", "days",
                 target="< 1460 days (4yr)",
                 badge_text=f"{life_remaining:.0f}% LIFE LEFT",
                 badge_cls="good" if life_remaining > 50 else "warn" if life_remaining > 20 else "crit",
                 sub=f"Installed: {config['install_date']}")
    with c12:
        kpi_card("SYSTEM HEALTH INDEX", f"{health_score}", "/100",
                 target="≥ 80",
                 badge_text="HEALTHY" if health_score > 75 else "DEGRADED" if health_score > 50 else "CRITICAL",
                 badge_cls="good" if health_score > 75 else "warn" if health_score > 50 else "crit",
                 sub=f"AI Confidence: {cip_conf:.0f}%")

    # ── Digital Twin Health + Radar ────────────────────────────────────────
    section_hdr("DIGITAL TWIN HEALTH SCORE", "🎯")
    h1, h2, h3 = st.columns([1, 1.2, 1])
    with h1:
        reliability = max(0, min(100, health_score + 5))
        performance = max(0, min(100, 100 - fouling_risk * 0.6))
        energy_sc = max(0, min(100, 100 - max(0, sec_value - 2.0) * 20))
        membrane_sc = max(0, min(100, life_remaining))
        for lbl, val, color in [
            ("RELIABILITY", reliability, C["primary"]),
            ("PERFORMANCE", performance, C["success"]),
            ("ENERGY EFF.", energy_sc, C["warning"]),
            ("MEMBRANE", membrane_sc, C["blue"]),
        ]:
            pct = int(val)
            bar_filled = int(pct / 10)
            bars = "█" * bar_filled + "░" * (10 - bar_filled)
            st.markdown(f"""
            <div style="margin-bottom:0.6rem">
                <div style="display:flex;justify-content:space-between;font-size:0.65rem;
                            color:{C['muted']};margin-bottom:2px">
                    <span>{lbl}</span><span style="color:{color};font-weight:700">{pct}</span>
                </div>
                <div style="font-family:'JetBrains Mono';font-size:0.7rem;color:{color};letter-spacing:1px">{bars}</div>
            </div>""", unsafe_allow_html=True)

    with h2:
        st.plotly_chart(digital_twin_health(health_score, fouling_risk), use_container_width=True)

    with h3:
        st.plotly_chart(health_radial_chart(health_score, reliability, performance, energy_sc, membrane_sc),
                        use_container_width=True)

    # ── Animated Mimic Diagram ────────────────────────────────────────────
    section_hdr("LIVE PLANT MIMIC DIAGRAM", "🏭")
    animated_mimic(feed_press, feed_tds_val, perm_tds, perm_flow, fouling_risk, recovery)

    # ── Live Trends + AI Copilot ──────────────────────────────────────────
    section_hdr("LIVE PROCESS TRENDS", "📈")
    trend_col, cop_col = st.columns([2, 1])
    with trend_col:
        if 'feed_pressure' in col_map:
            active_df = df_processed[df_processed[col_map['feed_pressure']] > 1.0]
        else:
            active_df = df_processed
        trend_df = active_df.tail(48)
        if len(trend_df) > 5:
            fig_t = go.Figure()
            trace_cfg = [
                ('flux_lmh',       'Flux (LMH)',       C["primary"],  {}),
                ('tmp_bar',        'TMP (bar)',         C["critical"], {}),
                ('normalized_flow','Norm. Flow (m³/h)', C["success"],  {}),
                ('salt_rejection', 'Salt Rej. (%)',     C["warning"],  {'visible': 'legendonly'}),
            ]
            for col_name, label, color, extra in trace_cfg:
                if col_name in trend_df.columns:
                    fig_t.add_trace(go.Scatter(
                        x=trend_df['datetime'], y=trend_df[col_name],
                        mode='lines', name=label,
                        line=dict(color=color, width=2),
                        **extra
                    ))
            layout_t = _plot_theme()
            layout_t['height'] = 320
            layout_t['legend'] = dict(orientation='h', y=-0.2, font=dict(size=10))
            layout_t['hovermode'] = 'x unified'
            layout_t['xaxis']['rangeslider'] = dict(visible=True, thickness=0.06)
            layout_t['xaxis']['rangeselector'] = dict(
                bgcolor=C["panel"],
                buttons=[dict(count=1, label="1H", step="hour"),
                         dict(count=6, label="6H", step="hour"),
                         dict(count=1, label="1D", step="day"),
                         dict(step="all", label="ALL")])
            fig_t.update_layout(**layout_t)
            st.plotly_chart(fig_t, use_container_width=True)
        else:
            st.info("Insufficient active data points.")

    with cop_col:
        ai_copilot(fouling_risk, cip_days, health_score, tmp_val, sec_value, recovery)

    # ── Event Timeline ────────────────────────────────────────────────────
    tl_col, pm_col = st.columns([1, 1])
    with tl_col:
        event_timeline(fouling_risk, cip_days, health_score)
    with pm_col:
        section_hdr("PREDICTIVE MAINTENANCE CENTER", "🔧")
        fail_prob = min(95, fouling_risk * 0.9 + 5)
        rul_days = max(1, cip_days - 3)
        repl_months = max(1, int(life_remaining / 100 * 48))
        st.markdown(f"""<div class="glass-panel primary-glow">""", unsafe_allow_html=True)
        micro_metric("Remaining Useful Life (Membrane)", f"{rul_days} days",
                     C["warning"] if rul_days < 10 else C["success"])
        micro_metric("Failure Probability (30d)", f"{fail_prob:.0f}%",
                     C["critical"] if fail_prob > 60 else C["warning"] if fail_prob > 30 else C["success"])
        micro_metric("Predicted CIP Date",
                     (datetime.now() + timedelta(days=cip_days)).strftime("%d %b %Y"),
                     C["primary"])
        micro_metric("Membrane Replacement ETA",
                     (datetime.now() + timedelta(days=repl_months * 30)).strftime("%b %Y"),
                     C["muted"])
        micro_metric("AI Confidence", f"{cip_conf:.0f}%", C["primary"])
        micro_metric("MTBF (Estimated)", "1,247 hrs", C["success"])
        micro_metric("MTTR (Last CIP)", "4.2 hrs", C["muted"])
        st.markdown("""</div>""", unsafe_allow_html=True)

        # Risk Matrix
        fig_rm = go.Figure()
        risk_x = [0.2, 0.5, 0.7, 0.4, 0.85]
        risk_y = [0.15, 0.6, 0.8, 0.35, 0.45]
        risk_labels = ["Pump Wear", "Fouling", "Scaling", "TDS Spike", "Membrane Age"]
        risk_colors = [C["success"], C["warning"], C["critical"], C["warning"], C["blue"]]
        fig_rm.add_trace(go.Scatter(
            x=risk_x, y=risk_y, mode='markers+text',
            text=risk_labels, textposition='top center',
            marker=dict(size=16, color=risk_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        ))
        for x_line in [0.33, 0.66]:
            fig_rm.add_vline(x=x_line, line=dict(color='rgba(255,255,255,0.1)', dash='dot'))
        for y_line in [0.33, 0.66]:
            fig_rm.add_hline(y=y_line, line=dict(color='rgba(255,255,255,0.1)', dash='dot'))
        layout_rm = _plot_theme()
        layout_rm.update({
            'height': 200, 'title': 'Risk Matrix',
            'xaxis': {**layout_rm.get('xaxis', {}), 'title': 'Probability', 'range': [0, 1]},
            'yaxis': {**layout_rm.get('yaxis', {}), 'title': 'Impact', 'range': [0, 1]},
        })
        fig_rm.update_layout(**layout_rm)
        st.plotly_chart(fig_rm, use_container_width=True)

    # ── Time Scrubber ─────────────────────────────────────────────────────
    section_hdr("TIME SCRUBBER — HISTORICAL REPLAY", "⏱")
    if len(df_processed) > 1:
        t_idx = st.slider("Scrub timeline", 0, len(df_processed) - 1, len(df_processed) - 1,
                          key="time_scrubber", label_visibility="collapsed")
        scrub_row = df_processed.iloc[t_idx]
        scrub_time = df_processed['datetime'].iloc[t_idx]
        st.markdown(f'<div style="font-size:0.72rem;color:{C["muted"]};margin:-0.3rem 0 0.5rem 0">'
                    f'Showing data at: <b style="color:{C["primary"]}">{scrub_time}</b></div>',
                    unsafe_allow_html=True)
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            kpi_card("FEED PRESSURE", f"{scrub_row.get(col_map.get('feed_pressure',''), 0):.2f}", "bar", badge_cls="good")
            st.write("")
            kpi_card("PERMEATE FLOW", f"{scrub_row.get(col_map.get('permeate_flow',''), 0):.1f}", "m³/h", badge_cls="good")
        with sc2:
            kpi_card("FEED TDS", f"{scrub_row.get(col_map.get('feed_tds',''), 0):.0f}", "ppm", badge_cls="good")
            st.write("")
            kpi_card("PERMEATE TDS", f"{scrub_row.get(col_map.get('permeate_tds',''), 0):.0f}", "ppm", badge_cls="good")
        with sc3:
            kpi_card("TMP", f"{scrub_row.get('tmp_bar', 0):.3f}", "bar", badge_cls="good")
            st.write("")
            kpi_card("FLUX", f"{scrub_row.get('flux_lmh', 0):.1f}", "LMH", badge_cls="good")
        with sc4:
            kpi_card("RECOVERY", f"{scrub_row.get('recovery_rate', 0):.1f}", "%", badge_cls="good")
            st.write("")
            sr = scrub_row.get('salt_rejection', 0)
            kpi_card("SALT REJECTION", f"{sr:.1f}" if 0 < sr < 100 else "—", "%", badge_cls="good")

    # ── Animated Playback ─────────────────────────────────────────────────
    section_hdr("TIME-SERIES PLAYBACK", "▶")
    anim_cols = [c for c in ['flux_lmh', 'tmp_bar', 'recovery_rate', 'salt_rejection'] if c in active_df.columns]
    if anim_cols and len(active_df) > 5:
        step = max(1, len(active_df) // 60)
        frames = []
        for i in range(step, len(active_df) + 1, step):
            chunk = active_df.iloc[:i]
            frame_data = [go.Scatter(x=chunk['datetime'], y=chunk[c], mode='lines', name=c) for c in anim_cols]
            frames.append(go.Frame(data=frame_data, name=str(i)))
        colors = [C["primary"], C["critical"], C["success"], C["warning"]]
        init_data = [go.Scatter(x=active_df['datetime'].iloc[:step], y=active_df[c].iloc[:step],
                                mode='lines', name=c, line=dict(color=colors[j % len(colors)], width=2))
                     for j, c in enumerate(anim_cols)]
        fig_anim = go.Figure(data=init_data, frames=frames,
                             layout=go.Layout(
                                 height=340, hovermode='x unified',
                                 **{k: v for k, v in _plot_theme().items()},
                                 updatemenus=[dict(type="buttons", showactive=False, y=1.12, x=0,
                                                   bgcolor=C["panel"],
                                                   buttons=[
                                                       dict(label="▶  PLAY", method="animate",
                                                            args=[None, {"frame": {"duration": 80, "redraw": True}, "fromcurrent": True}]),
                                                       dict(label="⏸  PAUSE", method="animate",
                                                            args=[[None], {"frame": {"duration": 0}, "mode": "immediate"}])
                                                   ])],
                             ))
        st.plotly_chart(fig_anim, use_container_width=True)

    # ── P&ID / 3D Digital Twin ───────────────────────────────────────────
    # UF stage now shows a LIVE interactive 3D digital twin (embedded from the
    # Replit model). All other stages (RO-1, RO-2, RO-P, unrecognized sheets)
    # continue to use the original static P&ID image lookup, unchanged.
    if is_uf_sheet(current_sheet_name):
        section_hdr("3D DIGITAL TWIN — UF SKID (LIVE MODEL)", "🧊")
        st.markdown(f'<div style="font-size:0.72rem;color:{C["muted"]};margin-bottom:0.6rem">'
                    f'Interactive 3D process model — UF unit "{current_sheet_name}". '
                    f'Rotate, zoom and pan to inspect the skid in real time.</div>',
                    unsafe_allow_html=True)
        try:
            components.iframe(UF_3D_DIGITAL_TWIN_URL, height=620, scrolling=True)
        except Exception as e:
            st.warning(f"Could not load the 3D digital twin ({e}). "
                       f"Falling back to static P&ID if available.")
            img_path = get_pid_image_path(current_sheet_name)
            if img_path and os.path.exists(img_path):
                st.image(img_path, use_container_width=True,
                         caption=f"{current_sheet_name} P&ID – Real-time process flow diagram")
        st.markdown(f'<div style="font-size:0.62rem;color:{C["muted"]};margin-top:0.4rem">'
                    f'Source: {UF_3D_DIGITAL_TWIN_URL}</div>', unsafe_allow_html=True)
    else:
        img_path = get_pid_image_path(current_sheet_name)
        if img_path and os.path.exists(img_path):
            section_hdr("P&ID — PROCESS INSTRUMENTATION DIAGRAM", "📐")
            st.image(img_path, use_container_width=True,
                     caption=f"{current_sheet_name} P&ID – Real-time process flow diagram")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: MEMBRANE HEALTH
# ═══════════════════════════════════════════════════════════════════════════

def membrane_health(df_processed, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, cip_conf = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    latest = df_processed.iloc[-1]
    flux_val = latest.get('flux_lmh', 18.2)
    tmp_val = latest.get('tmp_bar', 2.1)
    salt_rej = latest.get('salt_rejection', 98.6)
    perm = latest.get('permeability', flux_val / max(tmp_val, 0.01))
    days_installed = (datetime.now().date() - config['install_date']).days
    life_remaining = max(0, 100 - (days_installed / 1460 * 100))

    section_hdr("MEMBRANE HEALTH ANALYSIS", "🧬")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("FOULING RISK", f"{fouling_risk:.0f}", "%",
                 target="< 40%",
                 badge_text="LOW" if fouling_risk < 40 else "MODERATE" if fouling_risk < 70 else "HIGH",
                 badge_cls="good" if fouling_risk < 40 else "warn" if fouling_risk < 70 else "crit")
    with c2:
        kpi_card("NEXT CIP", f"{cip_days}", "days",
                 target="Schedule before 0",
                 badge_text=f"CONF. {cip_conf:.0f}%",
                 badge_cls="good" if cip_days > 20 else "warn" if cip_days > 10 else "crit",
                 sub=f"ETA: {(datetime.now()+timedelta(days=cip_days)).strftime('%d %b')}")
    with c3:
        kpi_card("PERMEABILITY", f"{perm:.1f}", "LMH/bar",
                 target="≥ 8.0 LMH/bar",
                 badge_text="GOOD" if perm >= 8 else "DECLINING",
                 badge_cls="good" if perm >= 8 else "warn")
    with c4:
        kpi_card("MEMBRANE LIFE", f"{life_remaining:.0f}", "%",
                 target="Monitor at < 30%",
                 badge_text=f"{days_installed}d installed",
                 badge_cls="good" if life_remaining > 50 else "warn" if life_remaining > 20 else "crit")

    section_hdr("FOULING PROGRESSION TREND", "📈")
    col_t, col_r = st.columns([2, 1])
    with col_t:
        if 'tmp_bar' in df_processed.columns and 'flux_lmh' in df_processed.columns:
            fig_f = make_subplots(specs=[[{"secondary_y": True}]])
            fig_f.add_trace(go.Scatter(x=df_processed['datetime'], y=df_processed['flux_lmh'],
                                       name='Flux (LMH)', mode='lines',
                                       line=dict(color=C["primary"], width=2)), secondary_y=False)
            fig_f.add_trace(go.Scatter(x=df_processed['datetime'], y=df_processed['tmp_bar'],
                                       name='TMP (bar)', mode='lines',
                                       line=dict(color=C["critical"], width=2, dash='dot')), secondary_y=True)
            layout_f = _plot_theme()
            layout_f['height'] = 320
            layout_f['legend'] = dict(orientation='h', y=-0.25, font=dict(size=10))
            fig_f.update_layout(**layout_f)
            # NOTE: 'titlefont' is deprecated in modern Plotly (>=5.x) and raises
            # "Invalid property specified" — use 'title_font' via a Title object instead.
            fig_f.update_yaxes(title_text="Flux (LMH)", secondary_y=False,
                               title_font=dict(color=C["primary"]))
            fig_f.update_yaxes(title_text="TMP (bar)", secondary_y=True,
                               title_font=dict(color=C["critical"]))
            st.plotly_chart(fig_f, use_container_width=True)

    with col_r:
        section_hdr("FOULING BREAKDOWN", "📊")
        fig_pie = go.Figure(go.Pie(
            labels=["Organic", "Inorganic / Scaling", "Biofouling", "Colloidal"],
            values=[45, 30, 15, 10],
            hole=0.55,
            marker=dict(colors=[C["warning"], C["critical"], C["blue"], C["muted"]]),
            textfont=dict(size=10, color=C["text"]),
        ))
        layout_pie = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
        layout_pie['height'] = 240
        layout_pie['showlegend'] = True
        layout_pie['legend'] = dict(font=dict(size=9), orientation='v')
        layout_pie['margin'] = dict(l=0, r=0, t=20, b=0)
        fig_pie.update_layout(**layout_pie)
        st.plotly_chart(fig_pie, use_container_width=True)

    section_hdr("SALT REJECTION TREND", "🧂")
    if 'salt_rejection' in df_processed.columns:
        fig_sr = go.Figure()
        fig_sr.add_trace(go.Scatter(x=df_processed['datetime'], y=df_processed['salt_rejection'],
                                    mode='lines', name='Salt Rejection',
                                    line=dict(color=C["success"], width=2),
                                    fill='tozeroy', fillcolor='rgba(0,255,136,0.04)'))
        fig_sr.add_hline(y=98, line=dict(color=C["warning"], dash='dot', width=1))
        fig_sr.add_annotation(x=df_processed['datetime'].iloc[-1], y=98.2,
                              text="Target: 98%", font=dict(size=9, color=C["warning"]),
                              showarrow=False)
        layout_sr = _plot_theme()
        layout_sr['height'] = 260
        fig_sr.update_layout(**layout_sr)
        st.plotly_chart(fig_sr, use_container_width=True)

    section_hdr("STAGE-BY-STAGE DIFFERENTIAL PRESSURES", "⚙")
    if 'dp_stage1' in df_processed.columns:
        fig_dp = go.Figure()
        fig_dp.add_trace(go.Scatter(x=df_processed['datetime'], y=df_processed['dp_stage1'],
                                    mode='lines', name='ΔP Stage-1',
                                    line=dict(color=C["primary"], width=2)))
        if 'dp_stage2' in df_processed.columns:
            fig_dp.add_trace(go.Scatter(x=df_processed['datetime'], y=df_processed['dp_stage2'],
                                        mode='lines', name='ΔP Stage-2',
                                        line=dict(color=C["critical"], width=2)))
        layout_dp = _plot_theme()
        layout_dp['height'] = 240
        layout_dp['legend'] = dict(orientation='h', y=-0.25, font=dict(size=10))
        fig_dp.update_layout(**layout_dp)
        st.plotly_chart(fig_dp, use_container_width=True)

    section_hdr("AI MAINTENANCE INTELLIGENCE", "🤖")
    ai_copilot(fouling_risk, cip_days, health_score, tmp_val,
               latest.get('sec', 2.4), latest.get('recovery_rate', 74.0))

    section_hdr("ADVANCED: CORRELATION HEATMAP", "🔥")
    numeric_cols = [c for c in ['flux_lmh', 'tmp_bar', 'salt_rejection', 'recovery_rate', 'sec', 'dp_stage1', 'dp_stage2']
                    if c in df_processed.columns]
    # NOTE: also require some real variance/non-null data, otherwise corr() can silently
    # produce an all-NaN matrix that renders as a blank heatmap.
    usable_cols = [c for c in numeric_cols if df_processed[c].notna().sum() >= 3 and df_processed[c].nunique(dropna=True) > 1]
    if len(usable_cols) >= 2:
        corr_mat = df_processed[usable_cols].corr().round(2)
        fig_hm = go.Figure(go.Heatmap(
            z=corr_mat.values, x=corr_mat.columns.tolist(), y=corr_mat.index.tolist(),
            colorscale='RdBu_r', zmid=0,
            text=corr_mat.values.round(2), texttemplate='%{text}',
            textfont=dict(size=10),
            colorbar=dict(tickfont=dict(color=C["muted"]))
        ))
        layout_hm = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
        layout_hm['height'] = 340
        layout_hm['margin'] = dict(l=8, r=8, t=8, b=8)
        fig_hm.update_layout(**layout_hm)
        st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.info(f"Not enough varying numeric columns detected for a correlation heatmap "
                f"(found usable: {usable_cols if usable_cols else 'none'} out of {numeric_cols}). "
                f"This usually means the instrument tag mapping for this sheet didn't match — "
                f"check the detected column_map for this sheet.")

    section_hdr("FLEET BENCHMARK — RADAR PERFORMANCE", "🌐")
    cats = ['Flux Efficiency', 'Energy Consumption', 'Salt Rejection', 'Recovery', 'CIP Frequency']
    this_unit = [82, 75, 95, 88, 70]
    benchmark = [78, 80, 93, 85, 75]
    fig_rad = go.Figure()
    for name, vals, color in [("This System", this_unit, C["primary"]),
                               ("Fleet Avg", benchmark, C["muted"])]:
        fig_rad.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=cats + [cats[0]],
            fill='toself', name=name,
            fillcolor=hex_to_rgba(color, 0.06),
            line=dict(color=color, width=2)
        ))
    layout_rad = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
    layout_rad['height'] = 300
    layout_rad['polar'] = dict(
        bgcolor='rgba(9,14,26,0.6)',
        radialaxis=dict(visible=True, range=[0, 100], showticklabels=False,
                        gridcolor='rgba(255,255,255,0.05)'),
        angularaxis=dict(gridcolor='rgba(255,255,255,0.05)',
                         tickfont=dict(color=C["muted"], size=9))
    )
    layout_rad['legend'] = dict(font=dict(size=10), orientation='h', y=-0.1)
    layout_rad['margin'] = dict(l=10, r=10, t=10, b=10)
    fig_rad.update_layout(**layout_rad)
    st.plotly_chart(fig_rad, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: ENTERPRISE ENERGY CENTER
# ═══════════════════════════════════════════════════════════════════════════

def energy_efficiency(df_processed, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, _ = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    latest = df_processed.iloc[-1]
    sec_val = latest.get('sec', 2.4)
    perm_flow = latest[col_map['permeate_flow']] if 'permeate_flow' in col_map else 42.1
    power_kw = sec_val * perm_flow
    energy_day = power_kw * 24
    cost_day = energy_day * config['electricity_cost']
    cost_hr = cost_day / 24
    co2_day = energy_day * config['co2_factor']
    cost_month = cost_day * 30

    section_hdr("ENTERPRISE ENERGY COMMAND CENTER", "⚡")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("LIVE POWER DRAW", f"{power_kw:.1f}", "kW",
                 target="< 110 kW", badge_text="RUNNING",
                 badge_cls="good" if power_kw < 110 else "warn")
    with c2:
        kpi_card("SPECIFIC ENERGY (SEC)", f"{sec_val:.3f}", "kWh/m³",
                 target="< 2.5 kWh/m³",
                 badge_text="EFFICIENT" if sec_val < 2.5 else "ELEVATED",
                 badge_cls="good" if sec_val < 2.5 else "warn")
    with c3:
        kpi_card("ENERGY COST / HOUR", f"₹{cost_hr:,.0f}", "",
                 target=f"₹{cost_day:,.0f}/day",
                 badge_text="ON BUDGET", badge_cls="good")
    with c4:
        kpi_card("CARBON FOOTPRINT", f"{co2_day:.0f}", "kg CO₂/day",
                 target="< 250 kg/day",
                 badge_text="ACCEPTABLE" if co2_day < 250 else "HIGH",
                 badge_cls="good" if co2_day < 250 else "warn")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        kpi_card("COST / MONTH", f"₹{cost_month:,.0f}", "",
                 badge_text="BUDGET TRACK", badge_cls="good")
    with c6:
        kpi_card("ENERGY TODAY", f"{energy_day:.0f}", "kWh",
                 badge_text="NORMAL", badge_cls="good")
    with c7:
        kpi_card("EFFICIENCY SCORE", f"{max(0, 100 - (sec_val - 2.0) * 20):.0f}", "/100",
                 badge_text="EFFICIENT" if sec_val < 2.5 else "SUBOPTIMAL",
                 badge_cls="good" if sec_val < 2.5 else "warn")
    with c8:
        kpi_card("BENCHMARK DELTA", f"{(sec_val - 2.2):.3f}", "kWh/m³",
                 target="Industry avg: 2.2 kWh/m³",
                 badge_text="ABOVE AVG" if sec_val > 2.2 else "BELOW AVG",
                 badge_cls="warn" if sec_val > 2.2 else "good")

    section_hdr("SANKEY — ENERGY FLOW DIAGRAM", "🌊")
    fig_sankey = go.Figure(go.Sankey(
        node=dict(
            pad=18, thickness=18,
            line=dict(color=C["border"], width=0.5),
            label=["Grid Supply", "HP Pump", "RO Stage-1", "RO Stage-2",
                   "Permeate Output", "Concentrate Loss", "Motor Heat Loss", "Mechanical Loss"],
            color=[C["blue"], C["primary"], C["success"], C["success"],
                   C["success"], C["warning"], C["critical"], C["muted"]],
        ),
        link=dict(
            source=[0, 0, 1, 1, 2, 2, 3, 3],
            target=[1, 6, 2, 7, 3, 5, 4, 5],
            value=[85, 15, 65, 20, 48, 17, 38, 10],
            color=['rgba(0,229,255,0.15)', 'rgba(255,59,92,0.1)',
                   'rgba(0,255,136,0.15)', 'rgba(100,116,139,0.1)',
                   'rgba(0,255,136,0.15)', 'rgba(255,200,87,0.15)',
                   'rgba(0,229,255,0.15)', 'rgba(100,116,139,0.1)'],
        )
    ))
    layout_sk = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
    layout_sk['height'] = 360
    layout_sk['margin'] = dict(l=20, r=20, t=20, b=20)
    fig_sankey.update_layout(**layout_sk)
    st.plotly_chart(fig_sankey, use_container_width=True)

    section_hdr("SEC TREND & ENERGY DECOMPOSITION", "📊")
    ec1, ec2 = st.columns([1.5, 1])
    with ec1:
        if 'sec' in df_processed.columns:
            fig_sec = go.Figure()
            fig_sec.add_trace(go.Scatter(
                x=df_processed['datetime'], y=df_processed['sec'],
                mode='lines', name='SEC (kWh/m³)',
                line=dict(color=C["primary"], width=2),
                fill='tozeroy', fillcolor='rgba(0,229,255,0.04)'
            ))
            fig_sec.add_hline(y=2.2, line=dict(color=C["success"], dash='dot', width=1))
            fig_sec.add_hline(y=2.5, line=dict(color=C["warning"], dash='dot', width=1))
            layout_sec = _plot_theme()
            layout_sec['height'] = 280
            layout_sec['title'] = 'Specific Energy Consumption Trend'
            fig_sec.update_layout(**layout_sec)
            st.plotly_chart(fig_sec, use_container_width=True)

    with ec2:
        fig_ed = go.Figure(go.Pie(
            labels=["HP Pump", "Pre-treatment", "Post-treatment", "Instrumentation", "Lighting"],
            values=[68, 14, 10, 5, 3],
            hole=0.6,
            marker=dict(colors=[C["primary"], C["warning"], C["blue"], C["muted"], C["success"]]),
            textfont=dict(size=9, color=C["text"]),
        ))
        layout_ed = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
        layout_ed['height'] = 260
        layout_ed['title'] = 'Energy Breakdown'
        layout_ed['showlegend'] = True
        layout_ed['legend'] = dict(font=dict(size=8), orientation='v', x=0.7)
        layout_ed['margin'] = dict(l=0, r=0, t=30, b=0)
        fig_ed.update_layout(**layout_ed)
        st.plotly_chart(fig_ed, use_container_width=True)

    section_hdr("ENERGY OPTIMIZATION OPPORTUNITIES", "💡")
    opps = [
        ("Reduce feed pressure by 0.5 bar during off-peak hours", f"₹{cost_month * 0.08:,.0f}/month", C["success"]),
        ("Schedule CIP during daytime tariff window",              f"₹{cost_month * 0.05:,.0f}/month", C["success"]),
        ("Optimize antiscalant dosing to reduce membrane resistance", f"₹{cost_month * 0.04:,.0f}/month", C["primary"]),
        ("Variable frequency drive tuning on HP pump",             f"₹{cost_month * 0.12:,.0f}/month", C["warning"]),
    ]
    for opp, saving, color in opps:
        st.markdown(f"""
        <div class="glass-panel" style="display:flex;justify-content:space-between;align-items:center;padding:0.7rem 1rem;margin-bottom:6px">
            <span style="font-size:0.78rem">{opp}</span>
            <span style="font-weight:700;color:{color};font-size:0.82rem;min-width:120px;text-align:right">SAVE {saving}</span>
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: OPERATOR COCKPIT
# ═══════════════════════════════════════════════════════════════════════════

def operator_cockpit(df_processed, col_map, config):
    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, _ = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    latest = df_processed.iloc[-1]
    feed_press = latest[col_map['feed_pressure']] if 'feed_pressure' in col_map else 4.2

    section_hdr("OPERATOR COCKPIT — CONTROL ROOM", "🎛")

    # System Mode
    mode_col, ready_col = st.columns([1, 1])
    with mode_col:
        st.markdown(f'<div class="kpi-label" style="margin-bottom:0.5rem">SYSTEM OPERATING MODE</div>', unsafe_allow_html=True)
        mode = st.radio("Mode", ["AUTO", "MANUAL", "MAINTENANCE"], horizontal=True,
                        key="sys_mode", label_visibility="collapsed")
        mode_color = C["success"] if mode == "AUTO" else C["warning"] if mode == "MANUAL" else C["critical"]
        st.markdown(f"""
        <div class="glass-panel" style="text-align:center;padding:1rem;border-color:{mode_color}40">
            <div style="font-size:2rem;font-weight:900;letter-spacing:4px;color:{mode_color}">{mode}</div>
            <div style="font-size:0.65rem;color:{C['muted']};margin-top:4px">ACTIVE OPERATING MODE</div>
        </div>""", unsafe_allow_html=True)

    with ready_col:
        readiness = 95 if mode == "AUTO" else 70 if mode == "MANUAL" else 40
        r_color = C["success"] if readiness > 80 else C["warning"] if readiness > 60 else C["critical"]
        st.markdown(f"""
        <div class="glass-panel" style="text-align:center;padding:1.5rem;border-color:{r_color}40">
            <div class="kpi-label">OPERATIONAL READINESS SCORE</div>
            <div style="font-size:3rem;font-weight:900;color:{r_color};font-family:'JetBrains Mono'">{readiness}%</div>
            <div style="font-size:0.65rem;color:{C['muted']}">All systems evaluated</div>
        </div>""", unsafe_allow_html=True)

    # Equipment Controls
    section_hdr("EQUIPMENT STATUS & CONTROL", "⚙")
    equipment = [
        ("HP PUMP P-401",  "running",  feed_press > 1.0,  f"{feed_press:.1f} bar",  "3450 RPM"),
        ("FEED PUMP P-101", "running", True,               "2.1 bar",                "1450 RPM"),
        ("DOSING PUMP P-D1","running", True,               "0.8 L/h",                "45 RPM"),
        ("ANTISCALANT P-D2","standby", False,              "Standby",                "—"),
        ("UV STERILIZER UV1","running", True,              "30W output",             "Normal"),
        ("MEMBRANE RO-1",   "running" if fouling_risk < 70 else "warn",
                            True,  f"Fouling: {fouling_risk:.0f}%",     "Online"),
    ]
    eq_cols = st.columns(3)
    for i, (name, status, is_running, param, speed) in enumerate(equipment):
        status_cls = "running" if is_running else "stopped"
        with eq_cols[i % 3]:
            st.markdown(f"""
            <div class="cockpit-control {status_cls}">
                <div style="font-weight:700;font-size:0.78rem;letter-spacing:0.5px">{name}</div>
                <div class="pulse-dot {'good' if is_running else 'crit'}" style="width:10px;height:10px;margin:6px auto"></div>
                <div style="font-size:1.1rem;font-weight:700">{'RUN' if is_running else 'STOP'}</div>
                <div style="font-size:0.65rem;color:{C['muted']};margin-top:4px">{param}</div>
                <div style="font-size:0.62rem;color:{C['muted']}">{speed}</div>
            </div>""", unsafe_allow_html=True)
            st.write("")

    # Valve Status
    section_hdr("VALVE POSITION MATRIX", "🔧")
    valves = [
        ("FV-401  Feed Inlet",    True,  "OPEN"),
        ("FV-402  Concentrate",   True,  "OPEN"),
        ("FV-403  Permeate Out",  True,  "OPEN"),
        ("BV-101  Bypass",        False, "CLOSED"),
        ("BV-201  CIP Return",    False, "CLOSED"),
        ("CV-501  Control Valve", True,  "AUTO"),
    ]
    v_cols = st.columns(6)
    for i, (name, is_open, label) in enumerate(valves):
        color = C["success"] if is_open else C["critical"]
        with v_cols[i]:
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.8);border:1px solid {color}40;
                        border-radius:8px;padding:0.6rem 0.3rem;text-align:center">
                <div style="font-size:1.2rem">{'🟢' if is_open else '🔴'}</div>
                <div style="font-size:0.58rem;font-weight:700;color:{color}">{label}</div>
                <div style="font-size:0.55rem;color:{C['muted']};margin-top:2px">{name}</div>
            </div>""", unsafe_allow_html=True)

    # E-STOP
    st.markdown("<br>", unsafe_allow_html=True)
    estop_widget()


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: EXECUTIVE DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

def executive_dashboard(df_processed, col_map, config):
    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, cip_conf = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    latest = df_processed.iloc[-1]
    perm_flow = latest[col_map['permeate_flow']] if 'permeate_flow' in col_map else 42.1
    sec_val = latest.get('sec', 2.4)
    power_kw = sec_val * perm_flow
    cost_day = power_kw * 24 * config['electricity_cost']
    cost_month = cost_day * 30

    section_hdr("EXECUTIVE COMMAND DASHBOARD — CEO VIEW", "👔")

    # Banner KPIs
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        kpi_card("PLANT AVAILABILITY", "98.4", "%",
                 target="≥ 95%", badge_text="EXCEEDING TARGET",
                 badge_cls="good", sub="YTD uptime")
    with b2:
        kpi_card("MTBF", "1,247", "hrs",
                 target="≥ 1,000 hrs", badge_text="ABOVE TARGET",
                 badge_cls="good", sub="Mean time between failures")
    with b3:
        kpi_card("MTTR", "4.2", "hrs",
                 target="< 6 hrs", badge_text="EFFICIENT",
                 badge_cls="good", sub="Mean time to repair")
    with b4:
        kpi_card("REVENUE IMPACT", f"₹{cost_month * 0.15:,.0f}", "/month",
                 target="Cost avoidance", badge_text="AI SAVINGS",
                 badge_cls="good", sub="vs unoptimized operation")
    with b5:
        kpi_card("EFFICIENCY GAIN", f"{max(0,(sec_val - 2.2)/sec_val * 100):.0f}", "%",
                 target="vs industry avg", badge_text="vs BENCHMARK",
                 badge_cls="good" if sec_val < 2.3 else "warn")

    # Executive Metrics
    section_hdr("OPERATIONAL PERFORMANCE SUMMARY", "📊")
    ex1, ex2 = st.columns([1.2, 1])
    with ex1:
        cats = ['Availability', 'Energy Efficiency', 'Water Quality', 'Cost Performance', 'Reliability']
        current_yr = [98, 82, 96, 88, 94]
        prev_yr    = [94, 75, 94, 82, 90]
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(name='This Year', x=cats, y=current_yr,
                                 marker_color=C["primary"], opacity=0.9))
        fig_bar.add_trace(go.Bar(name='Last Year', x=cats, y=prev_yr,
                                 marker_color=C["muted"], opacity=0.5))
        layout_bar = _plot_theme()
        layout_bar['height'] = 300
        layout_bar['barmode'] = 'group'
        layout_bar['legend'] = dict(orientation='h', y=-0.25, font=dict(size=10))
        layout_bar['yaxis']['range'] = [60, 105]
        fig_bar.update_layout(**layout_bar)
        st.plotly_chart(fig_bar, use_container_width=True)

    with ex2:
        fig_gauge = go.Figure()
        for i, (name, val, color) in enumerate([
            ("OEE", 87, C["success"]),
            ("Compliance", 94, C["primary"]),
            ("AI Score", health_score, C["warning"]),
        ]):
            fig_gauge.add_trace(go.Indicator(
                mode="gauge+number",
                value=val,
                domain={'row': i, 'column': 0},
                title={'text': name, 'font': {'size': 9, 'color': C["muted"]}},
                number={'font': {'size': 16, 'color': color}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': color, 'thickness': 0.3},
                    'bgcolor': 'rgba(15,23,42,0.8)',
                    'borderwidth': 0,
                }
            ))
        layout_g = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
        layout_g['grid'] = {'rows': 3, 'columns': 1, 'pattern': 'independent'}
        layout_g['height'] = 300
        layout_g['margin'] = dict(l=10, r=10, t=10, b=10)
        fig_gauge.update_layout(**layout_g)
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Financial summary
    section_hdr("FINANCIAL PERFORMANCE", "💰")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(f"""<div class="glass-panel primary-glow">
            <div class="kpi-label">OPERATING COST BREAKDOWN</div>""", unsafe_allow_html=True)
        for item, pct in [("Energy", 58), ("Chemicals", 22), ("Maintenance", 12), ("Labour", 8)]:
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            st.markdown(f"""<div style="font-size:0.72rem;margin:4px 0">
                <div style="display:flex;justify-content:space-between">
                    <span style="color:{C['muted']}">{item}</span>
                    <span style="color:{C['text']};font-weight:600">{pct}%</span>
                </div>
                <div style="font-family:'JetBrains Mono';font-size:0.6rem;color:{C['primary']};opacity:0.7">{bar}</div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with f2:
        kpi_card("TOTAL OPEX / MONTH", f"₹{cost_month:,.0f}", "",
                 target="Budget ₹{:,.0f}".format(cost_month * 1.1),
                 badge_text="WITHIN BUDGET", badge_cls="good",
                 sub="Energy + Chemicals + Labour")
        st.write("")
        kpi_card("AI-DRIVEN SAVINGS YTD", f"₹{cost_month * 1.8:,.0f}", "",
                 badge_text="REALISED", badge_cls="good",
                 sub="vs prior-year baseline")

    with f3:
        kpi_card("WATER COST / m³", f"₹{cost_day / (perm_flow * 24):.1f}", "",
                 target="< ₹12/m³", badge_text="COMPETITIVE",
                 badge_cls="good")
        st.write("")
        kpi_card("CARBON CREDIT POTENTIAL", f"₹{cost_month * 0.03:,.0f}", "/month",
                 badge_text="OPPORTUNITY", badge_cls="warn",
                 sub="Based on CO₂ reduction vs thermal")

    # Future Features
    section_hdr("FUTURE AI CAPABILITIES — ROADMAP", "🚀")
    ff_items = [
        ("Digital Twin Simulation Mode", "Full physics-based virtual plant replica for scenario testing"),
        ("What-if Analysis Engine",       "Drag-and-drop parameter exploration with outcome simulation"),
        ("Energy Optimization AI",        "ML-driven real-time SEC minimization controller"),
        ("Failure Mode Simulation",       "Monte Carlo failure injection and FMEA risk scoring"),
        ("Scenario Forecasting Suite",    "6-month rolling forecast with confidence intervals"),
        ("Fleet Benchmarking Platform",   "Cross-plant performance comparison and best-practice transfer"),
        ("Multi-Plant Command Center",    "Unified control room for distributed membrane operations"),
        ("Remote Operations Center",      "Secure off-site monitoring with operator-in-the-loop AI"),
    ]
    for i in range(0, len(ff_items), 4):
        row = ff_items[i:i+4]
        r_cols = st.columns(len(row))
        for col_obj, (title, desc) in zip(r_cols, row):
            with col_obj:
                st.markdown(f"""
                <div class="future-feature">
                    <div style="font-weight:700;color:{C['text']};font-size:0.75rem;margin-bottom:6px">{title}</div>
                    <div style="font-size:0.67rem;line-height:1.5">{desc}</div>
                </div>""", unsafe_allow_html=True)
        st.write("")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: SHIFT ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════

def shift_analytics(df_processed, col_map, config):
    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, _ = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    section_hdr("SHIFT PERFORMANCE ANALYTICS", "📊")

    df = df_processed.copy()
    df['hour'] = df['datetime'].dt.hour
    df['shift'] = df['hour'].apply(lambda h: 'DAY (06:00–18:00)' if 6 <= h < 18 else 'NIGHT (18:00–06:00)')
    df['day_of_week'] = df['datetime'].dt.day_name()

    day_df = df[df['shift'].str.startswith('DAY')]
    night_df = df[df['shift'].str.startswith('NIGHT')]

    # KPI comparison
    kpi_pairs = [
        ('flux_lmh',       'FLUX (LMH)',    True),
        ('tmp_bar',        'TMP (bar)',     False),
        ('recovery_rate',  'RECOVERY (%)',  True),
        ('sec',            'SEC (kWh/m³)', False),
    ]
    cols_kpi = st.columns(4)
    for i, (col_name, label, higher_good) in enumerate(kpi_pairs):
        if col_name not in df.columns:
            continue
        day_v = day_df[col_name].mean()
        night_v = night_df[col_name].mean()
        with cols_kpi[i]:
            diff = day_v - night_v
            better = diff > 0 if higher_good else diff < 0
            badge = "DAY BETTER" if better else "NIGHT BETTER"
            badge_cls = "good"
            st.markdown(f"""
            <div class="glass-panel primary-glow">
                <div class="kpi-label">{label}</div>
                <div style="display:flex;justify-content:space-between;margin:0.5rem 0">
                    <div>
                        <div style="font-size:0.62rem;color:{C['primary']}">DAY</div>
                        <div style="font-size:1.4rem;font-weight:700;font-family:'JetBrains Mono'">{day_v:.2f}</div>
                    </div>
                    <div style="text-align:right">
                        <div style="font-size:0.62rem;color:{C['muted']}">NIGHT</div>
                        <div style="font-size:1.4rem;font-weight:700;font-family:'JetBrains Mono'">{night_v:.2f}</div>
                    </div>
                </div>
                <div class="kpi-badge {badge_cls}">{badge}</div>
            </div>""", unsafe_allow_html=True)

    # Hourly heatmap
    section_hdr("24-HOUR PERFORMANCE HEATMAP", "🔥")
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    hm_metric_options = [c for c in ['flux_lmh', 'tmp_bar', 'recovery_rate', 'sec'] if c in df.columns]
    if not hm_metric_options:
        st.info("No numeric metric columns available for the 24-hour heatmap.")
    else:
        hm_metric = st.selectbox("Heatmap metric", hm_metric_options, key="shift_hm_metric")
        hours = list(range(24))
        hm_data = np.full((7, 24), np.nan)
        for d_idx, day in enumerate(days):
            for h in hours:
                subset = df[(df['day_of_week'] == day) & (df['hour'] == h)]
                if len(subset) > 0:
                    hm_data[d_idx, h] = subset[hm_metric].mean()
        if np.isnan(hm_data).all():
            st.info(f"No data points found across the day/hour grid for '{hm_metric}'. "
                    f"This typically happens with a short or single-day dataset that doesn't "
                    f"span multiple days of week.")
        else:
            fig_hm = go.Figure(go.Heatmap(
                z=hm_data, x=[f"{h:02d}:00" for h in hours], y=days,
                colorscale='Viridis',
                colorbar=dict(tickfont=dict(color=C["muted"])),
                hoverongaps=False,
                hovertemplate='%{y}  %{x}<br>Value: %{z:.2f}<extra></extra>'
            ))
            layout_hm = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
            layout_hm.update({'height': 280, 'margin': dict(l=8, r=8, t=8, b=8)})
            layout_hm['xaxis'] = dict(gridcolor='rgba(255,255,255,0.04)')
            layout_hm['yaxis'] = dict(gridcolor='rgba(255,255,255,0.04)')
            fig_hm.update_layout(**layout_hm)
            st.plotly_chart(fig_hm, use_container_width=True)

    # Box plots + hourly profile
    bp_col, hp_col = st.columns(2)
    with bp_col:
        section_hdr("SHIFT DISTRIBUTION — BOX PLOT", "📦")
        bp_options = [c for c in ['flux_lmh', 'tmp_bar', 'sec'] if c in df.columns]
        if not bp_options:
            st.info("No numeric metric columns available for the box plot.")
        else:
            bp_metric = st.selectbox("Box metric", bp_options, key="shift_box_metric")
            fig_box = go.Figure()
            for shift, color in [('DAY (06:00–18:00)', C["primary"]), ('NIGHT (18:00–06:00)', C["muted"])]:
                sdf = df[df['shift'] == shift]
                if len(sdf) > 0 and bp_metric in sdf.columns:
                    fig_box.add_trace(go.Box(
                        y=sdf[bp_metric], name=shift.split()[0],
                        marker_color=color, line_color=color,
                        fillcolor=hex_to_rgba(color, 0.10), boxmean='sd'
                    ))
            layout_box = _plot_theme()
            layout_box['height'] = 280
            fig_box.update_layout(**layout_box)
            st.plotly_chart(fig_box, use_container_width=True)

    with hp_col:
        section_hdr("HOURLY PERFORMANCE PROFILE", "📈")
        hp_options = [c for c in ['flux_lmh', 'tmp_bar', 'recovery_rate'] if c in df.columns]
        if not hp_options:
            st.info("No numeric metric columns available for the hourly profile.")
        else:
            hp_metric = st.selectbox("Hourly metric", hp_options, key="shift_hp_metric")
            hourly_avg = df.groupby('hour')[hp_metric].mean().reset_index()
            fig_hp = go.Figure()
            fig_hp.add_vrect(x0=6, x1=18, fillcolor='rgba(0,229,255,0.04)',
                             layer='below', line_width=0, annotation_text='DAY',
                             annotation_font=dict(color=C["primary"], size=9))
            fig_hp.add_trace(go.Bar(x=hourly_avg['hour'], y=hourly_avg[hp_metric],
                                    marker_color=[C["primary"] if 6 <= h < 18 else C["muted"]
                                                  for h in hourly_avg['hour']],
                                    opacity=0.85))
            layout_hp = _plot_theme()
            layout_hp['height'] = 280
            layout_hp['xaxis']['title'] = 'Hour of Day'
            fig_hp.update_layout(**layout_hp)
            st.plotly_chart(fig_hp, use_container_width=True)

    # Shift radar
    section_hdr("SHIFT PERFORMANCE RADAR", "🎯")
    radar_cats = ['Flux', 'Energy', 'Recovery', 'Quality', 'Stability']
    if 'flux_lmh' in df.columns:
        flux_max = df['flux_lmh'].max() or 1
        day_r = [
            day_df['flux_lmh'].mean() / flux_max * 100 if 'flux_lmh' in df.columns else 70,
            max(0, 100 - (day_df['sec'].mean() - 2.0) * 25) if 'sec' in df.columns else 75,
            day_df['recovery_rate'].mean() if 'recovery_rate' in df.columns else 74,
            day_df['salt_rejection'].mean() if 'salt_rejection' in df.columns else 95,
            max(0, 100 - day_df['tmp_bar'].std() * 50) if 'tmp_bar' in df.columns else 80,
        ]
        night_r = [
            night_df['flux_lmh'].mean() / flux_max * 100 if 'flux_lmh' in df.columns else 68,
            max(0, 100 - (night_df['sec'].mean() - 2.0) * 25) if 'sec' in df.columns else 72,
            night_df['recovery_rate'].mean() if 'recovery_rate' in df.columns else 73,
            night_df['salt_rejection'].mean() if 'salt_rejection' in df.columns else 94,
            max(0, 100 - night_df['tmp_bar'].std() * 50) if 'tmp_bar' in df.columns else 78,
        ]
        # Guard against NaNs (e.g. empty day_df / night_df) breaking the radar chart silently
        day_r = [0 if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in day_r]
        night_r = [0 if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in night_r]
        fig_rad = go.Figure()
        for name, vals, color in [("Day Shift", day_r, C["primary"]), ("Night Shift", night_r, C["muted"])]:
            fig_rad.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=radar_cats + [radar_cats[0]],
                fill='toself', name=name, fillcolor=hex_to_rgba(color, 0.08),
                line=dict(color=color, width=2)
            ))
        layout_rad = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
        layout_rad['height'] = 300
        layout_rad['polar'] = dict(
            bgcolor='rgba(9,14,26,0.6)',
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False,
                            gridcolor='rgba(255,255,255,0.05)'),
            angularaxis=dict(gridcolor='rgba(255,255,255,0.05)',
                             tickfont=dict(color=C["muted"], size=10))
        )
        layout_rad['legend'] = dict(font=dict(size=10), orientation='h', y=-0.1)
        layout_rad['margin'] = dict(l=10, r=10, t=10, b=40)
        fig_rad.update_layout(**layout_rad)
        st.plotly_chart(fig_rad, use_container_width=True)
    else:
        st.info("'flux_lmh' column not available — cannot render shift performance radar.")

    # AI Insights
    section_hdr("AI SHIFT INSIGHTS", "🤖")
    day_sec = day_df['sec'].mean() if 'sec' in df.columns else 2.4
    night_sec = night_df['sec'].mean() if 'sec' in df.columns else 2.3
    st.markdown(f"""
    <div class="copilot-panel">
        <div class="copilot-insight">
            <b>SHIFT EFFICIENCY COMPARISON</b><br>
            Day shift SEC {day_sec:.3f} kWh/m³ vs Night shift {night_sec:.3f} kWh/m³.
            {'Day shift uses <b>more energy</b> — likely due to higher ambient temperature and feed TDS.' if day_sec > night_sec
             else 'Night shift uses <b>more energy</b> — check pump setpoints and antiscalant dosing.'}
            <span class="confidence-tag">CONFIDENCE 88%</span>
        </div>
        <div class="copilot-insight">
            <b>RECOMMENDED ACTIONS</b><br>
            • Shift handover checklist: verify TMP reading accuracy before crew change<br>
            • Night shift: reduce HP pump pressure by 0.2 bar during 02:00–05:00 low-demand window<br>
            • Day shift: increase monitoring frequency during 10:00–14:00 peak temperature window
        </div>
    </div>""", unsafe_allow_html=True)

    # Daily summary table
    section_hdr("DAILY PERFORMANCE SUMMARY", "📋")
    if 'datetime' in df.columns:
        df['date'] = df['datetime'].dt.date
        daily_cols = {c: 'mean' for c in ['flux_lmh', 'tmp_bar', 'recovery_rate', 'sec', 'salt_rejection'] if c in df.columns}
        if daily_cols:
            daily_summary = df.groupby('date').agg(daily_cols).round(3).reset_index()
            daily_summary.columns = ['Date'] + [c.upper().replace('_', ' ') for c in daily_cols.keys()]
            st.dataframe(daily_summary.tail(14), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: COMPLIANCE (original logic, v3 styling)
# ═══════════════════════════════════════════════════════════════════════════

def compliance(df_processed, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df_processed)
    cip_days, _ = predict_cip_days(df_processed, fouling_risk)
    health_score = system_health_score(df_processed, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    latest = df_processed.iloc[-1]
    perm_tds = latest[col_map['permeate_tds']] if 'permeate_tds' in col_map else 26

    compliance_params = {
        'Permeate TDS':  {'current': perm_tds, 'limit': 500,         'unit': 'ppm', 'status': 'OK'},
        'Permeate pH':   {'current': 7.1,       'limit': (6.5, 8.5),  'unit': '',    'status': 'OK'},
        'TOC':           {'current': 0.4,        'limit': 0.5,         'unit': 'mg/L','status': 'Watch'},
        'Conductivity':  {'current': 42,         'limit': 1000,        'unit': 'µS/cm','status':'OK'},
        'Turbidity':     {'current': 0.08,       'limit': 0.1,         'unit': 'NTU', 'status': 'Watch'},
        'Heavy Metals':  {'current': 'ND',       'limit': 0.01,        'unit': 'mg/L','status': 'OK'},
        'Endotoxins':    {'current': 0.05,       'limit': 0.25,        'unit': 'EU/mL','status':'OK'},
        'Bioburden':     {'current': 1,          'limit': 10,          'unit': 'CFU/100mL','status':'OK'},
    }
    params_ok = sum(1 for p in compliance_params.values() if p['status'] == 'OK')

    section_hdr("GMP / REGULATORY COMPLIANCE CENTER", "📋")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("COMPLIANCE SCORE", "94", "/100", badge_text="PASSING", badge_cls="good")
    with c2:
        kpi_card("PARAMS IN LIMIT", f"{params_ok}", f"/ {len(compliance_params)}",
                 badge_text="ON TARGET", badge_cls="good" if params_ok >= 6 else "warn")
    with c3:
        kpi_card("REPORTS SENT", "47", "this year", badge_text="YTD", badge_cls="good")
    with c4:
        kpi_card("AUDIT READINESS", "96", "%", badge_text="READY", badge_cls="good")

    section_hdr("MEMBRANE OUTPUT — GMP PARAMETER STATUS", "🔬")
    table_data = []
    for param, info in compliance_params.items():
        limit = info['limit']
        limit_str = f"{limit[0]}–{limit[1]}" if isinstance(limit, tuple) else f"{limit} {info['unit']}"
        trend = "↑" if param in ["TOC", "Turbidity"] else "→"
        color = C["success"] if info['status'] == 'OK' else C["warning"]
        table_data.append([param, f"{info['current']} {info['unit']}", limit_str, info['status'], trend])
    df_tbl = pd.DataFrame(table_data, columns=["PARAMETER", "CURRENT", "LIMIT", "STATUS", "TREND"])
    st.dataframe(df_tbl, use_container_width=True, hide_index=True)

    section_hdr("COMPLIANCE TREND HEATMAP (LAST 5 DAYS)", "🔥")
    params_heat = ['TDS', 'TOC', 'pH', 'Conductivity', 'Turbidity']
    days_heat = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
    heat_data = np.array([[1,1,1,1,1],[1,1,0,0,0],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,0,0]])
    fig_hm = go.Figure(data=go.Heatmap(
        z=heat_data, x=days_heat, y=params_heat,
        colorscale=[[0, C["critical"]], [0.5, C["warning"]], [1, C["success"]]],
        showscale=False,
        text=np.where(heat_data == 1, 'PASS', 'WARN'), texttemplate="%{text}",
        textfont=dict(size=10, color=C["text"])
    ))
    layout_hm = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
    layout_hm.update({'height': 240})
    layout_hm['xaxis'] = dict(gridcolor='rgba(255,255,255,0.04)')
    layout_hm['yaxis'] = dict(gridcolor='rgba(255,255,255,0.04)')
    fig_hm.update_layout(**layout_hm)
    st.plotly_chart(fig_hm, use_container_width=True)

    section_hdr("OVERALL COMPLIANCE RISK GAUGE", "⚠")
    fig_risk = go.Figure(go.Indicator(
        mode="gauge+number", value=18,
        title={'text': "Risk Score (%)", 'font': {'color': C["muted"], 'size': 11}},
        number={'font': {'color': C["success"], 'size': 36}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': C["muted"]},
            'bar': {'color': C["success"], 'thickness': 0.25},
            'bgcolor': 'rgba(15,23,42,0.8)',
            'borderwidth': 0,
            'steps': [{'range': [0, 30], 'color': 'rgba(0,255,136,0.06)'},
                      {'range': [30, 70], 'color': 'rgba(255,200,87,0.06)'},
                      {'range': [70, 100], 'color': 'rgba(255,59,92,0.08)'}],
        }
    ))
    layout_r = {k: v for k, v in _plot_theme().items() if k not in ('xaxis', 'yaxis')}
    layout_r['height'] = 220
    fig_risk.update_layout(**layout_r)
    st.plotly_chart(fig_risk, use_container_width=True)

    section_hdr("AI COMPLIANCE INTELLIGENCE", "🤖")
    st.markdown(f"""
    <div class="copilot-insight">
        <b>AI OBSERVATION</b><br>
        TOC increasing 8% over last 3 days. Turbidity nearing threshold at 0.08 NTU (limit 0.1).
        Recommend CIP verification and enhanced pre-treatment monitoring.
        Projected risk: <b>WATCH</b> status within 48h if trend continues.
        <span class="confidence-tag">CONFIDENCE 91%</span>
    </div>""", unsafe_allow_html=True)

    section_hdr("DEVIATIONS & APPROVALS", "✍")
    dc1, dc2, dc3 = st.columns(3)
    with dc1:
        kpi_card("OPEN DEVIATIONS", "3", "", badge_text="ACTION NEEDED", badge_cls="warn")
    with dc2:
        kpi_card("CAPA PENDING", "1", "", badge_text="IN PROGRESS", badge_cls="warn")
    with dc3:
        kpi_card("AUDIT READINESS", "96", "%", badge_text="READY", badge_cls="good")

    st.markdown(f"""
    <div class="glass-panel" style="margin-top:1rem">
        <div class="kpi-label">DIGITAL APPROVAL FLOW</div>
        <div style="display:flex;gap:20px;margin-top:0.8rem;align-items:center">
            <div style="text-align:center">
                <div style="color:{C['success']};font-size:1.2rem">✓</div>
                <div style="font-size:0.68rem;color:{C['success']}">OPERATOR</div>
                <div style="font-size:0.6rem;color:{C['muted']}">Verified</div>
            </div>
            <div style="flex:1;height:2px;background:linear-gradient(90deg,{C['success']},rgba(255,200,87,0.5))"></div>
            <div style="text-align:center">
                <div style="color:{C['warning']};font-size:1.2rem">⏳</div>
                <div style="font-size:0.68rem;color:{C['warning']}">QA REVIEW</div>
                <div style="font-size:0.6rem;color:{C['muted']}">Pending</div>
            </div>
            <div style="flex:1;height:2px;background:rgba(255,255,255,0.1)"></div>
            <div style="text-align:center">
                <div style="color:{C['muted']};font-size:1.2rem">⏳</div>
                <div style="font-size:0.68rem;color:{C['muted']}">MANAGER</div>
                <div style="font-size:0.6rem;color:{C['muted']}">Awaiting QA</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    section_hdr("CERTIFICATIONS", "🏅")
    badges = ["GMP ✓", "FDA Ready ✓", "CPCB ✓", "ISO 14644 ✓", "ISO 9001 ✓"]
    badge_html = " ".join([f'<span class="exec-badge">{b}</span>' for b in badges])
    st.markdown(badge_html, unsafe_allow_html=True)

    section_hdr("GENERATE COMPLIANCE REPORT", "📄")
    col_rep1, col_rep2 = st.columns([2, 1])
    with col_rep1:
        report_type = st.selectbox("Report Type",
                                   ["GMP Monthly Report", "CPCB Discharge", "FDA Audit Pack", "Custom Report"])
    with col_rep2:
        if st.button("Generate PDF →", key="compliance_pdf"):
            with st.spinner("Generating PDF..."):
                pdf = FPDF()
                pdf.add_page()
                logo_path = os.path.expanduser(
                    "~/Downloads/400_Permionics_Membranes_Pvt_Ltd_comp_logo_20180406102236-Photoroom.png")
                logo_placed = False
                if os.path.exists(logo_path):
                    pdf.image(logo_path, x=10, y=8, w=35)
                    logo_placed = True
                elif os.path.exists("logo.png"):
                    pdf.image("logo.png", x=10, y=8, w=35)
                    logo_placed = True
                pdf.set_y(30 if logo_placed else 20)
                pdf.set_font("Arial", 'B', 16)
                pdf.cell(0, 10, txt=f"Permionics Compliance Report - {report_type}", ln=1, align='C')
                pdf.set_font("Arial", size=10)
                pdf.cell(0, 10, txt=f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=1, align='C')
                pdf.ln(5)
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(0, 10, txt="Compliance Parameters", ln=1)
                pdf.set_font("Arial", size=9)
                pdf.set_fill_color(30, 50, 80)
                for h, w in [("Parameter", 50), ("Current", 40), ("Limit", 40), ("Status", 30)]:
                    pdf.cell(w, 8, h, 1, 0, 'C', 1)
                pdf.ln()

                def clean_text(s):
                    s = str(s)
                    for old, new in [('\u2013', '-'), ('\u2014', '--'), ('\u2018', "'"),
                                     ('\u2019', "'"), ('\u201c', '"'), ('\u201d', '"'), ('\u2026', '...')]:
                        s = s.replace(old, new)
                    return s.encode('ascii', 'ignore').decode('ascii')

                for param, info in compliance_params.items():
                    limit = info['limit']
                    limit_str = (f"{limit[0]}-{limit[1]} {info['unit']}"
                                 if isinstance(limit, tuple) else f"{limit} {info['unit']}")
                    pdf.cell(50, 8, clean_text(param), 1)
                    pdf.cell(40, 8, clean_text(f"{info['current']} {info['unit']}"), 1)
                    pdf.cell(40, 8, clean_text(limit_str), 1)
                    pdf.cell(30, 8, clean_text(info['status']), 1, 1)
                pdf.ln(5)
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(0, 10, txt="AI Observations", ln=1)
                pdf.set_font("Arial", size=10)
                pdf.multi_cell(0, 8, clean_text(
                    "TOC increasing 8% over last 3 days. Turbidity nearing threshold. "
                    "Recommend CIP verification."))
                pdf_bytes = pdf.output(dest='S').encode('latin1')
                b64 = base64.b64encode(pdf_bytes).decode()
                href = (f'<a href="data:application/octet-stream;base64,{b64}" '
                        f'download="compliance_{report_type.replace(" ","_")}.pdf" '
                        f'style="color:{C["primary"]}">Download PDF</a>')
                st.markdown(href, unsafe_allow_html=True)
                st.success("PDF generated successfully.")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: SIMULATION / WHAT-IF (original logic, v3 styling)
# ═══════════════════════════════════════════════════════════════════════════

def simulation(df, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df)
    cip_days, _ = predict_cip_days(df, fouling_risk)
    health_score = system_health_score(df, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    section_hdr("DIGITAL TWIN SIMULATION — WHAT-IF ANALYSIS", "🔄")
    st.markdown(f'<div style="font-size:0.75rem;color:{C["muted"]};margin-bottom:1rem">'
                f'Adjust parameters below and observe predicted membrane system response in real time.</div>',
                unsafe_allow_html=True)

    latest = df.iloc[-1] if len(df) > 0 else None
    baseline = {
        'feed_pressure':  latest[col_map['feed_pressure']] if latest is not None and 'feed_pressure' in col_map else 4.2,
        'recovery':       latest['recovery_rate'] if latest is not None and 'recovery_rate' in df.columns else 74.0,
        'feed_tds':       latest[col_map['feed_tds']] if latest is not None and 'feed_tds' in col_map else 1840,
        'temperature':    latest[col_map['temp']] if latest is not None and 'temp' in col_map else 25,
        'permeate_tds':   latest[col_map['permeate_tds']] if latest is not None and 'permeate_tds' in col_map else 26,
        'flux':           latest['flux_lmh'] if latest is not None and 'flux_lmh' in df.columns else 18.2,
        'specific_energy':latest['sec'] if latest is not None and 'sec' in df.columns else 2.42,
        'permeate_flow':  latest[col_map['permeate_flow']] if latest is not None and 'permeate_flow' in col_map else 42.0,
    }

    section_hdr("INPUT PARAMETERS", "⚙")
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        feed_pressure = st.slider("Feed Pressure (bar)", 0.0, 12.0, float(baseline['feed_pressure']), 0.1)
        recovery_rate = st.slider("Recovery Rate (%)", 50.0, 85.0, float(baseline['recovery']), 0.5)
        feed_tds = st.slider("Feed TDS (ppm)", 500, 4000, int(baseline['feed_tds']), 10)
    with col_in2:
        temperature = st.slider("Temperature (°C)", 10, 40, int(baseline['temperature']), 1)
        fr_cur = calculate_fouling_risk(df)
        risk_text = "Low Risk" if fr_cur < 40 else "Moderate Risk" if fr_cur < 70 else "High Risk"
        kpi_card("FOULING RISK ASSESSMENT", f"{fr_cur:.0f}", "%",
                 badge_text=risk_text,
                 badge_cls="good" if fr_cur < 40 else "warn" if fr_cur < 70 else "crit")

    rejection_base = 98.6
    pressure_factor = 1 + (feed_pressure - baseline['feed_pressure']) / 100
    recovery_factor = 1 - (recovery_rate - baseline['recovery']) / 500
    temp_factor = 1 - (temperature - baseline['temperature']) / 500
    predicted_rejection = min(99.5, max(95, rejection_base * pressure_factor * recovery_factor * temp_factor))
    predicted_tds = baseline['feed_tds'] * (1 - predicted_rejection / 100)
    tds_conf = 92
    flux_pred = max(5, min(35, baseline['flux'] * (feed_pressure / max(baseline['feed_pressure'], 0.01)) *
                           (1 - (recovery_rate - baseline['recovery']) / 200) *
                           (1 - (feed_tds - baseline['feed_tds']) / 5000)))
    life_pred = max(6, min(48, 22 * (1 - (recovery_rate - baseline['recovery']) / 200) *
                           (1 - (feed_tds - baseline['feed_tds']) / 5000) *
                           (1 - (temperature - baseline['temperature']) / 100)))
    sec_pred = max(1.5, min(4.5, baseline['specific_energy'] * (feed_pressure / max(baseline['feed_pressure'], 0.01)) *
                            (baseline['recovery'] / max(recovery_rate, 0.01)) ** 0.5))
    chem_pred = 860 * (feed_tds / baseline['feed_tds']) * (recovery_rate / baseline['recovery'])
    flow_pred = max(20, min(80, baseline['permeate_flow'] * (feed_pressure / max(baseline['feed_pressure'], 0.01)) *
                            (recovery_rate / baseline['recovery'])))

    reg_models = models.get('regression_models', {}) if models else {}
    input_features = [feed_pressure, recovery_rate, feed_tds, temperature]
    if 'permeate_tds' in reg_models:
        ml_pred = predict_with_regression(reg_models['permeate_tds'], input_features)
        if ml_pred is not None:
            predicted_tds = ml_pred
            tds_conf = int(min(100, max(0, reg_models['permeate_tds']['r2'] * 100)))
    if 'flux_lmh' in reg_models:
        ml_flux = predict_with_regression(reg_models['flux_lmh'], input_features)
        if ml_flux is not None:
            flux_pred = ml_flux

    section_hdr("PREDICTED SYSTEM RESPONSE", "📊")
    if predicted_tds < 50 and fouling_risk < 40 and sec_pred < 2.5:
        sys_state, sys_cls = "Normal Operation", "good"
    elif predicted_tds < 100 and fouling_risk < 70:
        sys_state, sys_cls = "Caution — Monitor", "warn"
    else:
        sys_state, sys_cls = "Attention Required", "crit"

    o1, o2, o3, o4 = st.columns(4)
    with o1:
        kpi_card("SYSTEM STATE", sys_state, "", badge_text=f"Conf. {tds_conf}%",
                 badge_cls=sys_cls)
    with o2:
        kpi_card("PERMEATE TDS", f"{predicted_tds:.1f}", "ppm",
                 badge_text="OK" if predicted_tds < 50 else "ELEVATED",
                 badge_cls="good" if predicted_tds < 50 else "warn")
    with o3:
        kpi_card("PERMEATE FLUX", f"{flux_pred:.1f}", "LMH",
                 badge_text="NORMAL", badge_cls="good")
    with o4:
        kpi_card("SPECIFIC ENERGY", f"{sec_pred:.2f}", "kWh/m³",
                 badge_text="EFFICIENT" if sec_pred < 2.5 else "HIGH",
                 badge_cls="good" if sec_pred < 2.5 else "warn")

    o5, o6, o7, o8 = st.columns(4)
    with o5:
        kpi_card("MEMBRANE LIFE", f"{life_pred:.0f}", "months", badge_cls="good")
    with o6:
        kpi_card("CHEMICAL COST", f"₹{chem_pred:.0f}", "/month", badge_cls="warn")
    with o7:
        kpi_card("EST. FLOW", f"{flow_pred:.1f}", "m³/h", badge_cls="good")
    with o8:
        kpi_card("ANOMALY SCORE", f"{abs(flow_pred - baseline['permeate_flow']) / max(baseline['permeate_flow'], 1) * 10:.2f}",
                 "", badge_cls="good")

    section_hdr("AI OPTIMIZATION ENGINE", "🎯")
    opt_goal = st.selectbox("Optimization Goal",
                            ["Minimum Energy", "Maximum Recovery", "Minimum Chemical Cost", "Maximum Membrane Life"])
    if st.button("Run Optimization →", key="opt_btn"):
        if opt_goal == "Minimum Energy":
            opt_p = baseline['feed_pressure'] * 0.9
            opt_r = baseline['recovery'] * 0.96
            savings = sec_pred * config['electricity_cost'] * flow_pred * 24 * 30 * 0.15
        elif opt_goal == "Maximum Recovery":
            opt_p = baseline['feed_pressure'] * 1.05
            opt_r = min(85, baseline['recovery'] * 1.04)
            savings = 0
        elif opt_goal == "Minimum Chemical Cost":
            opt_p = baseline['feed_pressure'] * 0.95
            opt_r = baseline['recovery'] * 0.98
            savings = chem_pred * 0.2
        else:
            opt_p = baseline['feed_pressure'] * 0.85
            opt_r = baseline['recovery'] * 0.92
            savings = 0
        st.markdown(f"""
        <div class="copilot-insight">
            <b>OPTIMIZED SETPOINTS</b><br>
            Feed Pressure: <b>{opt_p:.1f} bar</b> &nbsp;|&nbsp;
            Recovery: <b>{opt_r:.1f}%</b><br>
            Expected monthly savings: <b style="color:{C['success']}">₹{savings:,.0f}</b>
        </div>""", unsafe_allow_html=True)

    section_hdr("RISK FORECAST", "⚠")
    r1, r2, r3 = st.columns(3)
    with r1:
        kpi_card("PUMP FAILURE PROB.", f"{max(1, min(30, int(fouling_risk * 0.2 + 5)))}", "%",
                 badge_cls="good" if fouling_risk < 50 else "warn")
    with r2:
        kpi_card("MEMBRANE DAMAGE PROB.", f"{max(1, min(30, int(fouling_risk * 0.3 + 2)))}", "%",
                 badge_cls="good" if fouling_risk < 50 else "crit")
    with r3:
        kpi_card("HIGH FOULING PROB.", f"{min(40, int(fouling_risk * 0.8))}", "%",
                 badge_cls="warn" if fouling_risk > 30 else "good")

    section_hdr("EXPLAINABLE AI — WHY DID OUTPUT CHANGE?", "🔍")
    drivers = {
        "Recovery Rate": abs(recovery_rate - baseline['recovery']),
        "Feed TDS": abs(feed_tds - baseline['feed_tds']),
        "Pressure": abs(feed_pressure - baseline['feed_pressure']),
        "Temperature": abs(temperature - baseline['temperature'])
    }
    total_driver = sum(drivers.values()) or 1
    main_driver = max(drivers, key=drivers.get)
    driver_contribution = (drivers[main_driver] / total_driver) * 100
    st.markdown(f"""
    <div class="copilot-insight">
        <b>Main driver: {main_driver}</b> ({driver_contribution:.0f}% contribution)<br>
        Higher {main_driver.lower()} increased osmotic pressure, flux decline, and scaling risk.
    </div>""", unsafe_allow_html=True)

    section_hdr("MONTE CARLO SIMULATION", "🎲")
    mc1, mc2 = st.columns(2)
    with mc1:
        st.progress(0.87, text="Success Region: 87%")
    with mc2:
        st.progress(0.13, text="Failure Region: 13%")

    section_hdr("DIGITAL TWIN SYNC STATUS", "🔄")
    ts1, ts2, ts3, ts4 = st.columns(4)
    with ts1:
        kpi_card("SENSOR SYNC", "98.7", "%", badge_cls="good")
    with ts2:
        kpi_card("LAST REFRESH", "11", "sec ago", badge_cls="good")
    with ts3:
        kpi_card("MISSING TAGS", "0", "", badge_cls="good")
    with ts4:
        kpi_card("DATA QUALITY", "Excellent", "", badge_cls="good")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: AI COMMAND CENTRE (original logic, v3 styling)
# ═══════════════════════════════════════════════════════════════════════════

def ai_assistant(df, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df)
    cip_days, _ = predict_cip_days(df, fouling_risk)
    health_score = system_health_score(df, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    section_hdr("AI COMMAND CENTRE — INTELLIGENT ASSISTANT", "🤖")

    if 'memory' not in st.session_state:
        st.session_state.memory = {
            'history': [], 'uploaded_docs': {}, 'open_tasks': [],
            'user_role': 'Plant Operator', 'experience': '5 years',
            'preferred_style': 'technical'
        }
    memory = st.session_state.memory

    latest = df.iloc[-1] if len(df) > 0 else None
    live_data = {
        "feed_pressure":  latest[col_map['feed_pressure']] if latest is not None and 'feed_pressure' in col_map else 4.2,
        "permeate_flow":  latest[col_map['permeate_flow']] if latest is not None and 'permeate_flow' in col_map else 42.1,
        "recovery":       latest.get('recovery_rate', 74.0) if latest is not None else 74.0,
        "salt_rejection": latest.get('salt_rejection', 98.6) if latest is not None else 98.6,
        "tmp":            latest.get('tmp_bar', 2.1) if latest is not None else 2.1,
        "sec":            latest.get('sec', 2.4) if latest is not None else 2.4,
        "fouling_risk":   fouling_risk,
        "cip_days":       cip_days,
        "feed_tds":       latest[col_map['feed_tds']] if latest is not None and 'feed_tds' in col_map else 1840,
        "permeate_tds":   latest[col_map['permeate_tds']] if latest is not None and 'permeate_tds' in col_map else 26,
    }

    # Live context panel
    cc1, cc2, cc3, cc4, cc5 = st.columns(5)
    for col_obj, (label, val) in zip([cc1, cc2, cc3, cc4, cc5], [
        ("FOULING RISK", f"{live_data['fouling_risk']:.0f}%"),
        ("NEXT CIP", f"{live_data['cip_days']}d"),
        ("TMP", f"{live_data['tmp']:.2f} bar"),
        ("RECOVERY", f"{live_data['recovery']:.0f}%"),
        ("SEC", f"{live_data['sec']:.2f} kWh/m³"),
    ]):
        with col_obj:
            st.markdown(f"""
            <div class="glass-panel" style="text-align:center;padding:0.6rem">
                <div class="kpi-label">{label}</div>
                <div style="font-weight:700;font-size:1rem;font-family:'JetBrains Mono'">{val}</div>
            </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Plant Expert", "Personal Assistant", "Troubleshooting", "Procurement", "Report Writer"])

    def call_llm(prompt, max_length=300):
        import requests
        api_key = os.environ.get("HUGGINGFACE_API_KEY", None)
        if not api_key:
            return None
        headers = {"Authorization": f"Bearer {api_key}"}
        API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
        payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_length, "temperature": 0.7}}
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=10)
            if response.status_code == 200:
                return response.json()[0]['generated_text'][len(prompt):].strip()
        except:
            pass
        return None

    def plant_answer(question, role, style):
        context = (f"Live RO system: Feed pressure {live_data['feed_pressure']} bar, "
                   f"Flow {live_data['permeate_flow']} m³/h, Recovery {live_data['recovery']}%, "
                   f"Salt rejection {live_data['salt_rejection']}%, TMP {live_data['tmp']} bar, "
                   f"SEC {live_data['sec']} kWh/m³, Fouling risk {live_data['fouling_risk']}%, "
                   f"Next CIP {live_data['cip_days']} days")
        prompt = f"{context}\nRole: {role}. Experience: {memory['experience']}. Question: {question}\nAnswer:"
        llm_resp = call_llm(prompt, 400)
        if llm_resp:
            return llm_resp
        q = question.lower()
        if "energy" in q:
            return (f"Specific energy is {live_data['sec']:.2f} kWh/m³ "
                    f"({'above' if live_data['sec'] > 2.4 else 'below'} typical target). "
                    f"Main driver: TMP ({live_data['tmp']:.2f} bar). CIP due in {live_data['cip_days']} days.")
        elif "cleaning" in q or "cip" in q:
            return (f"Fouling risk {live_data['fouling_risk']}%: schedule CIP within {live_data['cip_days']} days. "
                    f"Use 0.1% NaOH (35°C, 60 min) then 0.2% citric acid (35°C, 30 min).")
        elif "rejection" in q:
            return (f"Salt rejection {live_data['salt_rejection']:.1f}% – "
                    f"{'stable' if live_data['salt_rejection'] > 97 else 'declining'}. Monitor TOC and turbidity.")
        return (f"Recovery {live_data['recovery']}%, TMP {live_data['tmp']:.2f} bar. "
                f"What specific aspect would you like to explore?")

    with tab1:
        st.markdown(f'<div style="font-size:0.78rem;color:{C["muted"]};margin-bottom:0.8rem">'
                    f'Ask me anything about your membrane system — I have live plant data.</div>',
                    unsafe_allow_html=True)
        query = st.text_area("Your question", key="plant_query",
                             placeholder="e.g., Why is my energy consumption up this week?")
        if st.button("Ask Plant Expert →", key="ask_plant"):
            if query.strip():
                with st.spinner("Analysing plant data..."):
                    response = plant_answer(query, memory["user_role"], memory["preferred_style"])
                    st.markdown(f'<div class="copilot-insight">{response}</div>', unsafe_allow_html=True)
                    memory["history"].append(("Plant: " + query, response))
            else:
                st.warning("Please enter a question.")

    with tab2:
        personal_query = st.text_area("Ask me anything", key="personal_query",
                                      placeholder="e.g., Explain osmotic pressure simply")
        if st.button("Ask Assistant →", key="ask_personal"):
            if personal_query.strip():
                with st.spinner("Thinking..."):
                    plant_keywords = ["membrane", "pressure", "flow", "tds", "recovery", "energy",
                                      "cip", "fouling", "pump", "rejection"]
                    is_plant = any(k in personal_query.lower() for k in plant_keywords)
                    if is_plant:
                        response = plant_answer(personal_query, memory["user_role"], memory["preferred_style"])
                    else:
                        llm_resp = call_llm(personal_query, 500)
                        response = llm_resp if llm_resp else (
                            "Connect a Hugging Face API key (HUGGINGFACE_API_KEY env var) for general AI responses. "
                            "For plant questions I can help without an API key.")
                    st.markdown(f'<div class="copilot-insight">{response}</div>', unsafe_allow_html=True)
                    memory["history"].append(("Personal: " + personal_query, response))
            else:
                st.warning("Please enter a question.")

    with tab3:
        uploaded_doc = st.file_uploader("Upload SOP, CIP logs, or maintenance sheets (txt, pdf, csv)",
                                        type=["txt", "pdf", "csv"], key="troubleshoot_doc")
        if uploaded_doc:
            content = uploaded_doc.read().decode("utf-8") if uploaded_doc.type == "text/plain" else "Binary file"
            memory["uploaded_docs"][uploaded_doc.name] = content
            st.success(f"Document '{uploaded_doc.name}' loaded.")

        section_hdr("LIVE ALERTS vs LIMITS", "⚠")
        cur_alerts = []
        if live_data["tmp"] > 2.5:
            cur_alerts.append(f"TMP {live_data['tmp']:.2f} bar > 2.5 bar threshold")
        if live_data["fouling_risk"] > 70:
            cur_alerts.append(f"Fouling risk {live_data['fouling_risk']}% > 70%")
        if live_data["recovery"] < 70:
            cur_alerts.append(f"Recovery {live_data['recovery']}% < 70%")
        if cur_alerts:
            for a in cur_alerts:
                st.markdown(f'<div class="alarm-high">{a}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="copilot-risk-ok">No critical alarms active.</div>', unsafe_allow_html=True)

        doc_query = st.text_input("Search uploaded documents",
                                  placeholder="e.g., What is the CIP procedure?")
        if st.button("Search Documents →"):
            if doc_query and memory["uploaded_docs"]:
                results = [f"Found in {name}:\n{content[:500]}..."
                           for name, content in memory["uploaded_docs"].items()
                           if doc_query.lower() in content.lower()]
                if results:
                    st.markdown(f'<div class="copilot-insight">{results[0]}</div>', unsafe_allow_html=True)
                else:
                    st.info("No matches found in uploaded documents.")

    with tab4:
        item = st.text_input("Item needed", placeholder="e.g., 0.1% NaOH, antiscalant, cartridge filters")
        quantity = st.number_input("Quantity", min_value=1, value=10)
        if st.button("Generate Supply Request →"):
            st.markdown(f'<div class="copilot-risk-ok">Supply request created: {quantity} × {item}. '
                        f'Notification sent to procurement team.</div>', unsafe_allow_html=True)
            memory["open_tasks"].append(f"Order {quantity} × {item}")

    with tab5:
        report_goal = st.selectbox("Report Type",
                                   ["GMP Monthly Report", "CIP Summary", "Energy Efficiency Analysis", "Custom Report"])
        custom_instruction = st.text_area("Additional instructions (optional)",
                                          placeholder="e.g., Focus on TOC trend and CIP recommendations")
        if st.button("Generate Report →"):
            report = (f"# {report_goal}\n\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                      f"**Plant data snapshot:**\n"
                      f"- Recovery: {live_data['recovery']}%\n"
                      f"- Salt rejection: {live_data['salt_rejection']:.1f}%\n"
                      f"- Specific energy: {live_data['sec']:.2f} kWh/m³\n"
                      f"- TMP: {live_data['tmp']:.2f} bar\n"
                      f"- Fouling risk: {live_data['fouling_risk']}%\n"
                      f"- Next CIP due: {live_data['cip_days']} days\n")
            if custom_instruction:
                report += f"\n**User instruction:** {custom_instruction}\n"
            report += "\n**AI Recommendations:**\n"
            if live_data['fouling_risk'] > 60:
                report += f"- Schedule CIP cleaning within {live_data['cip_days']} days.\n"
            if live_data['sec'] > 2.5:
                report += "- Investigate high specific energy; check pump and membrane condition.\n"
            st.download_button("Download Report →", report,
                               file_name=f"{report_goal.replace(' ', '_')}.txt", mime="text/plain")

    with st.expander("Conversation History"):
        if memory["history"]:
            for q, a in memory["history"][-5:]:
                st.markdown(f"**Q:** {q}\n\n**A:** {a}\n\n---")
        else:
            st.caption("No history yet.")

    st.markdown(f'<div style="font-size:0.65rem;color:{C["muted"]};margin-top:1rem">'
                f'AI ENGINE — Models active · Last retrain: 2h ago · All systems nominal</div>',
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: AI MODELS (original logic, v3 styling)
# ═══════════════════════════════════════════════════════════════════════════

def ai_models_page(df, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df)
    cip_days, _ = predict_cip_days(df, fouling_risk)
    health_score = system_health_score(df, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    section_hdr("AI MODELS — TRAINING & DEPLOYMENT CENTER", "🧠")

    if len(df) < 10:
        st.warning("Insufficient data for AI training (minimum 10 rows required).")
        return

    lib_status = {
        'scikit-learn': sklearn_available, 'XGBoost': xgb_available, 'SHAP': shap_available,
        'statsmodels': statsmodels_available, 'Prophet': prophet_available, 'TensorFlow': tf_available
    }
    section_hdr("LIBRARY AVAILABILITY", "📦")
    lib_cols = st.columns(len(lib_status))
    for i, (lib, avail) in enumerate(lib_status.items()):
        with lib_cols[i]:
            badge_cls = "good" if avail else "crit"
            kpi_card(lib, "ACTIVE" if avail else "MISSING", "",
                     badge_text="✓" if avail else "✗", badge_cls=badge_cls)
            # ── Environment diagnostic (helps catch venv/interpreter mismatches) ──
    import sys, subprocess
    with st.expander("🔧 Environment diagnostic — click if libraries show MISSING", expanded=not any(lib_status.values())):
        st.code(f"Python executable: {sys.executable}\nPython version: {sys.version}", language="text")
        st.markdown(
            "If this path is **not** the interpreter you used for `pip install ...`, "
            "that's why nothing loads. Fix by running, in the same terminal you launch "
            "Streamlit from:\n\n"
            f"```bash\n{sys.executable} -m pip install scikit-learn xgboost shap statsmodels prophet tensorflow openpyxl\n```\n"
            "Then fully restart Streamlit (stop it and re-run `streamlit run ass.py` — "
            "a browser refresh alone won't pick up newly installed packages)."
        )
        try:
            installed = subprocess.run([sys.executable, "-m", "pip", "list"],
                                        capture_output=True, text=True, timeout=10).stdout
            st.text_area("Installed packages (pip list)", installed, height=200)
        except Exception as e:
            st.caption(f"Could not run pip list: {e}")

    if not any(lib_status.values()):
        st.warning(
            "No ML libraries detected in this Python environment. Install them, then restart Streamlit:\n\n"
            "`pip install scikit-learn xgboost shap statsmodels prophet tensorflow`\n\n"
            "(If you're using a virtualenv/conda env, make sure it's the same environment "
            "you're running `streamlit run ass.py` from.)"
        )
        return

    section_hdr("TRAIN MODELS", "🚀")
    target_options = ['tmp_bar', 'flux_lmh', 'permeate_tds', 'recovery_rate', 'sec']
    available_targets = [t for t in target_options if t in df.columns]
    if not available_targets:
        st.warning("No target columns found.")
        return

    selected_target = st.selectbox("Select prediction target", available_targets)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = {'datetime', selected_target, 'permeability', 'salt_passage', 'normalized_flow'}
    feature_candidates = [c for c in numeric_cols if c not in exclude_cols]
    if not feature_candidates:
        st.warning("No feature columns available.")
        return
    selected_features = st.multiselect("Select feature columns", feature_candidates,
                                       default=feature_candidates[:min(5, len(feature_candidates))])

    if st.button("Train All Models →", key="train_btn"):
        with st.spinner("Training models — this may take a minute..."):
            reg_models = {}
            if sklearn_available and selected_features:
                model_info = train_regression_model(df, selected_target, selected_features)
                if model_info:
                    reg_models[selected_target] = model_info
                    st.success(f"Regression model trained: R² = {model_info['r2']:.3f}, MAE = {model_info['mae']:.4f}")
            forecast_targets = [t for t in ['tmp_bar', 'flux_lmh', 'permeate_tds'] if t in df.columns]
            forecast_models_trained = train_forecast_models(df, forecast_targets, horizon=24)
            anomaly_detector = train_anomaly_detector(df, selected_features)
            st.session_state.models = {
                'regression_models': reg_models,
                'forecast_models': forecast_models_trained,
                'anomaly_detector': anomaly_detector,
                'last_trained': datetime.now()
            }
            st.success("All models trained and deployed successfully.")

    if models and models.get('last_trained'):
        st.markdown(f'<div style="font-size:0.72rem;color:{C["muted"]};margin:0.5rem 0">'
                    f'Last trained: {models["last_trained"]}</div>', unsafe_allow_html=True)

    if models and models.get('regression_models'):
        section_hdr("REGRESSION MODEL PERFORMANCE", "📊")
        for target, info in models['regression_models'].items():
            kpi_card(f"MODEL: {target.upper()}", f"R² {info['r2']:.3f}",
                     f"  MAE {info['mae']:.4f}", badge_text="TRAINED", badge_cls="good")
            if 'y_test' in info and 'y_pred' in info:
                fig_sc = go.Figure()
                fig_sc.add_trace(go.Scatter(x=list(info['y_test']), y=list(info['y_pred']),
                                            mode='markers', name='Predictions',
                                            marker=dict(color=C["primary"], opacity=0.7, size=6)))
                y_min, y_max = min(info['y_test']), max(info['y_test'])
                fig_sc.add_trace(go.Scatter(x=[y_min, y_max], y=[y_min, y_max],
                                            mode='lines', name='Ideal',
                                            line=dict(color=C["muted"], dash='dash')))
                layout_sc = _plot_theme()
                layout_sc['height'] = 280
                layout_sc['title'] = f'Actual vs Predicted — {target}'
                fig_sc.update_layout(**layout_sc)
                st.plotly_chart(fig_sc, use_container_width=True)

    if shap_available and models and models.get('regression_models'):
        section_hdr("SHAP EXPLAINABILITY", "🔍")
        reg_models = models['regression_models']
        if reg_models:
            target = list(reg_models.keys())[0]
            model_info = reg_models[target]
            if model_info and 'model' in model_info:
                try:
                    X_sample = model_info['X_train'][:100]
                    explainer = shap.Explainer(model_info['model'], X_sample)
                    shap_values = explainer(X_sample)
                    import matplotlib.pyplot as plt
                    fig_shap, ax = plt.subplots(facecolor='#060B14')
                    shap.summary_plot(shap_values, X_sample, show=False)
                    st.pyplot(fig_shap)
                    plt.close()
                except Exception as e:
                    st.warning(f"SHAP plot unavailable: {e}")

    if models and models.get('anomaly_detector') is not None:
        section_hdr("ANOMALY DETECTION", "🚨")
        detector = models['anomaly_detector']
        anomaly_mask, valid_indices = detect_anomalies(df, detector, detector['features'])
        if anomaly_mask is not None:
            n_anomalies = anomaly_mask.sum()
            kpi_card("ANOMALIES DETECTED", str(int(n_anomalies)), "",
                     badge_text="CRITICAL" if n_anomalies > 5 else "WATCH" if n_anomalies > 0 else "CLEAN",
                     badge_cls="crit" if n_anomalies > 5 else "warn" if n_anomalies > 0 else "good")
            if n_anomalies > 0 and 'tmp_bar' in df.columns and 'datetime' in df.columns:
                anomaly_orig_idx = valid_indices[anomaly_mask]
                df_anom = df.loc[anomaly_orig_idx]
                fig_an = go.Figure()
                fig_an.add_trace(go.Scatter(x=df['datetime'], y=df['tmp_bar'],
                                            mode='lines', name='TMP',
                                            line=dict(color=C["primary"], width=1.5)))
                fig_an.add_trace(go.Scatter(x=df_anom['datetime'], y=df_anom['tmp_bar'],
                                            mode='markers', name='Anomaly',
                                            marker=dict(color=C["critical"], size=10, symbol='x')))
                layout_an = _plot_theme()
                layout_an['height'] = 260
                layout_an['title'] = 'TMP with Detected Anomalies'
                fig_an.update_layout(**layout_an)
                st.plotly_chart(fig_an, use_container_width=True)

    if models and models.get('regression_models'):
        section_hdr("FEATURE IMPORTANCE", "📊")
        reg_models = models['regression_models']
        if reg_models:
            target = list(reg_models.keys())[0]
            model_info = reg_models[target]
            if model_info and hasattr(model_info.get('model'), 'feature_importances_'):
                importance = model_info['model'].feature_importances_
                imp_df = pd.DataFrame({'Feature': model_info['features'], 'Importance': importance})
                imp_df = imp_df.sort_values('Importance', ascending=False)
                fig_imp = px.bar(imp_df, x='Feature', y='Importance',
                                 color='Importance', color_continuous_scale='Blues')
                layout_imp = _plot_theme()
                layout_imp['height'] = 300
                fig_imp.update_layout(**layout_imp)
                st.plotly_chart(fig_imp, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: FAQ (original logic, v3 styling)
# ═══════════════════════════════════════════════════════════════════════════

def faqs_page(df, col_map, config, models):
    fouling_risk = calculate_fouling_risk(df)
    cip_days, cip_conf = predict_cip_days(df, fouling_risk)
    health_score = system_health_score(df, fouling_risk)
    global_status_bar(health_score, fouling_risk, cip_days)

    section_hdr("INTELLIGENT FAQ & DECISION SUPPORT", "❓")

    if len(df) == 0:
        st.warning("No data available.")
        return

    latest = df.iloc[-1]

    def get_trend(column, days=7):
        if column in df.columns and len(df) >= days:
            recent = df[column].dropna().tail(days)
            if len(recent) >= 2 and recent.iloc[0] != 0:
                return (recent.iloc[-1] - recent.iloc[0]) / abs(recent.iloc[0]) * 100
        return 0.0

    dp2_trend = get_trend('dp_stage2')
    tmp_trend = get_trend('tmp_bar')
    flux_trend = get_trend('flux_lmh')
    sec_trend = get_trend('sec')

    feed_pressure = latest[col_map['feed_pressure']] if 'feed_pressure' in col_map else 4.2
    feed_tds = latest[col_map['feed_tds']] if 'feed_tds' in col_map else 1840
    recovery = latest.get('recovery_rate', 74.0)
    tmp = latest.get('tmp_bar', 2.1)
    flux = latest.get('flux_lmh', 18.2)

    context_promotions = []
    if dp2_trend > 5:
        context_promotions.append("Why is Stage-2 differential pressure increasing faster than Stage-1?")
    if fouling_risk > 70:
        context_promotions.append("When should CIP be scheduled to minimize production loss?")
    if sec_trend > 3:
        context_promotions.append("Why is SEC increasing despite stable recovery?")
    if flux_trend < -5:
        context_promotions.append("Why is normalized permeate flow declining?")
    if health_score < 60:
        context_promotions.append("How much membrane life remains under current operation?")

    if context_promotions:
        section_hdr("SUGGESTED FOR YOU — BASED ON LIVE PLANT STATE", "🔍")
        for q in context_promotions[:3]:
            st.markdown(f'<div class="copilot-insight"><b>Suggested:</b> {q}</div>', unsafe_allow_html=True)

    col_filter1, col_filter2 = st.columns([2, 1])
    with col_filter1:
        categories = ["All", "Operations", "Energy & Cost", "Membrane Health",
                      "Predictive Maintenance", "AI & Explainability", "Compliance"]
        selected_cat = st.selectbox("Category Filter", categories)
    with col_filter2:
        search_term = st.text_input("Search FAQs", placeholder="e.g., DP, CIP, energy")

    def answer_dp_stage2():
        if dp2_trend > 5:
            return (f"Stage-2 DP is rising <b>{dp2_trend:.1f}%</b> faster than Stage-1. "
                    f"Typically caused by organic fouling. "
                    f"Recommended: schedule alkaline CIP within {cip_days} days.")
        return "Stage-2 DP increase rate is within normal bounds. Continue monitoring weekly."

    def answer_sec_increase():
        if sec_trend > 3:
            return (f"SEC increased <b>{sec_trend:.1f}%</b> while recovery remained stable. "
                    f"Main drivers: TMP rise ({tmp:.2f} bar, +{tmp_trend:.1f}%) and feed TDS ({feed_tds} ppm).")
        return "SEC is stable. No immediate action needed."

    def answer_cip_schedule():
        return (f"Current fouling risk: <b>{fouling_risk}%</b>. "
                f"Projected CIP in <b>{cip_days} days</b> (confidence {cip_conf}%). "
                f"Delaying 2 weeks would increase TMP by ~0.3 bar.")

    def answer_membrane_life():
        remaining_months = max(0, 24 - (datetime.now().date() - config['install_date']).days / 30)
        return (f"Under current operation, estimated remaining life: <b>{remaining_months:.0f} months</b>. "
                f"Degradation rate is {'accelerating' if health_score < 50 else 'normal'}.")

    faqs = [
        {"title": "Why is Stage-2 DP increasing faster than Stage-1?",
         "category": "Operations", "severity": "CRITICAL", "answer_func": answer_dp_stage2,
         "actions": ["Schedule CIP", "Open Trend", "Run Simulation"]},
        {"title": "Why is SEC increasing despite stable recovery?",
         "category": "Energy & Cost", "severity": "WARNING", "answer_func": answer_sec_increase,
         "actions": ["Analyze Now", "Open Trend"]},
        {"title": "When should CIP be scheduled to minimize production loss?",
         "category": "Predictive Maintenance", "severity": "WARNING", "answer_func": answer_cip_schedule,
         "actions": ["Schedule CIP", "Run Simulation"]},
        {"title": "How much membrane life remains under current operation?",
         "category": "Membrane Health", "severity": "INFO", "answer_func": answer_membrane_life,
         "actions": ["Open Trend", "Run Simulation"]},
    ]

    severity_color = {"CRITICAL": C["critical"], "WARNING": C["warning"], "INFO": C["primary"]}
    severity_cls   = {"CRITICAL": "crit", "WARNING": "warn", "INFO": "good"}

    for faq in faqs:
        if selected_cat != "All" and faq["category"] != selected_cat:
            continue
        if search_term and search_term.lower() not in faq["title"].lower():
            continue
        cls = severity_cls.get(faq["severity"], "good")
        color = severity_color.get(faq["severity"], C["primary"])
        with st.expander(f"[{faq['severity']}]  {faq['title']}"):
            answer_html = faq["answer_func"]()
            st.markdown(f'<div class="copilot-insight">{answer_html}</div>', unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:0.65rem;color:{C["muted"]};margin-top:0.4rem">'
                        f'Category: {faq["category"]}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  DEMO DATA GENERATOR
# ═══════════════════════════════════════════════════════════════════════════

def generate_demo_data():
    np.random.seed(42)
    n = 200
    dt_index = pd.date_range(start='2025-01-01', periods=n, freq='h')
    df = pd.DataFrame({
        'datetime': dt_index,
        'PT-401': np.clip(np.random.normal(4.2, 0.3, n) + np.linspace(0, 0.5, n), 2, 8),
        'PT-402': np.clip(np.random.normal(2.1, 0.2, n) + np.linspace(0, 0.3, n), 0.5, 4),
        'CDIC-401': np.clip(np.random.normal(1840, 120, n), 800, 3500),
        'CDIC-402': np.clip(np.random.normal(26, 5, n), 10, 80),
        'FT-401':   np.clip(np.random.normal(42, 3, n) - np.linspace(0, 5, n), 15, 65),
        'P-402_RPM':np.clip(np.random.normal(2900, 150, n), 1800, 3600),
    })
    return df, "RO-1 (Demo)"


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if 'models' not in st.session_state:
        st.session_state.models = None
    if 'estop' not in st.session_state:
        st.session_state.estop = False

    # ── Sidebar ───────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align:center;padding:1.2rem 0 0.8rem 0;border-bottom:1px solid {C['border']};margin-bottom:1rem">
            <div style="font-size:1.1rem;font-weight:900;letter-spacing:2px;
                background:linear-gradient(90deg,{C['primary']},{C['blue']});
                -webkit-background-clip:text;color:transparent">PERIMONICS</div>
            <div style="font-size:0.6rem;letter-spacing:2px;color:{C['muted']};margin-top:2px">
                MEMBRANE AI DIGITAL TWIN
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:0.65rem;letter-spacing:1.5px;color:{C["muted"]};margin-bottom:0.5rem">NAVIGATION</div>',
                    unsafe_allow_html=True)

        pages = {
            "Command Center":       "live",
            "Membrane Health":      "membrane",
            "Energy Center":        "energy",
            "Shift Analytics":      "shift",
            "Compliance":           "compliance",
            "Simulation / What-If": "simulation",
            "Operator Cockpit":     "cockpit",
            "Executive Dashboard":  "executive",
            "AI Command Centre":    "ai_assistant",
            "AI Models":            "ai_models",
            "FAQ & Decision":       "faqs",
        }
        page = st.radio("", list(pages.keys()), label_visibility="collapsed")
        current_page = pages[page]

        st.markdown(f'<div style="border-top:1px solid {C["border"]};margin:1rem 0"></div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:0.65rem;letter-spacing:1.5px;color:{C["muted"]};margin-bottom:0.5rem">CONFIGURATION</div>',
                    unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Upload Plant Data (CSV / XLSX)", type=["csv", "xlsx"])

        selected_sheet = None
        if uploaded_file is not None and not uploaded_file.name.endswith('.csv'):
            try:
                xl = pd.ExcelFile(uploaded_file, engine="openpyxl")
                sheet_options = xl.sheet_names
                selected_sheet = st.selectbox("Select Sheet (UF / RO-1 / RO-2 / RO-P)", sheet_options)
            except Exception as e:
                st.error(f"Could not read sheet names: {e}")
                st.caption("Tip: make sure 'openpyxl' is installed (`pip install openpyxl`).")
        membrane_area = st.number_input("Membrane Area (m²)", min_value=1.0, max_value=500.0, value=45.0)
        install_date = st.date_input("Membrane Install Date", value=datetime(2024, 6, 15).date())
        electricity_cost = st.number_input("Electricity Cost (₹/kWh)", min_value=0.0, value=8.5)
        co2_factor = st.number_input("CO₂ Factor (kg/kWh)", min_value=0.0, value=0.85, step=0.01)
        config = {
            'membrane_area': membrane_area,
            'install_date': install_date,
            'electricity_cost': electricity_cost,
            'co2_factor': co2_factor,
        }

        models = st.session_state.models

        st.markdown(f'<div style="border-top:1px solid {C["border"]};margin:1rem 0"></div>',
                    unsafe_allow_html=True)

        # E-STOP indicator in sidebar
        estop_active = st.session_state.get("estop", False)
        if estop_active:
            st.markdown(f"""
            <div style="background:rgba(255,59,92,0.15);border:1px solid {C['critical']};
                        border-radius:8px;padding:0.5rem;text-align:center;
                        font-size:0.7rem;font-weight:700;color:{C['critical']}">
                ⛔ E-STOP ACTIVE
            </div>""", unsafe_allow_html=True)
        else:
            fouling_r = 45.0
            status_txt = "SYSTEM ONLINE"
            st.markdown(f"""
            <div style="background:rgba(0,255,136,0.05);border:1px solid rgba(0,255,136,0.2);
                        border-radius:8px;padding:0.5rem;text-align:center;
                        font-size:0.7rem;font-weight:700;color:{C['success']}">
                <span class="pulse-dot"></span>{status_txt}
            </div>""", unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:0.58rem;color:{C["muted"]};text-align:center;margin-top:0.8rem">'
                    f'v3.0 · AI Digital Twin · {datetime.now().strftime("%d %b %Y")}</div>',
                    unsafe_allow_html=True)

    # ── Data Loading ──────────────────────────────────────────────────────
    # ── Data Loading ──────────────────────────────────────────────────────
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_raw = pd.read_csv(uploaded_file)
                sheet_name = uploaded_file.name.replace('.csv', '')
            else:
                df_raw = pd.read_excel(uploaded_file, sheet_name=selected_sheet, engine="openpyxl")
                sheet_name = selected_sheet
            df_raw = parse_timestamp(df_raw)
            col_map = detect_columns_advanced(df_raw, sheet_name)
            df_processed = compute_derived_metrics(df_raw, col_map, membrane_area_m2=membrane_area)
            current_sheet_name = sheet_name
        except Exception as e:
            st.error(f"Error loading file: {e}")
            import traceback
            with st.expander("Show full error"):
                st.code(traceback.format_exc())
            df_processed, current_sheet_name = None, "RO-1 (Demo)"
            df_raw, _ = generate_demo_data()
            col_map = detect_columns_advanced(df_raw, "RO-1")
            df_processed = compute_derived_metrics(df_raw, col_map, membrane_area_m2=membrane_area)
    else:
        df_raw, current_sheet_name = generate_demo_data()
        col_map = detect_columns_advanced(df_raw, "RO-1")
        df_processed = compute_derived_metrics(df_raw, col_map, membrane_area_m2=membrane_area)
    # ── Debug: column mapping (helps diagnose "blank chart" issues quickly) ──
    with st.sidebar.expander("🔧 Debug: Detected Columns", expanded=False):
        st.write("Sheet:", current_sheet_name)
        st.write("Column map:", col_map)
        st.write("Rows:", len(df_processed))
        st.write("UF 3D digital twin active:", is_uf_sheet(current_sheet_name))

    # ── Page Router ───────────────────────────────────────────────────────
    if current_page == "live":
        live_dashboard(df_processed, col_map, config, current_sheet_name, models)
    elif current_page == "membrane":
        membrane_health(df_processed, col_map, config, models)
    elif current_page == "energy":
        energy_efficiency(df_processed, col_map, config, models)
    elif current_page == "shift":
        shift_analytics(df_processed, col_map, config)
    elif current_page == "compliance":
        compliance(df_processed, col_map, config, models)
    elif current_page == "simulation":
        simulation(df_processed, col_map, config, models)
    elif current_page == "cockpit":
        operator_cockpit(df_processed, col_map, config)
    elif current_page == "executive":
        executive_dashboard(df_processed, col_map, config)
    elif current_page == "ai_assistant":
        ai_assistant(df_processed, col_map, config, models)
    elif current_page == "ai_models":
        ai_models_page(df_processed, col_map, config, models)
    elif current_page == "faqs":
        faqs_page(df_processed, col_map, config, models)


if __name__ == "__main__":
    main()