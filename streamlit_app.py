"""Professional multi-day smart-home monitoring simulator."""

from __future__ import annotations

import html
import json
import runpy
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from digital_guardian.config import PERSISTENCE_CONFIGS
from digital_guardian.virtual_home import (
    DEMO_SEQUENCE,
    SCENARIOS,
    events_to_predictions,
    simulate_sequence,
)

st.set_page_config(
    page_title="Digital Guardian",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {
  --ink:#29223A; --muted:#706A7D; --line:#DDD6F5;
  --purple:#6D4AFF; --purple-dark:#31265C; --purple-mid:#8B72E8;
  --purple-soft:#EEE9FF; --blue:#2563EB;
}
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp {
  background:
    radial-gradient(circle at 85% 8%, rgba(139,114,232,.14), transparent 25rem),
    linear-gradient(180deg, #FAF8FF 0%, #F2EDF9 100%);
  color: var(--ink);
}
header[data-testid="stHeader"] { background:#FAF8FF !important; color:#31265C !important; }
[data-testid="stToolbar"], [data-testid="stToolbarActions"] { background:#FAF8FF !important; color:#31265C !important; }
[data-testid="stDecoration"] { display:none !important; }
[data-testid="stStatusWidget"] { color:#31265C !important; }
button[data-testid="baseButton-headerNoPadding"] { color:#31265C !important; }
.block-container { max-width: 1480px; padding: 4.2rem 2.3rem 3rem; }
#MainMenu, footer, .stDeployButton { display:none !important; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
.topnav { display:none !important; gap:.45rem; align-items:center; margin:.25rem 0 1.1rem; padding:.35rem;
  background:#FFFFFF; border:1px solid #DDD6F5; border-radius:13px; width:fit-content; }
.topnav a { color:#5F5670 !important; text-decoration:none !important; font-size:.76rem;
  font-weight:750; padding:.5rem .78rem; border-radius:9px; }
.topnav a:hover { background:#F6F2FF; color:#5035AE !important; }
.topnav a.active { background:#EEE9FF; color:#5137B0 !important; }
.hero { display:flex; justify-content:space-between; align-items:end; margin-bottom:1.2rem; }
.eyebrow { color:#6D4AFF; font-size:.76rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
.hero h1 { margin:.2rem 0 .25rem; font-size:2.15rem; color:#31265C; letter-spacing:-.04em; }
.hero p { margin:0; color:#706A7D; font-size:.92rem; }
.research-badge { background:#EEE9FF; color:#5b42bc; border:1px solid #DDD6F5;
  border-radius:999px; padding:.48rem .75rem; font-size:.76rem; font-weight:600; }
.panel { background:white; border:1px solid #e8e0f2; border-radius:18px;
  box-shadow:0 10px 32px rgba(72,38,129,.08); padding:1rem 1.15rem; }
.panel-title { display:flex; justify-content:space-between; align-items:center;
  margin-bottom:.55rem; color:#24183d; font-size:.92rem; font-weight:700; }
.live-pill { color:#6046cb; background:#EEE9FF; border-radius:999px; padding:.28rem .55rem;
  font-size:.68rem; font-weight:700; letter-spacing:.06em; }
.metric-card { background:#fff; border:1px solid #DDD6F5; border-left:3px solid #8B72E8; border-radius:14px;
  padding:.85rem .95rem; margin-bottom:.65rem; color:#29223A !important; }
.metric-label { color:#77678f; font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; font-weight:700; }
.metric-value { color:#24183d; font-size:1.05rem; font-weight:700; margin-top:.25rem; }
.metric-sub { color:#6f6582; font-size:.75rem; margin-top:.18rem; }
.status-card { border-radius:15px; padding:1rem; margin-top:.1rem; border:1px solid; }
.status-normal { background:#edf9f3; border-color:#9bd5b8; color:#105d3e !important; }
.status-isolated { background:#fff9df; border-color:#e7c85b; color:#624a00 !important; }
.status-emerging { background:#fff1e5; border-color:#eea35f; color:#793b04 !important; }
.status-persistent { background:#fff4f5; border:2px solid #D6455D; color:#751b2c !important;
  box-shadow:0 7px 18px rgba(214,69,93,.12); }
.status-card .metric-label { color:inherit !important; opacity:.82; }
.status-card h3 { margin:.18rem 0 .38rem; font-size:1.08rem; font-weight:800; color:inherit !important; }
.status-card p { margin:.15rem 0; font-size:.8rem; line-height:1.5; color:inherit !important; font-weight:500; }
.probability-track { height:7px; border-radius:999px; background:#EEE9FF; overflow:hidden; margin:.55rem 0 .15rem; }
.probability-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#8B72E8,#6D4AFF); }
.night-dots { display:flex; gap:.42rem; margin-top:.55rem; align-items:center; }
.night-dot { width:25px; height:25px; border-radius:50%; display:flex; align-items:center;
  justify-content:center; font-size:.58rem; font-weight:700; border:1px solid #DDD6F5; color:#706A7D; background:#F6F2FF; }
.night-dot.positive { background:#EEE9FF; border-color:#8B72E8; color:#5a3dc2; }
.timeline-wrap { display:grid; grid-template-columns:repeat(5,1fr); gap:.65rem; margin:.65rem 0 .3rem; }
.day-card { background:white; border:1px solid #DDD6F5; border-top:4px solid #B8B1C9;
  border-radius:13px; padding:.75rem; min-height:98px; }
.day-card.normal { border-top-color:#2E9D69; }
.day-card.isolated { border-top-color:#D6A129; }
.day-card.emerging { border-top-color:#E67E22; }
.day-card.persistent { border-top-color:#D6455D; }
.day-card.active { box-shadow:0 0 0 2px #7446c4, 0 8px 20px rgba(83,43,146,.12); }
.day-num { color:#8a94a6; font-size:.67rem; font-weight:700; text-transform:uppercase; }
.day-prob { color:#24183d; font-weight:700; margin:.35rem 0; font-size:.92rem; }
.chip { display:inline-block; border-radius:999px; padding:.25rem .48rem; font-size:.66rem; font-weight:700; }
.chip-normal { background:#e8f7ef; color:#16714c; }
.chip-isolated { background:#fff4c7; color:#7b5d00; }
.chip-emerging { background:#ffe6cf; color:#974c06; }
.chip-persistent { background:#ffe0e2; color:#a52b35; }
.flow { display:flex; align-items:center; gap:.38rem; flex-wrap:wrap; color:#6f6582; font-size:.7rem; }
.flow span { background:#f5f0fb; border:1px solid #e5d9f3; border-radius:8px; padding:.35rem .48rem; }
.flow b { color:#aeb6c3; }
.event-row { display:grid; grid-template-columns:74px 1.3fr 1fr 62px; gap:.5rem;
  border-bottom:1px solid #edf0f4; padding:.46rem .2rem; font-size:.72rem; align-items:center; }
.event-row:last-child { background:#F6F2FF; border-radius:8px; padding:.48rem .35rem; }
.event-time { color:#758095; font-variant-numeric:tabular-nums; }
.event-sensor { color:#33204f; font-weight:600; }
.event-state-on { color:#16865c; font-weight:700; }
.event-state-off { color:#8a94a6; font-weight:600; }
div.stButton > button { border:0; border-radius:11px; background:linear-gradient(135deg,#7547c5,#59309b); color:white;
  font-weight:700; min-height:42px; box-shadow:0 7px 18px rgba(83,43,146,.24); }
div.stButton > button:hover { background:linear-gradient(135deg,#6840b1,#482681); color:white; border:0; }
div[data-testid="stSelectbox"] > div > div { background:white; border-color:#ddcff0; color:#2a1c43; }
div[data-testid="stWidgetLabel"] p, div[data-testid="stWidgetLabel"] label,
div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
  color:#31265C !important; font-size:.75rem; font-weight:750 !important; opacity:1 !important;
}
div[data-baseweb="select"] > div { background:#FFFFFF !important; border-color:#CFC5E7 !important; color:#29223A !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] svg { color:#29223A !important; fill:#5B4A73 !important; }
div[data-testid="stPageLink"] a,
div[data-testid="stPageLink"] a:visited,
div[data-testid="stPageLink"] a:hover,
div[data-testid="stPageLink"] p,
div[data-testid="stPageLink"] span {
  color:#31265C !important; font-weight:750 !important; text-decoration:none !important;
}
div[data-testid="stPageLink"] { background:#FFFFFF; border:1px solid #DDD6F5;
  border-radius:10px; padding:.1rem .35rem; width:fit-content; }
div[data-testid="stAlert"] {
  background:#F2EDFF !important; border:1px solid #CFC2F1 !important;
  border-radius:12px !important; color:#31265C !important;
}
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] div,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] svg {
  color:#31265C !important; fill:#6D4AFF !important;
  opacity:1 !important;
}
div[data-testid="stAlert"] p { font-weight:600 !important; line-height:1.5 !important; }
div[data-testid="stNumberInput"] input { background:white; color:#29223A; border-color:#DDD6F5; }
.feature-grid { display:grid; grid-template-columns:1fr 1fr; gap:.55rem; }
.feature-item { border:1px solid #E5DFF2; background:#FCFAFF; border-radius:11px; padding:.65rem .72rem; }
.feature-name { color:#81798D; font-size:.65rem; text-transform:uppercase; letter-spacing:.06em; font-weight:700; }
.feature-value { color:#31265C; font-size:1.02rem; font-weight:700; margin-top:.2rem; }
.feature-base { color:#81798D; font-size:.65rem; margin-top:.15rem; }
.feature-deviation { color:#6D4AFF; font-size:.7rem; font-weight:750; margin-top:.22rem; }
.reason-list { margin:.55rem 0 0; display:grid; gap:.28rem; }
.reason-item { color:#43365e; font-size:.72rem; background:#F8F5FF; border-radius:8px; padding:.38rem .5rem; }
.confidence { display:flex; justify-content:space-between; align-items:center; margin-top:.45rem;
  padding-top:.42rem; border-top:1px solid #EEE9FF; color:#706A7D; font-size:.7rem; }
.confidence strong { color:#31265C; }
.hardware-grid { display:grid; grid-template-columns:1fr 1fr; gap:.32rem; margin-top:.5rem; }
.hardware-item { display:flex; justify-content:space-between; background:#FAF8FF; border-radius:8px;
  padding:.35rem .45rem; font-size:.66rem; color:#5f566c; }
.online { color:#2E9D69; font-weight:750; } .waiting { color:#D6A129; font-weight:750; }
.playback { display:flex; align-items:center; justify-content:center; gap:.32rem; margin:.3rem 0 .65rem; }
.play-step { border-radius:999px; border:1px solid #DDD6F5; background:white; color:#81798D;
  padding:.3rem .55rem; font-size:.65rem; font-weight:700; }
.play-step.complete { background:#EEE9FF; color:#5c43b6; border-color:#cfc2f1; }
.play-step.current { background:#6D4AFF; color:white; border-color:#6D4AFF; }
.play-arrow { color:#A79DB7; font-size:.72rem; }
.guide-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:.65rem; margin-top:.55rem; }
.guide-item { background:#FFFFFF; border:1px solid #DDD6F5; border-radius:12px; padding:.78rem; }
.guide-step { color:#6D4AFF; font-size:.65rem; font-weight:800; text-transform:uppercase; letter-spacing:.07em; }
.guide-title { color:#31265C; font-size:.82rem; font-weight:750; margin:.25rem 0; }
.guide-copy { color:#706A7D; font-size:.7rem; line-height:1.45; }
.legend { display:flex; gap:.8rem; flex-wrap:wrap; margin-top:.7rem; color:#706A7D; font-size:.68rem; }
.legend-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:.3rem; }
</style>
""",
    unsafe_allow_html=True,
)

if "dashboard_view" not in st.session_state:
    st.session_state.dashboard_view = "Live Digital Twin"


def select_dashboard_view(view_name: str) -> None:
    st.session_state.dashboard_view = view_name


st.markdown("""
<style>
div[data-testid="stHorizontalBlock"]:has(button[key^="view_"]) { justify-content:center; }
div.stButton > button[kind="secondary"] { background:#FFFFFF!important; color:#31265C!important;
  border:1px solid #CFC5E7!important; box-shadow:none!important; }
div.stButton > button[kind="secondary"] p { color:#31265C!important; font-weight:750!important; }
div.stButton > button[kind="primary"] { background:linear-gradient(135deg,#7654D8,#5C3EB7)!important;
  color:#FFFFFF!important; border:1px solid #6748C4!important; }
div.stButton > button[kind="primary"] p { color:#FFFFFF!important; font-weight:800!important; }
</style>
""", unsafe_allow_html=True)

nav_space_left, live_nav, ai_nav, hardware_nav, nav_space_right = st.columns([1.8, 1.15, 1, 1.4, 1.8], gap="small")
views = (
    (live_nav, "Live Digital Twin", "view_live"),
    (ai_nav, "AI Analysis", "view_ai"),
    (hardware_nav, "Hardware Architecture", "view_hardware"),
)
for nav_column, view_name, button_key in views:
    with nav_column:
        st.button(
            view_name,
            key=button_key,
            type="primary" if st.session_state.dashboard_view == view_name else "secondary",
            use_container_width=True,
            on_click=select_dashboard_view,
            args=(view_name,),
        )

dashboard_view = st.session_state.dashboard_view
if dashboard_view == "AI Analysis":
    st.set_page_config = lambda **_: None
    runpy.run_path("pages/1_AI_Analysis.py", run_name="digital_guardian_ai_view")
    st.markdown("<style>.topnav{display:none!important}</style>", unsafe_allow_html=True)
    st.stop()
if dashboard_view == "Hardware Architecture":
    st.set_page_config = lambda **_: None
    runpy.run_path("pages/2_Hardware_Architecture.py", run_name="digital_guardian_hardware_view")
    st.markdown("<style>.topnav{display:none!important}</style>", unsafe_allow_html=True)
    st.stop()

st.markdown(
    """
<div class="hero">
  <div>
    <div class="eyebrow">Ambient intelligence simulator</div>
    <h1>Live Digital Twin</h1>
    <p>Resident movement, ambient sensors and raw event generation in a virtual smart home.</p>
  </div>
  <div class="research-badge">● Models loaded &nbsp;·&nbsp; Operational research prototype</div>
</div>
""",
    unsafe_allow_html=True,
)
st.markdown(
    '<nav class="topnav"><a class="active" href="/">⌂ Live Digital Twin</a>'
    '<a href="/AI_Analysis">◉ AI Analysis</a>'
    '<a href="/Hardware_Architecture">▣ Hardware Architecture</a></nav>',
    unsafe_allow_html=True,
)

baseline_path = Path("artifacts/models/robust_baseline.json")
if baseline_path.exists():
    baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    RESIDENT_BASELINE = dict(zip(baseline_payload["feature_names"], baseline_payload["median"]))
else:
    RESIDENT_BASELINE = {}

SCENARIO_OPTIONS = {
    "Normal Daily Routine": {
        "sequence": ["Normal daily routine"] * 5,
        "target": "nocturnal", "behaviour": "Normal routine baseline",
        "model": "Logistic Regression",
    },
    "Nocturnal Wandering": {
        "sequence": DEMO_SEQUENCE, "target": "nocturnal",
        "behaviour": "Nocturnal disruption", "model": "Logistic Regression",
    },
    "Reduced Activity": {
        "sequence": ["Normal daily routine", "Reduced activity", "Reduced activity", "Reduced activity", "Reduced activity"],
        "target": "reduced_activity", "behaviour": "Reduced activity", "model": "Extra Trees",
    },
    "Meal Disruption": {
        "sequence": ["Normal daily routine", "Meal-routine disruption", "Normal daily routine", "Meal-routine disruption", "Meal-routine disruption"],
        "target": "meal", "behaviour": "Meal-routine disruption", "model": "Extra Trees",
    },
    "Exit-Door Activity": {
        "sequence": ["Normal daily routine", "Night-time entrance activity", "Normal daily routine", "Night-time entrance activity", "Night-time entrance activity"],
        "target": "exit_door", "behaviour": "Exit-door activity", "model": "Random Forest + safety rule",
    },
    "Mixed Behaviour Pattern": {
        "sequence": ["Normal daily routine", "One unusual night", "Reduced activity", "Meal-routine disruption", "Night-time entrance activity"],
        "target": "nocturnal", "behaviour": "Mixed pattern overview", "model": "All four target models",
    },
}
TARGET_PREFIX = {
    "nocturnal": "nocturnal", "reduced_activity": "reduced_activity",
    "meal": "meal", "exit_door": "exit_door",
}

control_source, control_scenario, control_day, control_speed, play_col, pause_col, reset_col = st.columns(
    [1.25, 2.2, .7, .75, .62, .62, .62]
)
with control_source:
    data_source = st.selectbox("Data Source", ["Digital Twin", "ESP32 Live"], index=0)
with control_scenario:
    mode = st.selectbox(
        "Simulation Scenario",
        list(SCENARIO_OPTIONS),
        index=1,
    )
scenario_config = SCENARIO_OPTIONS[mode]
sequence = scenario_config["sequence"]
target_name = scenario_config["target"]
target_prefix = TARGET_PREFIX[target_name]
probability_column = f"{target_prefix}_probability"
flag_column = f"{target_prefix}_daily_flag"
persistence_column = f"{target_prefix}_persistence_level"
window_days = PERSISTENCE_CONFIGS[target_name].window_days
count_column = f"{target_prefix}_positive_count_{window_days}d"
threshold = PERSISTENCE_CONFIGS[target_name].probability_threshold
with control_day:
    selected_day = st.number_input("Day", 1, len(sequence), len(sequence), 1)
with control_speed:
    speed = st.selectbox("Speed", ["10x", "40x", "80x", "120x"], index=2)
with play_col:
    st.write("")
    run_demo = st.button("▶ Play", use_container_width=True)
with pause_col:
    st.write("")
    pause_demo = st.button("Ⅱ Pause", use_container_width=True)
with reset_col:
    st.write("")
    reset_demo = st.button("↺ Reset", use_container_width=True)

frames, events = simulate_sequence(sequence)
features, predictions = events_to_predictions(events)
if reset_demo:
    selected_day = 1
    st.session_state.pop("digital_twin_last_run", None)
if pause_demo:
    run_demo = False
frame_delay = {"10x": .22, "40x": .09, "80x": .055, "120x": .032}[speed]
if data_source == "ESP32 Live":
    st.info("ESP32 Live connector is ready as an interface boundary but no physical gateway is connected. Digital-twin events remain visible as a preview.")

DISPLAY_ROOMS = {
    "Bedroom": (0.3, 4.4, 5.0, 9.4, "#F3EEFF"),
    "Bathroom": (4.4, 7.0, 6.5, 9.4, "#F8F5FF"),
    "Hallway": (7.0, 10.7, 5.0, 9.4, "#F1ECFA"),
    "Living room": (0.3, 6.1, 0.4, 5.0, "#F7F3FF"),
    "Kitchen": (6.1, 10.7, 0.4, 5.0, "#EEE8FF"),
    "Entrance": (4.4, 6.1, -1.25, 0.4, "#FAF8FF"),
}
SENSOR_POINTS = {
    "PIR_BEDROOM": (1.0, 8.55, "Bedroom"),
    "PIR_BATHROOM": (5.0, 8.55, "Bathroom"),
    "PIR_HALL": (7.65, 8.55, "Hallway"),
    "PIR_LIVING": (1.0, 4.15, "Living room"),
    "PIR_KITCHEN": (6.8, 4.15, "Kitchen"),
    "DOOR_ENTRANCE": (5.25, -0.55, "Entrance"),
}


def backend_room(x: float, y: float) -> str:
    if y < 0:
        return "Entrance"
    if x < 4 and y >= 5:
        return "Bedroom"
    if 4 <= x < 7 and y >= 5:
        return "Bathroom"
    if 7 <= x <= 10 and y >= 5:
        return "Hallway"
    if x < 5 and y < 5:
        return "Living room"
    if 5 <= x <= 10 and y < 5:
        return "Kitchen"
    if x > 10 and y >= 5:
        return "Hallway"
    return "Kitchen" if x > 12 else "Living room"


def display_position(row: pd.Series) -> tuple[float, float, str]:
    room = backend_room(float(row.x), float(row.y))
    x, y = float(row.x), float(row.y)
    if room == "Hallway" and x > 10:
        x = 7.7 + ((x - 10) % 2.3)
        y = 6.0 + ((y - 5) % 2.2)
    elif room == "Living room" and x > 10:
        x = 3.4 + ((x - 10) % 1.7)
        y = 1.5 + (y % 1.7)
    elif room == "Kitchen" and x > 10:
        x = 7.3 + ((x - 10) % 2.2)
        y = 1.5 + (y % 1.7)
    return x, y, room


def floor_plan(position: pd.Series, active_sensor: str | None) -> go.Figure:
    x, y, occupied_room = display_position(position)
    fig = go.Figure()
    for room, (x0, x1, y0, y1, color) in DISPLAY_ROOMS.items():
        fill = "#E8DFFF" if room == occupied_room else color
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
            line=dict(color="#8B5CF6" if room == occupied_room else "#5A516B",
                      width=3.5 if room == occupied_room else 2.6),
            fillcolor=fill, layer="below",
        )
        fig.add_annotation(
            x=x0 + .25, y=y1 - .28, text=f"<b>{room}</b>", showarrow=False,
            xanchor="left", font=dict(size=13, color="#3b2855"),
        )
    # Door openings make the geometry read as a house rather than a grid.
    for x0, x1, y0, y1 in [
        (2.0, 2.7, 4.94, 5.06), (5.1, 5.8, 6.44, 6.56),
        (7.9, 8.6, 4.94, 5.06), (5.0, 5.6, .34, .46),
    ]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                      line=dict(width=0), fillcolor="#ffffff")
    # Minimal furniture gives the plan a recognisable residential character.
    furniture = [
        ("rect", .75, 3.35, 6.0, 8.25, "#ebe2f5"),   # bed
        ("rect", 1.0, 3.8, 1.0, 1.65, "#eee7f6"),   # sofa
        ("rect", 6.65, 10.15, .85, 1.35, "#e6dcf2"), # kitchen counter
        ("rect", 4.85, 6.35, 7.05, 8.1, "#ebe4f4"), # bath
    ]
    for _, x0, x1, y0, y1, color in furniture:
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
            line=dict(color="#cbb9df", width=1.2), fillcolor=color, layer="below",
        )
    fig.add_annotation(x=2.05, y=7.15, text="BED", showarrow=False,
                       font=dict(size=9, color="#8b75a4"))
    fig.add_annotation(x=2.4, y=1.32, text="SOFA", showarrow=False,
                       font=dict(size=9, color="#8b75a4"))
    fig.add_annotation(x=8.4, y=1.1, text="COUNTER", showarrow=False,
                       font=dict(size=9, color="#8b75a4"))
    for sensor_id, (sx, sy, room) in SENSOR_POINTS.items():
        active = sensor_id == active_sensor
        if active:
            fig.add_shape(
                type="circle", x0=sx-.28, x1=sx+.28, y0=sy-.28, y1=sy+.28,
                line=dict(width=0), fillcolor="rgba(139,92,246,.20)",
            )
        symbol = "diamond" if "DOOR" in sensor_id else "circle"
        fig.add_trace(go.Scatter(
            x=[sx], y=[sy], mode="markers",
            marker=dict(
                size=10 if active else 7, symbol=symbol,
                color="#8B5CF6" if active else "#B8B1C9",
                line=dict(color="white", width=1.5),
            ),
            hovertemplate=f"{sensor_id}<br>{room}<extra></extra>",
            showlegend=False,
        ))
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode="markers+text",
        marker=dict(size=17, color="#1778f2", line=dict(color="white", width=3)),
        text=["Resident"], textposition="bottom center",
        textfont=dict(size=10, color="#1764c0"), showlegend=False,
        hovertemplate=f"Resident · {occupied_room}<extra></extra>",
    ))
    fig.update_layout(
        height=620, paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(range=(-.2, 11.2), visible=False, fixedrange=True),
        yaxis=dict(range=(-1.65, 9.8), visible=False, scaleanchor="x", fixedrange=True),
        margin=dict(l=4, r=4, t=4, b=4), showlegend=False,
    )
    return fig


STATUS_LABELS = {
    "normal": "Normal routine",
    "isolated": "Isolated deviation",
    "emerging": "Emerging pattern",
    "persistent": "Persistent concern",
}

FEATURES_BY_TARGET = {
    "nocturnal": [
        ("Night transitions", "night_transitions", "higher"),
        ("Night active time", "night_active_minutes", "higher"),
        ("Bedroom exits", "night_bedroom_exits", "higher"),
        ("Sleep duration", "estimated_sleep_duration", "lower"),
    ],
    "reduced_activity": [
        ("Active time", "total_active_minutes", "lower"),
        ("Total transitions", "total_transitions", "lower"),
        ("Unique rooms", "unique_rooms", "lower"),
        ("Longest inactivity", "longest_daily_inactivity", "higher"),
    ],
    "meal": [
        ("Meal sessions", "meal_session_count", "lower"),
        ("Kitchen duration", "kitchen_total_duration", "lower"),
        ("Missing meal windows", "missing_usual_meal_window", "higher"),
        ("Meal-time variability", "meal_time_variability", "higher"),
    ],
    "exit_door": [
        ("Entrance activity", "entrance_activity", "higher"),
        ("Night entrance activity", "night_entrance_activity", "higher"),
        ("Longest inactivity", "longest_daily_inactivity", "higher"),
        ("Night transitions", "night_transitions", "higher"),
    ],
}

daily_baseline_path = Path("data/processed/aruba_daily_features.parquet")
if daily_baseline_path.exists():
    baseline_daily = pd.read_parquet(daily_baseline_path).sort_values("date").head(30)
    for feature in {item[1] for group in FEATURES_BY_TARGET.values() for item in group}:
        if feature in baseline_daily:
            median = baseline_daily[feature].median()
            if pd.notna(median):
                RESIDENT_BASELINE.setdefault(feature, float(median))


def safe_value(row: pd.Series, feature: str) -> float:
    value = row.get(feature, 0)
    return float(value) if pd.notna(value) else 0.0


def deviation_percent(value: float, baseline: float) -> float | None:
    return (value - baseline) / abs(baseline) * 100 if baseline else None


def explanation_reasons(feature_row: pd.Series) -> list[str]:
    reasons = []
    for label, feature, direction in FEATURES_BY_TARGET[target_name]:
        value = safe_value(feature_row, feature)
        baseline = float(RESIDENT_BASELINE.get(feature, 0))
        if not baseline:
            continue
        ratio = value / baseline
        if direction == "higher" and ratio >= 1.25:
            reasons.append(f"Increased {label.lower()} ({value:.0f} vs baseline {baseline:.0f})")
        elif direction == "lower" and ratio <= .75:
            reasons.append(f"Reduced {label.lower()} ({value:.0f} vs baseline {baseline:.0f})")
    return reasons[:3]


def active_sensor_at(day_events: pd.DataFrame, timestamp: pd.Timestamp) -> str | None:
    upto = day_events.loc[day_events["timestamp"].le(timestamp)]
    if upto.empty:
        return None
    states: dict[str, str] = {}
    for event in upto.itertuples():
        states[event.sensor_id] = event.state
    aliases = {
        "PIR_STUDY": "PIR_HALL", "PIR_LAUNDRY": "PIR_HALL",
        "PIR_DINING": "PIR_LIVING", "PIR_UTILITY": "PIR_KITCHEN",
        "PIR_OFFICE": "PIR_KITCHEN", "PIR_ENTRANCE": "DOOR_ENTRANCE",
    }
    active = [aliases.get(sensor, sensor) for sensor, state in states.items() if state in {"ON", "OPEN"}]
    return active[-1] if active else None


def analysis_html(
    day: pd.Series, day_number: int, scenario: str, position: pd.Series,
    sensor: str | None, feature_row: pd.Series,
) -> str:
    _, _, room = display_position(position)
    source_state = "Simulated sensor network" if data_source == "Digital Twin" else "ESP32 connector awaiting gateway"
    sensor_state = sensor or "No sensor currently active"
    return f"""
<div class="panel-title"><span>Live session</span><span class="live-pill">● LIVE</span></div>
<div class="metric-card"><div class="metric-label">Current context</div>
  <div class="metric-value">Day {day_number} of {len(sequence)}</div>
  <div class="metric-sub">{html.escape(scenario_config['behaviour'])}</div></div>
<div class="metric-card"><div class="metric-label">Resident</div>
  <div class="metric-value">{room}</div><div class="metric-sub">Simulation time · {position.timestamp.strftime('%I:%M %p')}</div></div>
<div class="metric-card"><div class="metric-label">Active sensor</div>
  <div class="metric-value">{html.escape(sensor_state)}</div><div class="metric-sub">Purple glow indicates a triggered device</div></div>
<div class="metric-card"><div class="metric-label">Data source</div>
  <div class="metric-value">{html.escape(data_source)}</div><div class="metric-sub">{html.escape(source_state)}</div></div>
<div class="metric-card"><div class="metric-label">Event pipeline</div>
  <div class="flow"><span>Movement</span><b>→</b><span>PIR / door events</span><b>→</b><span>Event stream</span></div></div>
"""
    # The full model analysis is intentionally rendered on Page 2.
    level = str(day[persistence_column])
    positive = bool(day[flag_column])
    probability = float(day[probability_column])
    count = int(day[count_column])
    recommendation = (
        f"{count} unusual days occurred within the {window_days}-day window. This is a repeated "
        "behavioural deviation, so caregiver review is recommended. It is not a dementia diagnosis."
        if level == "persistent"
        else "Continue monitoring. No persistent concern is established."
    )
    night_dots = "".join(
        f'<span class="night-dot {"positive" if index < count else ""}">D{index+1}</span>'
        for index in range(5)
    )
    mixed_detail = ""
    if mode == "Mixed Behaviour Pattern":
        mixed_detail = (
            f"<div class='metric-sub'>Nocturnal {day.nocturnal_probability:.0%} · "
            f"Reduced {day.reduced_activity_probability:.0%} · Meal {day.meal_probability:.0%} · "
            f"Exit {day.exit_door_probability:.0%}</div>"
        )
    confidence = probability if positive else 1 - probability
    confidence_label = "Very high" if confidence >= .90 else "High" if confidence >= .75 else "Moderate" if confidence >= .60 else "Low"
    reasons = explanation_reasons(feature_row)
    reasons_html = "".join(f'<div class="reason-item">✓ {html.escape(reason)}</div>' for reason in reasons)
    if not reasons:
        reasons_html = '<div class="reason-item">No single feature exceeded the baseline explanation threshold.</div>'
    hardware_state = "online" if data_source == "Digital Twin" else "waiting"
    hardware_word = "Simulated" if data_source == "Digital Twin" else "Awaiting"
    hardware_symbol = "✓" if data_source == "Digital Twin" else "◌"
    hardware_html = "".join(
        f'<div class="hardware-item"><span>{device}</span><span class="{hardware_state}">{hardware_symbol} {hardware_word}</span></div>'
        for device in ["Bedroom PIR", "Hall PIR", "Kitchen PIR", "Door sensor", "ESP32 gateway"]
    )
    return f"""
<div class="panel-title"><span>Behaviour analysis</span><span class="live-pill">● LIVE</span></div>
<div class="metric-card">
  <div class="metric-label">⌖ Current context</div>
  <div class="metric-value">Day {day_number} · {html.escape(scenario_config['behaviour'])}</div>
  <div class="metric-sub">{position.timestamp.strftime('%I:%M %p')} · {room} · {html.escape(sensor or 'No active sensor')}</div>
</div>
<div class="metric-card">
  <div class="metric-label">◒ Daily inference</div>
  <div class="metric-sub">Behaviour</div><div class="metric-value">{scenario_config['behaviour']}</div>
  <div class="metric-sub">Model · <b>{scenario_config['model']}</b></div>
  {mixed_detail}
  <div class="metric-value">{probability:.1%} &nbsp; {'Positive' if positive else 'Normal'}</div>
  <div class="probability-track"><div class="probability-fill" style="width:{probability*100:.1f}%"></div></div>
  <div class="metric-sub">Threshold: {threshold:.0%}</div>
  <div class="confidence"><span>Prediction confidence</span><strong>{confidence_label} · {confidence:.0%}</strong></div>
  <div class="metric-sub" style="margin-top:.5rem"><b>Why was this result produced?</b></div>
  <div class="reason-list">{reasons_html}</div>
</div>
<div class="metric-card">
  <div class="metric-label">◌ Multi-day pattern</div>
  <div class="metric-value">{count} of {window_days} positive days</div>
  <div class="metric-sub">{STATUS_LABELS[level]}</div>
  <div class="night-dots">{night_dots}</div>
</div>
<div class="status-card status-{level}">
  <div class="metric-label">Recommended action</div>
  <h3>{'⚠ ' if level == 'persistent' else ''}{'Caregiver review recommended' if level == 'persistent' else STATUS_LABELS[level]}</h3>
  <p>{recommendation}</p>
</div>
<div class="metric-card" style="margin-top:.65rem">
  <div class="metric-label">Hardware layer · {html.escape(data_source)}</div>
  <div class="hardware-grid">{hardware_html}</div>
</div>
"""


def timeline_html(upto_day: int) -> str:
    cards = []
    for index, row in predictions.iloc[:upto_day].iterrows():
        level = str(row[persistence_column])
        result = "Positive" if row[flag_column] else "Normal"
        cards.append(
            f"""<div class="day-card {level} {'active' if index == upto_day-1 else ''}">
              <div class="day-num">Day {index+1}</div>
              <div class="day-prob">{row[probability_column]:.1%} · {result}</div>
              <span class="chip chip-{level}">{STATUS_LABELS[level]}</span>
            </div>"""
        )
    cards.extend(
        '<div class="day-card"><div class="day-num">Upcoming</div><div class="metric-sub">Waiting for replay</div></div>'
        for _ in range(5 - len(cards))
    )
    return '<div class="timeline-wrap">' + "".join(cards) + "</div>"


def event_log_html(day_events: pd.DataFrame, timestamp: pd.Timestamp, limit: int = 8) -> str:
    visible = day_events.loc[day_events["timestamp"].le(timestamp)].tail(limit)
    if visible.empty:
        return '<div class="metric-sub">Waiting for the first sensor event…</div>'
    rows = []
    for event in visible.itertuples():
        safe_sensor = html.escape(str(event.sensor_id))
        state_class = "event-state-on" if event.state in {"ON", "OPEN"} else "event-state-off"
        rows.append(
            f"""<div class="event-row">
              <span class="event-time">{event.timestamp.strftime('%H:%M:%S')}</span>
              <span class="event-sensor">{safe_sensor}</span>
              <span>{html.escape(str(event.sensor))}</span>
              <span class="{state_class}">{event.state}</span>
            </div>"""
        )
    return "".join(rows)


house_col, analysis_col = st.columns([1.85, 1], gap="large")
with house_col:
    st.markdown('<div class="panel-title"><span>Digital home</span><span class="live-pill">● SENSOR FEED</span></div>', unsafe_allow_html=True)
    house_slot = st.empty()
with analysis_col:
    analysis_slot = st.empty()

st.markdown('<div class="panel-title" style="margin-top:1rem"><span>Live sensor event stream</span><span class="metric-sub">Raw evidence generated by resident movement</span></div>', unsafe_allow_html=True)
event_slot = st.empty()


def render_day(day_number: int, animate: bool) -> None:
    day_result = predictions.iloc[day_number - 1]
    feature_row = features.iloc[day_number - 1]
    movement = frames.loc[frames["day_number"].eq(day_number)]
    day_events = events.loc[events["simulation_date"].eq(day_result.date)]
    sample = movement.iloc[::max(1, len(movement) // (18 if animate else 1))]
    if not animate:
        sample = movement.tail(1)
    for _, position in sample.iterrows():
        sensor = active_sensor_at(day_events, position.timestamp)
        house_slot.plotly_chart(
            floor_plan(position, sensor),
            use_container_width=True,
            key=f"home_{day_number}_{position.name}_{time.time_ns()}",
        )
        analysis_slot.markdown(
            analysis_html(day_result, day_number, sequence[day_number - 1], position, sensor, feature_row),
            unsafe_allow_html=True,
        )
        event_slot.markdown(event_log_html(day_events, position.timestamp), unsafe_allow_html=True)
        if animate:
            time.sleep(frame_delay)


if run_demo:
    for day_number in range(1, len(sequence) + 1):
        render_day(day_number, animate=True)
        time.sleep(.45)
    st.session_state.digital_twin_last_run = {
        "scenario": mode,
        "data_source": data_source,
        "sequence": list(sequence),
        "target": target_name,
        "behaviour": scenario_config["behaviour"],
        "model": scenario_config["model"],
        "features": features.copy(),
        "predictions": predictions.copy(),
    }
else:
    render_day(int(selected_day), animate=False)

st.markdown(
    '<div style="margin-top:1.3rem;color:#7b8798;font-size:.7rem;text-align:center">'
    'Digital Guardian detects personalised behavioural deviations and safety-related patterns associated '
    'with dementia care using ambient smart-home sensor data. It does not diagnose dementia.</div>',
    unsafe_allow_html=True,
)
