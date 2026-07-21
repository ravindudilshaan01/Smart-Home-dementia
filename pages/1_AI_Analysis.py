"""Dedicated AI analysis, explainability, persistence, and guidance page."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from digital_guardian.config import PERSISTENCE_CONFIGS
from digital_guardian.virtual_home import DEMO_SEQUENCE, events_to_predictions, simulate_sequence

st.set_page_config(page_title="AI Analysis · Digital Guardian", page_icon="🧠", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp { background:linear-gradient(180deg,#FAF8FF,#F2EDF9); color:#29223A; font-family:Inter,sans-serif; }
.block-container { max-width:1420px; padding-top:4.2rem; }
div[data-testid="stWidgetLabel"] p,div[data-testid="stWidgetLabel"] label,div[data-testid="stSelectbox"] label,div[data-testid="stNumberInput"] label{color:#31265C!important;font-weight:750!important;opacity:1!important}
div[data-baseweb="select"]>div{background:#FFFFFF!important;border-color:#CFC5E7!important;color:#29223A!important}
div[data-baseweb="select"] span,div[data-baseweb="select"] svg{color:#29223A!important;fill:#5B4A73!important}
div[data-testid="stNumberInput"] input{background:#FFFFFF!important;color:#29223A!important;border-color:#CFC5E7!important}
div[data-testid="stNumberInput"] button{background:#F6F2FF!important;color:#31265C!important;border-color:#CFC5E7!important}
div[data-testid="stNumberInput"] button svg{fill:#31265C!important}
#MainMenu,footer,.stDeployButton,[data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stDecoration"]{display:none!important}header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stToolbarActions"]{background:#FAF8FF!important;color:#31265C!important}button[data-testid="baseButton-headerNoPadding"]{color:#31265C!important}.topnav{display:flex;gap:.45rem;align-items:center;margin:.25rem 0 1.1rem;padding:.35rem;background:#fff;border:1px solid #DDD6F5;border-radius:13px;width:fit-content}.topnav a{color:#5F5670!important;text-decoration:none!important;font-size:.76rem;font-weight:750;padding:.5rem .78rem;border-radius:9px}.topnav a:hover{background:#F6F2FF;color:#5035AE!important}.topnav a.active{background:#EEE9FF;color:#5137B0!important}.eyebrow{color:#6D4AFF;font-size:.72rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase}
h1,h2,h3{color:#31265C!important}.sub{color:#706A7D;margin-bottom:1rem}.card{background:#fff;border:1px solid #DDD6F5;border-radius:15px;padding:1rem;margin-bottom:.7rem;color:#29223A;box-shadow:0 7px 20px rgba(72,38,129,.05)}
.label{color:#81798D;font-size:.67rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase}.value{color:#31265C;font-size:1.2rem;font-weight:800;margin:.25rem 0}.small{color:#706A7D;font-size:.74rem;line-height:1.5}.track{height:8px;background:#EEE9FF;border-radius:9px;overflow:hidden;margin:.6rem 0}.fill{height:100%;background:linear-gradient(90deg,#8B72E8,#6D4AFF)}
.features{display:grid;grid-template-columns:1fr 1fr;gap:.55rem}.feature{background:#FCFAFF;border:1px solid #E5DFF2;border-radius:11px;padding:.7rem}.deviation{color:#6D4AFF;font-size:.72rem;font-weight:800;margin-top:.25rem}.reason{background:#F6F2FF;color:#43365E;border-radius:8px;padding:.45rem .55rem;margin:.3rem 0;font-size:.74rem}.timeline{display:grid;grid-template-columns:repeat(5,1fr);gap:.6rem}.day{background:#fff;border:1px solid #DDD6F5;border-top:4px solid #B8B1C9;border-radius:12px;padding:.72rem}.day.normal{border-top-color:#2E9D69}.day.isolated{border-top-color:#D6A129}.day.emerging{border-top-color:#E67E22}.day.persistent{border-top-color:#D6455D}.status{font-size:.68rem;font-weight:800}.normal .status{color:#2E9D69}.isolated .status{color:#9A7100}.emerging .status{color:#C55F0B}.persistent .status{color:#D6455D}.recommend{background:#FFF4F5;border:2px solid #D6455D;color:#751B2C;border-radius:14px;padding:1rem}.recommend strong{font-size:1.03rem}.recommend p{font-size:.75rem;line-height:1.5}
div[data-testid="stPageLink"] a,div[data-testid="stPageLink"] p,div[data-testid="stPageLink"] span{color:#31265C!important;font-weight:750!important}
</style>
<nav class="topnav"><a href="/">⌂ Live Digital Twin</a><a class="active" href="/AI_Analysis">◉ AI Analysis</a><a href="/Hardware_Architecture">▣ Hardware Architecture</a></nav>
<div class="eyebrow">Digital Guardian · Page 2</div><h1>AI Analysis</h1>
<div class="sub">Feature extraction, trained-model inference, explainability, persistence and caregiver guidance.</div>
""",unsafe_allow_html=True)

SCENARIOS={
 "Normal Daily Routine":(["Normal daily routine"]*5,"nocturnal","Normal routine baseline","Logistic Regression"),
 "Nocturnal Wandering":(DEMO_SEQUENCE,"nocturnal","Nocturnal disruption","Logistic Regression"),
 "Reduced Activity":(["Normal daily routine","Reduced activity","Reduced activity","Reduced activity","Reduced activity"],"reduced_activity","Reduced activity","Extra Trees"),
 "Meal Disruption":(["Normal daily routine","Meal-routine disruption","Normal daily routine","Meal-routine disruption","Meal-routine disruption"],"meal","Meal-routine disruption","Extra Trees"),
 "Exit-Door Activity":(["Normal daily routine","Night-time entrance activity","Normal daily routine","Night-time entrance activity","Night-time entrance activity"],"exit_door","Exit-door activity","Random Forest + safety rule"),
 "Mixed Behaviour Pattern":(["Normal daily routine","One unusual night","Reduced activity","Meal-routine disruption","Night-time entrance activity"],"nocturnal","Mixed pattern overview","All four target models"),
}
FEATURES={
 "nocturnal":[("Night transitions","night_transitions","higher"),("Night active time","night_active_minutes","higher"),("Bedroom exits","night_bedroom_exits","higher"),("Sleep duration","estimated_sleep_duration","lower")],
 "reduced_activity":[("Active time","total_active_minutes","lower"),("Total transitions","total_transitions","lower"),("Unique rooms","unique_rooms","lower"),("Longest inactivity","longest_daily_inactivity","higher")],
 "meal":[("Meal sessions","meal_session_count","lower"),("Kitchen duration","kitchen_total_duration","lower"),("Missing meal windows","missing_usual_meal_window","higher"),("Meal-time variability","meal_time_variability","higher")],
 "exit_door":[("Entrance activity","entrance_activity","higher"),("Night entrance activity","night_entrance_activity","higher"),("Longest inactivity","longest_daily_inactivity","higher"),("Night transitions","night_transitions","higher")],
}
payload=json.loads(Path("artifacts/models/robust_baseline.json").read_text(encoding="utf-8"))
baseline=dict(zip(payload["feature_names"],payload["median"]))
daily_path=Path("data/processed/aruba_daily_features.parquet")
if daily_path.exists():
    source=pd.read_parquet(daily_path).sort_values("date").head(30)
    for feature in {item[1] for group in FEATURES.values() for item in group}:
        if feature in source and pd.notna(source[feature].median()): baseline.setdefault(feature,float(source[feature].median()))

st.markdown("<style>.topnav{display:none!important}</style>",unsafe_allow_html=True)
completed_run=st.session_state.get("digital_twin_last_run")
if completed_run is None:
    st.info("No completed Digital Twin simulation is available. Open Live Digital Twin, choose a scenario, and press Play. AI Analysis will appear only after the full simulation has finished.")
    st.stop()

scenario=str(completed_run["scenario"])
sequence=list(completed_run["sequence"])
target=str(completed_run["target"])
behaviour=str(completed_run["behaviour"])
model=str(completed_run["model"])
feature_table=completed_run["features"]
predictions=completed_run["predictions"]
selected_day=len(predictions)
st.markdown(f'<div class="card"><div class="label">Latest completed Live Digital Twin run</div><div class="value">{scenario}</div><div class="small">Data source · <b>{completed_run["data_source"]}</b> &nbsp;·&nbsp; Analysing final day {selected_day} of {len(predictions)}</div></div>',unsafe_allow_html=True)
row=predictions.iloc[int(selected_day)-1]; feature_row=feature_table.iloc[int(selected_day)-1]
prefix=target; probability=float(row[f"{prefix}_probability"]); flag=bool(row[f"{prefix}_daily_flag"])
level=str(row[f"{prefix}_persistence_level"]); config=PERSISTENCE_CONFIGS[target]
count=int(row[f"{prefix}_positive_count_{config.window_days}d"]); confidence=probability if flag else 1-probability
grade="Very high" if confidence>=.9 else "High" if confidence>=.75 else "Moderate" if confidence>=.6 else "Low"

summary, evidence = st.columns([1,1.35],gap="large")
with summary:
    st.markdown(f"""<div class="card"><div class="label">Daily inference</div><div class="value">{behaviour}</div><div class="small">Model · <b>{model}</b></div><div class="value">{probability:.1%} · {'Positive' if flag else 'Normal'}</div><div class="track"><div class="fill" style="width:{probability*100:.1f}%"></div></div><div class="small">Threshold {config.probability_threshold:.0%} · Confidence <b>{grade} ({confidence:.0%})</b></div></div>""",unsafe_allow_html=True)
    recommendation="Caregiver review recommended" if level=="persistent" else "Continue monitoring"
    st.markdown(f"""<div class="card"><div class="label">Pattern persistence</div><div class="value">{count} of {config.window_days} positive days</div><div class="small">Status · <b>{level.title()}</b></div></div><div class="recommend"><strong>{recommendation}</strong><p>This is an operational behavioural status for contextual review. It is not a dementia diagnosis.</p></div>""",unsafe_allow_html=True)
with evidence:
    cards=[]; reasons=[]
    for label,feature,direction in FEATURES[target]:
        value=float(feature_row.get(feature,0)) if pd.notna(feature_row.get(feature,0)) else 0.; base=float(baseline.get(feature,0)); change=(value-base)/abs(base)*100 if base else None
        unit=" min" if any(word in label.lower() for word in ["time","duration","inactivity"]) else ""
        cards.append(f'<div class="feature"><div class="label">{label}</div><div class="value">{value:.0f}{unit}</div><div class="small">Resident baseline {base:.0f}{unit}</div><div class="deviation">Deviation {change:+.0f}%</div></div>' if change is not None else f'<div class="feature"><div class="label">{label}</div><div class="value">{value:.0f}{unit}</div><div class="small">Baseline unavailable</div></div>')
        if base and ((direction=="higher" and value/base>=1.25) or (direction=="lower" and value/base<=.75)): reasons.append(f"{label}: {value:.0f} versus baseline {base:.0f}")
    st.markdown('<div class="card"><div class="label">Extracted behavioural features</div><div class="features">'+''.join(cards)+'</div></div>',unsafe_allow_html=True)
    reason_html=''.join(f'<div class="reason">✓ {reason}</div>' for reason in reasons[:3]) or '<div class="reason">No single feature crossed the explanation threshold.</div>'
    st.markdown(f'<div class="card"><div class="label">Why was this result produced?</div>{reason_html}</div>',unsafe_allow_html=True)

days=[]
for index,item in predictions.iterrows():
    status=str(item[f"{prefix}_persistence_level"]); result="Positive" if item[f"{prefix}_daily_flag"] else "Normal"
    days.append(f'<div class="day {status}"><div class="label">Day {index+1}</div><div class="value">{item[f"{prefix}_probability"]:.1%}</div><div class="small">{result}</div><div class="status">{status.title()}</div></div>')
st.markdown('<h3>Five-Day Monitoring History</h3><div class="timeline">'+''.join(days)+'</div>',unsafe_allow_html=True)
