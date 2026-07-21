"""Hardware architecture and future deployment page."""

import streamlit as st

st.set_page_config(page_title="Hardware Architecture · Digital Guardian", page_icon="🧩", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp{background:linear-gradient(180deg,#FAF8FF,#F2EDF9);color:#29223A;font-family:Inter,sans-serif}.block-container{max-width:1250px;padding-top:1.8rem}#MainMenu,footer,.stDeployButton,[data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stDecoration"]{display:none!important}header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stToolbarActions"]{background:#FAF8FF!important;color:#31265C!important}button[data-testid="baseButton-headerNoPadding"]{color:#31265C!important}.topnav{display:flex;gap:.45rem;align-items:center;margin:.25rem 0 1.1rem;padding:.35rem;background:#fff;border:1px solid #DDD6F5;border-radius:13px;width:fit-content}.topnav a{color:#5F5670!important;text-decoration:none!important;font-size:.76rem;font-weight:750;padding:.5rem .78rem;border-radius:9px}.topnav a:hover{background:#F6F2FF;color:#5035AE!important}.topnav a.active{background:#EEE9FF;color:#5137B0!important}.eyebrow{color:#6D4AFF;font-size:.72rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase}h1,h2,h3{color:#31265C!important}.sub{color:#706A7D;margin-bottom:1rem}.architecture{display:flex;flex-direction:column;align-items:center}.node{width:min(720px,92%);background:#fff;border:1px solid #DDD6F5;border-left:5px solid #8B72E8;border-radius:14px;padding:.78rem 1rem;color:#29223A;box-shadow:0 7px 20px rgba(72,38,129,.05)}.title{color:#31265C;font-weight:800}.copy{color:#706A7D;font-size:.74rem;margin-top:.2rem}.arrow{color:#8B72E8;font-size:1.25rem;line-height:1.35;font-weight:800}.transport{background:#EEE9FF;color:#6046CB;border-radius:999px;padding:.3rem .7rem;font-size:.68rem;font-weight:800}.status{background:#fff;border:1px solid #DDD6F5;border-radius:14px;padding:.9rem;color:#29223A}.device{display:flex;justify-content:space-between;border-bottom:1px solid #EEE9FF;padding:.48rem .15rem;font-size:.74rem}.simulated{color:#2E9D69;font-weight:800}.waiting{color:#B27A00;font-weight:800}.note{background:#F6F2FF;border:1px solid #DDD6F5;border-radius:12px;padding:.8rem;color:#5E556B;font-size:.73rem;line-height:1.5}div[data-testid="stRadio"] label,div[data-testid="stRadio"] p{color:#31265C!important}
</style><nav class="topnav"><a href="/">⌂ Live Digital Twin</a><a href="/AI_Analysis">◉ AI Analysis</a><a class="active" href="/Hardware_Architecture">▣ Hardware Architecture</a></nav><div class="eyebrow">Digital Guardian · Page 3</div><h1>Hardware Architecture</h1><div class="sub">Physical sensor design, gateway communication and the modular simulator-to-hardware transition.</div>
""",unsafe_allow_html=True)

mode=st.radio("Deployment Mode",["Digital Twin","ESP32 Live"],horizontal=True)
status_word="✓ Simulated" if mode=="Digital Twin" else "◌ Awaiting hardware"
status_class="simulated" if mode=="Digital Twin" else "waiting"
diagram,status=st.columns([1.7,1],gap="large")
with diagram:
 st.markdown("""<div class="architecture">
 <div class="node"><div class="title">👤 Resident</div><div class="copy">Natural movement within the monitored home.</div></div><div class="arrow">↓</div>
 <div class="node"><div class="title">◉ PIR and door sensors</div><div class="copy">Bedroom PIR · Hall PIR · Kitchen PIR · Entrance contact sensor</div></div><div class="arrow">↓</div>
 <div class="node"><div class="title">▣ ESP32 gateway</div><div class="copy">Local acquisition, timestamping and device-state packaging.</div></div><div class="transport">Wi-Fi · MQTT or HTTPS</div><div class="arrow">↓</div>
 <div class="node"><div class="title">☁ Backend event service</div><div class="copy">Validation, event storage and resident-specific stream routing.</div></div><div class="arrow">↓</div>
 <div class="node"><div class="title">◇ Feature and AI services</div><div class="copy">Episodes → behavioural features → trained models → persistence engine</div></div><div class="arrow">↓</div>
 <div class="node"><div class="title">▤ Dashboard and caregiver</div><div class="copy">Cautious behavioural status and human contextual review.</div></div></div>""",unsafe_allow_html=True)
with status:
 devices=["Bedroom PIR","Hall PIR","Kitchen PIR","Door sensor","ESP32 gateway","MQTT / HTTP channel"]
 rows=''.join(f'<div class="device"><span>{device}</span><span class="{status_class}">{status_word}</span></div>' for device in devices)
 st.markdown(f'<div class="status"><div class="title">Hardware layer · {mode}</div>{rows}</div>',unsafe_allow_html=True)
 st.markdown("""<div class="note"><b>Future deployment:</b> Digital Twin and ESP32 Live share the same downstream event schema. Replacing virtual events with gateway events does not require changing feature extraction, models, persistence logic or dashboard components.<br><br><b>Current evidence boundary:</b> ESP32/MQTT represents the intended hardware architecture. Physical hardware reliability has not yet been validated.</div>""",unsafe_allow_html=True)
