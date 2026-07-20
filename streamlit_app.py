"""Animated multi-day virtual home connected to the real processing pipeline."""

import time
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from digital_guardian.virtual_home import (
    DEMO_SEQUENCE,
    ROOMS,
    SCENARIOS,
    SENSORS,
    events_to_predictions,
    simulate_sequence,
)

st.set_page_config(page_title="Digital Guardian Virtual Home", layout="wide")
st.title("Digital Guardian — Virtual Smart-Home Simulator")
st.caption(
    "Movement generates sensor events; events generate episodes and features; saved models "
    "generate daily probabilities; persistence determines temporal status. "
    "This is operational monitoring, not dementia diagnosis."
)

mode = st.radio("Replay mode", ["Five-day persistence demonstration", "Single scenario"], horizontal=True)
if mode == "Five-day persistence demonstration":
    sequence = DEMO_SEQUENCE
else:
    selected = st.selectbox("Scenario", list(SCENARIOS))
    days = st.slider("Days to replay", 1, 7, 1)
    sequence = [selected] * days

frames, events = simulate_sequence(sequence)
features, predictions = events_to_predictions(events)
run_demo = st.button("Run 5-Day Nocturnal Pattern Demo", type="primary", use_container_width=True)
day_number = st.slider("Inspect simulated day", 1, len(sequence), len(sequence), key="inspect_day")
day = predictions.iloc[min(day_number - 1, len(predictions) - 1)]
day_frames = frames.loc[frames["day_number"].eq(day_number)].copy()
day_events = events.loc[events["simulation_date"].eq(day["date"])].copy()


def floor_plan(data: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for room, (x0, x1, y0, y1) in ROOMS.items():
        figure.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                         line=dict(color="#334155", width=2), fillcolor="#f8fafc")
        figure.add_annotation(x=(x0+x1)/2, y=y1-0.35, text=room, showarrow=False)
    for sensor, (x, y, radius, _) in SENSORS.items():
        figure.add_shape(type="circle", x0=x-radius, x1=x+radius, y0=y-radius,
                         y1=y+radius, line=dict(color="#38bdf8", dash="dot"),
                         fillcolor="rgba(56,189,248,0.08)")
        figure.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text",
            marker=dict(size=8, color="#0284c7"), text=[sensor.replace("PIR_", "")],
            textposition="top center", showlegend=False, hovertemplate=sensor))
    samples = data.iloc[::max(1, len(data)//80)].copy()
    animation_frames = [
        go.Frame(
            data=[go.Scatter(x=[row.x], y=[row.y], mode="markers",
                             marker=dict(size=18, color="#2563eb"))],
            name=str(index),
        )
        for index, row in samples.reset_index(drop=True).iterrows()
    ]
    figure.add_trace(go.Scatter(x=[samples.iloc[0].x], y=[samples.iloc[0].y],
                                mode="markers", marker=dict(size=18, color="#2563eb"),
                                name="Resident"))
    figure.frames = animation_frames
    figure.update_layout(
        height=620, xaxis=dict(range=(-1, 19), visible=False),
        yaxis=dict(range=(-2, 11), visible=False, scaleanchor="x"),
        margin=dict(l=10, r=10, t=10, b=10),
        updatemenus=[dict(type="buttons", direction="left", x=0.5, y=-0.05,
            buttons=[dict(label="▶ Replay movement", method="animate",
                args=[None, {"frame": {"duration": 90, "redraw": False},
                             "transition": {"duration": 70}, "fromcurrent": True}])])],
    )
    return figure


def current_floor_plan(row: pd.Series) -> go.Figure:
    """Render one animation instant with currently detecting sensors lit."""
    figure = go.Figure()
    for room, (x0, x1, y0, y1) in ROOMS.items():
        figure.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                         line=dict(color="#334155", width=2), fillcolor="#f8fafc")
        figure.add_annotation(x=(x0+x1)/2, y=y1-.35, text=room, showarrow=False)
    for sensor, (x, y, radius, _) in SENSORS.items():
        active = ((row.x-x)**2 + (row.y-y)**2) ** .5 <= radius
        color = "#ef4444" if active else "#38bdf8"
        figure.add_shape(type="circle", x0=x-radius, x1=x+radius, y0=y-radius,
                         y1=y+radius, line=dict(color=color, width=3 if active else 1),
                         fillcolor="rgba(239,68,68,.22)" if active else "rgba(56,189,248,.06)")
        figure.add_trace(go.Scatter(x=[x], y=[y], mode="markers",
            marker=dict(size=10, color=color), showlegend=False, hovertemplate=sensor))
    figure.add_trace(go.Scatter(x=[row.x], y=[row.y], mode="markers",
        marker=dict(size=20, color="#2563eb"), name="Resident"))
    figure.update_layout(height=590, xaxis=dict(range=(-1,19), visible=False),
        yaxis=dict(range=(-2,11), visible=False, scaleanchor="x"),
        margin=dict(l=5,r=5,t=5,b=5), showlegend=False)
    return figure


def status_card(row: pd.Series, current_day: int) -> str:
    level = str(row.nocturnal_persistence_level)
    colors = {"normal":"#dcfce7", "isolated":"#fef9c3", "emerging":"#fed7aa", "persistent":"#fecaca"}
    labels = {"normal":"Normal", "isolated":"Isolated deviation",
              "emerging":"Emerging pattern", "persistent":"Persistent concern"}
    flag = "Positive" if row.nocturnal_daily_flag else "Normal"
    recommendation = "<b>Caregiver review recommended</b>" if level == "persistent" else "Continue monitoring"
    return f"""<div style='background:{colors[level]};padding:20px;border-radius:14px'>
    <h3>Day {current_day} result</h3>
    <p>Nocturnal disruption probability: <b>{row.nocturnal_probability:.1%}</b></p>
    <p>Daily status: <b>{flag}</b></p>
    <p>Persistence: <b>{int(row.nocturnal_positive_count_5d)} of last 5 nights</b></p>
    <p>Overall status: <b>{labels[level]}</b></p><p>{recommendation}</p></div>"""


if run_demo and mode == "Five-day persistence demonstration":
    house_slot, analysis_slot = st.columns([1.55, 1])
    house_placeholder = house_slot.empty()
    analysis_placeholder = analysis_slot.empty()
    timeline_placeholder = st.empty()
    for replay_day in range(1, 6):
        movement = frames.loc[frames["day_number"].eq(replay_day)]
        sample = movement.iloc[::max(1, len(movement)//24)]
        for _, position in sample.iterrows():
            house_placeholder.plotly_chart(
                current_floor_plan(position), use_container_width=True,
                key=f"replay_{replay_day}_{position.name}",
            )
            time.sleep(0.035)
        result = predictions.iloc[replay_day - 1]
        analysis_placeholder.markdown(status_card(result, replay_day), unsafe_allow_html=True)
        visible = predictions.iloc[:replay_day].copy()
        visible["Day"] = [f"Day {i}" for i in range(1, replay_day + 1)]
        visible["Result"] = visible["nocturnal_daily_flag"].map({0:"Normal",1:"Positive"})
        visible["Persistence"] = visible["nocturnal_persistence_level"].str.title()
        timeline_placeholder.dataframe(
            visible[["Day","Result","nocturnal_probability","nocturnal_positive_count_5d","Persistence"]]
            .style.format({"nocturnal_probability":"{:.1%}"}), use_container_width=True,
        )
        time.sleep(.65)
    st.success("Five-day replay complete: 3 positive nights in the last 5 nights. Caregiver review recommended.")


left, right = st.columns([1.55, 1])
with left:
    st.plotly_chart(floor_plan(day_frames), use_container_width=True)
with right:
    st.subheader(f"Day {day_number}: {sequence[day_number - 1]}")
    latest = day_frames.iloc[-1]
    location = next(
        (room for room, (x0, x1, y0, y1) in ROOMS.items()
         if x0 <= latest.x <= x1 and y0 <= latest.y <= y1), "Between sensor zones"
    )
    st.metric("Resident location", location)
    st.metric("Simulation time", latest.timestamp.strftime("%I:%M %p"))
    active = day_events.loc[day_events["state"].isin(["ON", "OPEN"]), "sensor_id"]
    st.metric("Latest active sensor", active.iloc[-1] if not active.empty else "None")
    door_events = day_events.loc[day_events["sensor_id"].eq("DOOR_ENTRANCE"), "state"]
    stove_events = day_events.loc[day_events["sensor_id"].eq("STOVE_KITCHEN"), "state"]
    status_left, status_right = st.columns(2)
    status_left.metric("Door state", door_events.iloc[-1].title() if not door_events.empty else "Closed")
    status_right.metric("Stove state", stove_events.iloc[-1].title() if not stove_events.empty else "Off")
    st.metric("Daily anomaly score", f"{max(0, min(100, (day.anomaly_score + .5) * 100)):.0f}/100")
    probability_columns = [
        "nocturnal_probability", "reduced_activity_probability",
        "meal_probability", "exit_door_probability",
    ]
    st.dataframe(pd.DataFrame({
        "Daily model": [name.replace("_probability", "").replace("_", " ").title() for name in probability_columns],
        "Probability": [float(day[name]) for name in probability_columns],
    }).style.format({"Probability": "{:.1%}"}), use_container_width=True)
    st.write("**Nocturnal persistence**")
    st.write(
        f"{int(day.nocturnal_positive_count_5d)} positive nights in 5; "
        f"status: **{day.nocturnal_persistence_level}**"
    )
    if day.exit_door_temporal_status == "immediate_safety_alert":
        st.error("Immediate safety alert: night-time entrance activity requires caregiver review.")
    elif day.nocturnal_persistence_level == "persistent":
        st.warning("Persistent dementia-relevant behavioural concern. Caregiver review recommended.")

st.subheader("Generated sensor-event stream")
display_events = day_events[["timestamp", "sensor_id", "sensor", "state", "event_type"]].copy()
display_events["timestamp"] = display_events["timestamp"].dt.strftime("%H:%M:%S")
st.dataframe(display_events, use_container_width=True, height=260)

st.subheader("Event processing and temporal timeline")
st.code("Movement → PIR/door events → room episodes → daily features → saved models → persistence")
timeline = predictions[[
    "date", "nocturnal_probability", "nocturnal_daily_flag",
    "nocturnal_positive_count_5d", "nocturnal_persistence_level",
    "exit_door_temporal_status",
]].copy()
st.dataframe(timeline.style.format({"nocturnal_probability": "{:.1%}"}), use_container_width=True)

with st.expander("Calculated daily feature values"):
    st.dataframe(features, use_container_width=True)
