"""Machine health-monitoring dashboard (Datheon Task 3).

Run (API must be running):  streamlit run dashboard/streamlit_app.py
Set the API address with the API_URL environment variable or in the sidebar.
"""
import os

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Machine Health Monitor", page_icon="⚙️", layout="wide")

DEFAULT_API = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT_S = 5
HIST_MAX = 120
# widget key -> API field
FIELDS = {"s_type": "product_type", "s_air": "air_temperature_k", "s_proc": "process_temperature_k",
          "s_rpm": "rotational_speed_rpm", "s_torque": "torque_nm", "s_wear": "tool_wear_min"}
NOISE_STD = {"s_air": 2.0, "s_proc": 1.5, "s_rpm": 180.0, "s_torque": 10.0}   # typical std in the training data
STATUS_COLOR = {"HEALTHY": "#2e9e4f", "WARNING": "#e0a100", "CRITICAL": "#d62f2f"}
STATUS_ICON = {"HEALTHY": "🟢", "WARNING": "🟠", "CRITICAL": "🔴"}

PRESETS = {
    "✅ Healthy": dict(s_type="L", s_air=298.1, s_proc=308.6, s_rpm=1551.0, s_torque=42.8, s_wear=50.0),
    "🔥 Heat dissipation": dict(s_type="L", s_air=301.5, s_proc=309.8, s_rpm=1300.0, s_torque=45.0, s_wear=80.0),
    "⚡ Power overload": dict(s_type="L", s_air=298.0, s_proc=308.5, s_rpm=1300.0, s_torque=70.0, s_wear=60.0),
    "🔩 Overstrain": dict(s_type="L", s_air=298.0, s_proc=308.5, s_rpm=1200.0, s_torque=62.0, s_wear=185.0),
    "🪛 Worn tool": dict(s_type="L", s_air=298.0, s_proc=308.5, s_rpm=1500.0, s_torque=40.0, s_wear=225.0),
}

# ---------------------------------------------------------------- state
for k, v in PRESETS["✅ Healthy"].items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("history", [])
st.session_state.setdefault("tick", 0)
st.session_state.setdefault("last", None)


def reset_history():
    st.session_state.history, st.session_state.tick, st.session_state.last = [], 0, None


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v
    reset_history()


# ---------------------------------------------------------------- API
def check_health(api_url):
    try:
        r = requests.get(f"{api_url.rstrip('/')}/health", timeout=TIMEOUT_S)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def call_predict(api_url, reading):
    r = requests.post(f"{api_url.rstrip('/')}/predict", json=reading, timeout=TIMEOUT_S)
    if r.status_code == 422:
        msgs = [f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in r.json()["detail"]]
        raise ValueError("Invalid sensor values - " + "; ".join(msgs))
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- UI pieces
def gauge(resp):
    red_top = 100 * (1 - resp["threshold"])
    yellow_top = 100 * (1 - resp["warning_threshold"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=resp["health_score"], number={"suffix": " / 100"},
        title={"text": "Machine health score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": STATUS_COLOR[resp["status"]]},
               "steps": [{"range": [0, red_top], "color": "#f6c9c9"},
                         {"range": [red_top, yellow_top], "color": "#fbe6b5"},
                         {"range": [yellow_top, 100], "color": "#d3ecd6"}],
               "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.8, "value": red_top}}))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def render(resp, reading):
    status = resp["status"]
    left, right = st.columns([1, 1.15])
    with left:
        st.plotly_chart(gauge(resp), width="stretch")
        st.caption(f"Black marker = alert threshold (failure probability >= {resp['threshold']:.2f}). "
                   f"Orange zone = warning (>= {resp['warning_threshold']:.2f}).")
    with right:
        banner = f"{STATUS_ICON[status]} **{status}** - failure probability {resp['failure_probability']:.1%}"
        {"HEALTHY": st.success, "WARNING": st.warning, "CRITICAL": st.error}[status](banner)
        d = resp["derived"]
        c = st.columns(4)
        c[0].metric("Failure probability", f"{resp['failure_probability']:.1%}")
        c[1].metric("Power", f"{d['power_w'] / 1000:.2f} kW")
        c[2].metric("Temp. gap", f"{d['temp_diff_k']:.1f} K")
        c[3].metric("Wear x torque", f"{d['wear_x_torque']:.0f}")
        st.markdown("**Threshold alerts**")
        if resp["alerts"]:
            for a in resp["alerts"]:
                (st.error if a["severity"] == "critical" else st.warning)(f"**{a['mode']}** - {a['message']}")
        else:
            st.caption("No threshold alerts.")
        for w in resp["warnings"]:
            st.info(w)
    c = st.columns(5)
    c[0].metric("Air temp", f"{reading['air_temperature_k']:.1f} K")
    c[1].metric("Process temp", f"{reading['process_temperature_k']:.1f} K")
    c[2].metric("Speed", f"{reading['rotational_speed_rpm']:.0f} rpm")
    c[3].metric("Torque", f"{reading['torque_nm']:.1f} Nm")
    c[4].metric("Tool wear", f"{reading['tool_wear_min']:.0f} min")


def base_reading():
    s = st.session_state
    return {api: (s[k] if k == "s_type" else float(s[k])) for k, api in FIELDS.items()}


def simulate(api_url):
    """One tick of the live simulation: slider values + Gaussian noise + steady tool-wear growth."""
    s, rng = st.session_state, np.random.default_rng()
    r = base_reading()
    scale = s.noise / 100 * 0.5
    for key, std in NOISE_STD.items():
        r[FIELDS[key]] += rng.normal(0, std * scale)
    r["rotational_speed_rpm"] = max(r["rotational_speed_rpm"], 1.0)
    r["torque_nm"] = max(r["torque_nm"], 0.0)
    r["tool_wear_min"] = min(r["tool_wear_min"] + s.tick * s.wear_rate, 1000.0)
    return r


def live_panel():
    s, api_url = st.session_state, st.session_state.api_url
    try:
        if s.live_on:
            s.tick += 1
            reading = simulate(api_url)
            resp = call_predict(api_url, reading)
            s.last = (reading, resp)
            s.history.append({"tick": s.tick, "health_score": resp["health_score"],
                              "failure_probability": resp["failure_probability"], "status": resp["status"],
                              **{k: reading[k] for k in FIELDS.values() if k != "product_type"}})
            s.history = s.history[-HIST_MAX:]
        elif s.last is None:
            reading = base_reading()
            s.last = (reading, call_predict(api_url, reading))
    except (ValueError, requests.RequestException) as e:
        st.error(f"Prediction failed: {e}")
        return
    reading, resp = s.last
    render(resp, reading)
    if s.history:
        import pandas as pd
        h = pd.DataFrame(s.history).set_index("tick")
        t1, t2 = st.tabs(["Health score over time", "Sensor trends"])
        t1.line_chart(h[["health_score"]], y_label="health score", x_label="tick")
        t2.line_chart(h[["rotational_speed_rpm", "torque_nm", "tool_wear_min"]], x_label="tick")
        if (h["status"] == "CRITICAL").any():
            st.caption(f"Critical readings in the last {len(h)} ticks: {(h['status'] == 'CRITICAL').sum()}")


# ---------------------------------------------------------------- page
st.title("⚙️ Machine Health Monitor")
st.caption("Failure detection for rotating equipment. The model detects *current* failure conditions; "
           "it does not forecast failures 48 h ahead.")

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("API URL", DEFAULT_API, key="api_url")
    health = check_health(api_url)
    if health is None:
        st.error("API not reachable")
    else:
        st.success(f"API online - {health['model_name']}")
    st.header("Mode")
    mode = st.radio("Mode", ["Manual", "Live simulation"], key="mode", label_visibility="collapsed")
    st.header("Scenarios")
    for i, name in enumerate(PRESETS):
        st.button(name, key=f"preset_{i}", on_click=apply_preset, args=(name,), width="stretch")
    st.header("Sensor values")
    st.selectbox("Product type", ["L", "M", "H"], key="s_type")
    st.slider("Air temperature [K]", 294.0, 306.0, step=0.1, key="s_air")
    st.slider("Process temperature [K]", 304.0, 316.0, step=0.1, key="s_proc")
    st.slider("Rotational speed [rpm]", 1000.0, 3000.0, step=1.0, key="s_rpm")
    st.slider("Torque [Nm]", 0.0, 80.0, step=0.1, key="s_torque")
    st.slider("Tool wear [min]", 0.0, 300.0, step=1.0, key="s_wear")
    if mode == "Live simulation":
        st.header("Live simulation")
        st.toggle("Run live simulation", key="live_on", on_change=None)
        st.slider("Sensor noise [%]", 0, 100, 30, key="noise")
        st.slider("Tool wear growth [min / tick]", 0.0, 5.0, 1.0, step=0.5, key="wear_rate")
        st.slider("Refresh every [s]", 0.5, 5.0, 1.0, step=0.5, key="interval")
        st.button("Reset history", key="reset", on_click=reset_history)

if health is None:
    st.error(f"Cannot reach the API at **{api_url}**. Start it with  `uvicorn api.main:app --port 8000`  "
             "or change the URL in the sidebar.")
    st.stop()

if mode == "Manual":
    try:
        reading = base_reading()
        render(call_predict(api_url, reading), reading)
    except (ValueError, requests.RequestException) as e:
        st.error(f"Prediction failed: {e}")
else:
    st.session_state.setdefault("live_on", False)
    running = bool(st.session_state.live_on)
    every = float(st.session_state.interval) if running else None
    st.fragment(run_every=every)(live_panel)()          # re-runs itself every `interval` seconds while running
