"""Dashboard tests using Streamlit's headless AppTest against a real API server.  Run: pytest -q"""
import os
import pathlib
import subprocess
import sys
import time

import pytest
import requests
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = str(ROOT / "dashboard" / "streamlit_app.py")
PORT = 8765


@pytest.fixture(scope="module")
def api():
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(PORT), "--log-level", "warning"],
                         cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{PORT}"
    for _ in range(60):
        try:
            if requests.get(url + "/health", timeout=1).ok:
                break
        except requests.RequestException:
            time.sleep(1)
    else:
        p.kill(); pytest.fail("API did not start")
    os.environ["API_URL"] = url
    yield url
    p.terminate(); p.wait(10)


def new_app():
    return AppTest.from_file(APP, default_timeout=60).run()


def texts(at):
    return " | ".join([e.value for e in at.error] + [e.value for e in at.warning] + [e.value for e in at.success])


def test_default_is_healthy(api):
    at = new_app()
    assert not at.exception
    assert "HEALTHY" in texts(at) and "No threshold alerts" in " ".join(c.value for c in at.caption)
    assert len(at.sidebar.slider) >= 5 and len(at.sidebar.button) == 5


@pytest.mark.parametrize("idx,status,mode", [(1, "CRITICAL", "HDF"), (2, "CRITICAL", "PWF"),
                                              (3, "CRITICAL", "OSF"), (4, "WARNING", "TWF")])
def test_scenarios(api, idx, status, mode):
    at = new_app()
    at.sidebar.button(key=f"preset_{idx}").click().run()
    assert not at.exception
    t = texts(at)
    assert status in t and f"**{mode}**" in t, t


def test_slider_drives_prediction(api):
    at = new_app()
    at.sidebar.slider(key="s_torque").set_value(70.0).run()      # 70 Nm x 1551 rpm -> 11.4 kW > 9 kW
    assert not at.exception and "PWF" in texts(at) and "CRITICAL" in texts(at)


def test_out_of_range_warning(api):
    at = new_app()
    at.sidebar.slider(key="s_rpm").set_value(2999.0).run()
    assert not at.exception and any("training range" in i.value for i in at.info)


def test_live_simulation_accumulates_history(api):
    at = new_app()
    at.sidebar.radio(key="mode").set_value("Live simulation").run()
    at.sidebar.toggle(key="live_on").set_value(True).run()
    assert not at.exception
    n1 = len(at.session_state["history"])
    at.run(); at.run()
    assert not at.exception and len(at.session_state["history"]) > n1 >= 1
    wear = [h["tool_wear_min"] for h in at.session_state["history"]]
    assert wear[-1] > wear[0]                                    # tool wear grows tick after tick
    at.sidebar.button(key="reset").click().run()
    assert not at.exception and len(at.session_state["history"]) == 1     # cleared, then one fresh tick
    assert at.session_state["tick"] == 1


def test_api_down_shows_error():
    os.environ["API_URL"] = "http://127.0.0.1:1"
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and any("Cannot reach the API" in e.value for e in at.error)
