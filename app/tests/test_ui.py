"""Tests of the interface on a hand-made run (no downloaded data and no browser needed).

Every panel in ui/panels is rendered for every window, so a new panel is tested as soon as it is added.
usage (from the app/ folder):  pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.diagram import pipeline_svg  # noqa: E402
from ui.run import Run, WindowSnap, episodes  # noqa: E402
from ui.theme import AGENT_TITLES  # noqa: E402


def fake_run() -> Run:
    """Three windows: one before the twin is calibrated, one rejected, one with a twin and a forecast."""
    windows = []
    for k in range(3):
        usable, calibrated = k != 1, k == 2
        n = 12
        m = n if usable else 0
        windows.append(WindowSnap(
            index=k, t_start=10.0 * k, t_end=10.0 * (k + 1), start=3600 * k - 90,
            signal=np.sin(np.linspace(0, 60, 3852)).astype(np.float32),
            r_peaks=(90 + np.arange(n) * 300).astype(np.int64), rr=np.full((n, 3), 0.8, dtype=np.float32),
            usable=usable, quality=0.95 if usable else 0.2, beats=np.zeros((m, 252), dtype=np.float32),
            deviation=np.linspace(0.8, 6, n) if calibrated else None,
            twin_status="personal" if calibrated else "uncalibrated",
            labels=["N"] * 9 + ["V", "V", "?"] if usable else [],
            probs=np.tile([0.9, 0.04, 0.04, 0.02], (m, 1)),
            forecast={"hr_now": 75.0, "hr_next_min": 104.0, "alert": True} if calibrated else None,
            truth=["N"] * 10 + ["V", "V"],
            decisions=[{"t": 10.0 * (k + 1), "agent": "signal", "action": "accept", "reason": "test window"}],
            alerts=[{"t": 10.0 * (k + 1), "agent": "detection", "level": "review", "text": "ventricular couplet"}]
            if usable else [],
            twin={"beat": np.zeros(252) if calibrated else None, "sigma": 0.05, "cusum": 0.0},
            extra={}))
    report = {"record": 0, "minutes": 0.5, "beats": {"N": 18, "V": 4, "?": 2, "-": 12}, "v_burden_pct": 18.2,
              "unsure_pct": 8.3, "signal_rejected_pct": 33.3, "heart_rate": {"median": 75, "low": 70, "high": 80},
              "alerts": {"review": 2}, "twin_status": "personal", "twin_refits": 0, "priority": "review",
              "reasons": ["detection: ventricular couplet (this alert was raised 2 times)"]}
    return Run(record=0, windows=windows, report=report, text="Record 0, 0.5 min. Priority: review.",
               log=[d for w in windows for d in w.decisions], alerts=[a for w in windows for a in w.alerts],
               agents=list(AGENT_TITLES))


def _render_panels(run) -> None:
    import streamlit as st

    from ui import panels
    w = st.session_state.get("w", 0)
    for module in panels.discover():
        module.render(run, w)


def test_diagram_names_every_agent_and_greys_out_a_rejected_window() -> None:
    run = fake_run()
    for snap in run.windows:
        svg = pipeline_svg(snap)
        assert svg.startswith("<svg") and all(title.upper() in svg for title in AGENT_TITLES.values())
    rejected = pipeline_svg(run.windows[1])
    assert "skipped" in rejected and "url(#hatch)" in rejected
    assert "url(#hatch)" not in pipeline_svg(run.windows[0]).split("</defs>")[1]


def test_jump_list_merges_an_alert_repeated_in_consecutive_windows() -> None:
    run = fake_run()  # the couplet alert in windows 0 and 2, window 1 rejected: two separate entries
    assert episodes(run) == [(0, "00.00 min · review · ventricular couplet"),
                             (2, "00.33 min · review · ventricular couplet")]
    for s in run.windows:
        s.alerts = [{"t": s.t_end, "agent": "detection", "level": "review", "text": "ventricular bigeminy"}]
    for s in run.windows[1:]:
        s.extra = {"signal": {"method": "rejected"}}
    assert episodes(run) == [(0, "00.00–00.50 min · review · ventricular bigeminy (3 windows)"),
                             (1, "00.17–00.50 min · signal · window rejected (2 windows)")]


def test_every_panel_renders_every_window() -> None:
    run = fake_run()
    for w in range(len(run.windows)):
        at = AppTest.from_function(_render_panels, args=(run,), default_timeout=60)
        at.session_state["w"] = w
        at.run()
        assert not at.exception, [e.value for e in at.exception]
