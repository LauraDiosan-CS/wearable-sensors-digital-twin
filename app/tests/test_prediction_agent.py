"""Tests of the Prediction agent on hand-made windows with a fake model (no downloaded data needed).

usage (from the app/ folder):  pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cardiactwin.agents import PatientState  # noqa: E402
from cardiactwin.agents.prediction import PredictionAgent  # noqa: E402
from test_agents_contract import make_window  # noqa: E402


class SameAsAverage:
    """Stands in for the ridge model: predicts the next minute's mean RR = the window's own mean."""

    def predict(self, x_relative):
        return np.ones(len(x_relative))


def run(agent: PredictionAgent, state: PatientState, t_start: float, rr: float) -> None:
    state.new_window(make_window(t_start=t_start, n_beats=int(9 / rr), rr=rr))
    agent.step(state)


def test_waits_for_20_intervals_then_forecasts() -> None:
    agent, state = PredictionAgent(model=SameAsAverage()), PatientState(0)
    run(agent, state, 0, 0.8)  # 11 beats: not enough history yet
    assert state.forecast is None
    run(agent, state, 10, 0.8)  # 22 beats
    assert state.forecast == {"hr_now": 75.0, "hr_next_min": 75.0, "alert": False}
    assert not state.alerts


def test_fast_heart_rate_raises_one_review_alert_per_cooldown() -> None:
    agent, state = PredictionAgent(model=SameAsAverage()), PatientState(0)
    for k in range(4):
        run(agent, state, 10 * k, 0.5)  # 120 bpm: above 100 but below the urgent limit of 130
    assert state.forecast is not None and state.forecast["alert"]
    assert [a["level"] for a in state.alerts] == ["review"]  # later windows fall inside the cooldown
    assert "above 100" in state.alerts[0]["text"]


def test_very_fast_heart_rate_is_urgent() -> None:
    agent, state = PredictionAgent(model=SameAsAverage()), PatientState(0)
    for k in range(3):
        run(agent, state, 10 * k, 0.4)  # 150 bpm
    assert [a["level"] for a in state.alerts] == ["urgent"]
    assert "above 130" in state.alerts[0]["text"]


def test_slow_heart_rate_alert() -> None:
    agent, state = PredictionAgent(model=SameAsAverage()), PatientState(0)
    for k in range(4):
        run(agent, state, 10 * k, 1.5)  # 40 bpm: 6 beats per window, so 20 intervals after 4 windows
    assert [a["level"] for a in state.alerts] == ["review"]  # 40 bpm is not below the urgent limit of 40
    assert "below 50" in state.alerts[0]["text"]


def test_a_gap_clears_the_history() -> None:
    agent, state = PredictionAgent(model=SameAsAverage()), PatientState(0)
    run(agent, state, 0, 0.8)
    run(agent, state, 10, 0.8)
    assert state.forecast is not None
    run(agent, state, 40, 0.8)  # the windows at 20 s and 30 s were skipped (e.g. rejected)
    assert state.forecast is None
    assert any(row["action"] == "reset" for row in state.log)


def test_without_a_trained_model_there_is_no_forecast() -> None:
    agent, state = PredictionAgent(model=SameAsAverage()), PatientState(0)
    agent.model = None
    run(agent, state, 0, 0.8)
    run(agent, state, 10, 0.8)
    assert state.forecast is None and state.log[-1]["action"] == "skip"
