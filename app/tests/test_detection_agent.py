"""Tests of the Detection agent on hand-made windows with fake models (no downloaded data needed).

usage (from the app/ folder):  pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cardiactwin.agents import PatientState  # noqa: E402
from cardiactwin.agents.detection import DetectionAgent, find_events  # noqa: E402
from cardiactwin.agents.state import BEAT_LEN  # noqa: E402
from test_agents_contract import make_window  # noqa: E402

ONE_HOT = {"N": [1, 0, 0, 0], "S": [0, 1, 0, 0], "V": [0, 0, 1, 0], "F": [0, 0, 0, 1]}


class FixedModel:
    """Stands in for a trained classifier: returns the given probabilities, one row per beat."""
    classes_ = np.arange(4)

    def __init__(self, probs) -> None:
        self.probs = np.asarray(probs, dtype=float)
        self.n_features = None

    def predict_proba(self, x):
        self.n_features = x.shape[1]
        return self.probs[:len(x)]


def labels_to_probs(labels: str):
    return [ONE_HOT[c] for c in labels]


def state_with_beats(n: int, deviation=None) -> PatientState:
    state = PatientState(0)
    state.new_window(make_window(t_start=400, n_beats=n))
    state.beats = np.zeros((n, BEAT_LEN))
    state.deviation = deviation
    return state


def test_plain_model_before_calibration_and_twin_model_after() -> None:
    plain, twin = FixedModel(labels_to_probs("N" * 12)), FixedModel(labels_to_probs("S" * 12))
    agent = DetectionAgent(models={"plain": plain, "twin": twin})
    state = state_with_beats(12)
    agent.step(state)
    assert state.labels == ["N"] * 12 and plain.n_features == 47
    state = state_with_beats(12, deviation=np.ones(12))
    agent.step(state)
    assert state.labels == ["S"] * 12 and twin.n_features == 48  # the deviation score is one more feature
    assert state.probs.shape == (12, 4)
    assert any(row["action"] == "use twin model" for row in state.log)


def test_unsure_beats_are_labelled_with_a_question_mark() -> None:
    probs = [[0.55, 0.45, 0, 0]] * 3 + [[0.95, 0.05, 0, 0]] * 3
    agent = DetectionAgent(models={"plain": FixedModel(probs), "twin": FixedModel(probs)}, tau=0.8)
    state = state_with_beats(6)
    agent.step(state)
    assert state.labels == ["?", "?", "?", "N", "N", "N"]
    assert "3 below TAU 0.8" in state.log[-1]["reason"]


def test_ventricular_events() -> None:
    assert find_events(list("NNVVVNN")) == [("urgent", "run of 3 ventricular beats")]
    assert find_events(list("NNVVNNN")) == [("review", "ventricular couplet")]
    assert ("review", "ventricular bigeminy") in find_events(list("NVNVNN"))
    assert find_events(list("NNVNNNS")) == [("info", "1 isolated ventricular beat")]
    assert find_events(list("NV?VN")) == [("info", "2 isolated ventricular beats")]  # "?" breaks a run
    assert find_events(list("NNNN")) == []


def test_events_become_alerts() -> None:
    labels = "NNVVVVNNNNNN"
    agent = DetectionAgent(models={"plain": FixedModel(labels_to_probs(labels)), "twin": None})
    state = state_with_beats(12)
    agent.step(state)
    assert [(a["level"], a["text"]) for a in state.alerts] == [("urgent", "run of 4 ventricular beats")]


def test_without_a_trained_model_it_behaves_like_the_placeholder() -> None:
    agent = DetectionAgent(models={})
    agent.models = None  # as if scripts/train_agent_models.py had not run
    state = state_with_beats(12)
    agent.step(state)
    assert state.labels == ["N"] * 12 and state.probs.shape == (12, 4)
    assert state.log[-1]["action"] == "placeholder"
