"""Tests of the Detection agent on hand-made windows with fake models (no downloaded data needed).

usage (from the app/ folder):  pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cardiactwin import beat_context  # noqa: E402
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
    assert state.labels == ["N"] * 12 and plain.n_features == beat_context.N_FEATURES == 53
    state = state_with_beats(12, deviation=np.ones(12))
    agent.step(state)
    assert state.labels == ["S"] * 12 and twin.n_features == 54  # the deviation score is one more feature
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


class OldModel(FixedModel):
    n_features_in_ = 47  # a model saved before the beat context features


def test_a_model_saved_for_other_features_is_not_used() -> None:
    old = OldModel(labels_to_probs("V" * 12))
    agent = DetectionAgent(models={"plain": old, "twin": old})
    state = state_with_beats(12)
    agent.step(state)
    assert state.labels == ["N"] * 12 and old.n_features is None
    assert "expects other features" in state.log[-1]["reason"]


def synthetic_record(n: int = 400, seed: int = 0):
    """Beat times, RR features and beat shapes of a made-up record: regular rhythm with early beats, then an
    irregular stretch."""
    rng = np.random.default_rng(seed)
    rr = rng.normal(0.8, 0.02, n + 1)
    rr[::7] *= 0.65                                   # early beats
    rr[250:330] = rng.uniform(0.4, 1.2, 80)           # irregular rhythm
    times = np.cumsum(rr)[:n]
    pre, post = rr[:n], rr[1:n + 1]
    local = np.array([pre[max(0, i - 10):i + 1].mean() for i in range(n)])
    beats = rng.normal(0, 0.1, (n, BEAT_LEN))
    return times, pre, post, local, beats


def test_window_by_window_features_equal_the_whole_record() -> None:
    times, pre, post, local, beats = synthetic_record()
    whole = beat_context.context_features(times, pre, post, local, beats)
    context, parts = beat_context.BeatContext(), []
    for t0 in np.arange(0, times[-1] + 10, 10):
        m = (times >= t0) & (times < t0 + 10)
        if m.any():
            parts.append(context.features(times[m], pre[m], post[m], local[m], beats[m]))
    assert whole.shape == (len(times), beat_context.N_FEATURES)
    assert np.allclose(np.concatenate(parts), whole, atol=1e-6)


def test_early_beats_and_irregular_rhythm_are_visible_in_the_features() -> None:
    times, pre, post, local, beats = synthetic_record()
    x = beat_context.context_features(times, pre, post, local, beats)
    beat = np.arange(len(times))
    regular = (beat > 0) & (beat < 250)
    early = regular & (beat % 7 == 0)
    usual = x[:, 5]  # previous RR / the patient's usual RR
    assert usual[early].max() < 0.75 < usual[regular & ~early].min()
    irregular = x[:, -1]  # share of the last RR intervals far from their median
    assert irregular[300:330].min() > 3 * irregular[100:240].max()

