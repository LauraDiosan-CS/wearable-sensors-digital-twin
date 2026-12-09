"""Tests of the Signal Monitoring agent on hand-made windows (no downloaded data, no trained autoencoder).

usage (from the app/ folder):  pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dataclasses  # noqa: E402

import numpy as np  # noqa: E402

from cardiactwin import data  # noqa: E402
from cardiactwin.agents import PatientState  # noqa: E402
from cardiactwin.agents import signal_monitoring as sm  # noqa: E402
from cardiactwin.agents.state import BEAT_LEN  # noqa: E402
from test_agents_contract import make_window  # noqa: E402

T = np.arange(BEAT_LEN)


def normal_beat() -> np.ndarray:
    return np.exp(-0.5 * ((T - 90) / 4) ** 2) + 0.2 * np.exp(-0.5 * ((T - 190) / 15) ** 2)


def ventricular_beat() -> np.ndarray:
    return -0.8 * np.exp(-0.5 * ((T - 95) / 14) ** 2)


class Identity:
    """Stands in for the trained autoencoder."""

    def eval(self):
        return self

    def __call__(self, x):
        return x


def test_identical_beats_have_full_quality_and_noise_has_none() -> None:
    assert sm.beat_quality(np.tile(normal_beat(), (10, 1)))[0] == 1.0
    noise = np.random.default_rng(0).normal(size=(10, BEAT_LEN))
    assert sm.beat_quality(noise)[0] < 0.2


def test_regular_ectopic_beats_are_not_mistaken_for_noise() -> None:
    few = np.array([normal_beat()] * 8 + [ventricular_beat()] * 4)
    assert sm.beat_quality(few)[0] == 1.0  # the V beats match the second template
    # bigeminy: as many V as N beats, where the median of all beats is a blend that matches neither shape
    bigeminy = np.array([normal_beat(), ventricular_beat()] * 7)
    blend = np.median(bigeminy, axis=0)
    assert np.corrcoef(normal_beat(), blend)[0, 1] < sm.CORR_MIN or np.corrcoef(ventricular_beat(), blend)[0, 1] < sm.CORR_MIN
    assert sm.beat_quality(bigeminy)[0] == 1.0


def test_noise_among_regular_beats_lowers_the_quality() -> None:
    rng = np.random.default_rng(2)
    beats = np.array([normal_beat()] * 6 + [ventricular_beat()] * 4 + list(rng.normal(scale=0.5, size=(5, BEAT_LEN))))
    quality, corr = sm.beat_quality(beats)
    assert abs(quality - 10 / 15) < 1e-9 and np.all(corr[10:] <= sm.CORR_MIN)


def noisy_window():
    w = make_window()
    return w, dataclasses.replace(w, signal=np.random.default_rng(1).normal(scale=2.0, size=len(w.signal)))


def test_clean_window_is_cleaned_and_accepted() -> None:
    state, agent = PatientState(0), sm.SignalMonitoringAgent(denoiser=Identity())
    state.new_window(make_window())
    agent.step(state)
    assert state.usable and state.quality == 1.0 and state.beats.shape == (12, BEAT_LEN)
    assert state.log[-1]["action"] == "accept" and agent.snapshot()["method"] == "autoencoder"


def test_window_still_noisy_after_cleaning_is_rejected() -> None:
    state, agent = PatientState(0), sm.SignalMonitoringAgent(denoiser=Identity())  # Identity cleans nothing
    state.new_window(noisy_window()[1])
    agent.step(state)
    assert not state.usable and state.log[-1]["action"] == "reject" and "after cleaning" in state.log[-1]["reason"]


def test_quality_is_judged_after_cleaning(monkeypatch) -> None:
    clean, noisy = noisy_window()
    # an autoencoder that removes all the noise: the final policy keeps the window, the first design rejected it
    monkeypatch.setattr(sm.dn, "denoise_signal", lambda model, x: data.bandpass(clean.signal))
    for policy, usable in (("check", True), ("gate", False)):
        state, agent = PatientState(0), sm.SignalMonitoringAgent(policy=policy, denoiser=Identity())
        state.new_window(noisy)
        agent.step(state)
        assert state.usable == usable, policy
    assert state.log[-1]["action"] == "reject"


def test_first_design_thresholds() -> None:
    agent = sm.SignalMonitoringAgent(policy="gate", denoiser=Identity())
    assert agent._method(0.95) == "band-pass"
    assert agent._method((sm.Q_LOW + sm.Q_HIGH) / 2) == "autoencoder"
    assert agent._method(sm.Q_LOW / 2) == "reject"
    assert sm.SignalMonitoringAgent(policy="bandpass", denoiser=Identity())._method(0.0) == "band-pass"
    assert sm.SignalMonitoringAgent(denoiser=Identity())._method(0.0) == "autoencoder"  # "check" always cleans


def test_comparison_policies_never_reject() -> None:
    for policy in ("bandpass", "autoencoder"):
        state, agent = PatientState(0), sm.SignalMonitoringAgent(policy=policy, denoiser=Identity())
        state.new_window(noisy_window()[1])
        agent.step(state)
        assert state.usable and state.log[-1]["action"] == "accept", policy


def test_missing_autoencoder_falls_back_to_band_pass() -> None:
    state, agent = PatientState(0), sm.SignalMonitoringAgent(denoiser=Identity())
    agent.denoiser = None  # as if outputs/denoiser.pt did not exist
    state.new_window(make_window())
    agent.step(state)
    assert [d["action"] for d in state.log] == ["fallback", "accept"] and agent.snapshot()["method"] == "band-pass"
    state.new_window(noisy_window()[1])
    agent.step(state)
    assert not state.usable  # the check still applies to the band-passed window
