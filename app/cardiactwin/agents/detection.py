"""Arrhythmia Detection agent: labels every beat N, S, V or F, abstains when unsure, and raises alerts for
ventricular events.

Policy
- Two gradient-boosted tree models, trained on DS1 by scripts/train_agent_models.py: "plain" (timing and
  shape, each also compared with the same patient's recent beats, see beat_context.py) and "twin" (the same
  plus the twin's deviation score). The plain model is used while the twin is uncalibrated (the first 5
  minutes), the twin model afterwards.
- A beat whose highest class probability is below TAU is labelled "?" (abstain) instead of guessed.
- Ventricular events among the window's labels: a run (RUN_MIN or more V in a row) is urgent, a couplet
  (2 V) or bigeminy (N V repeated) needs review, isolated V beats are information only.
- Without trained models (or with models saved by an older version, which expect other features) it behaves
  like the placeholder agent (every beat N) and logs that once.

Writes: state.labels, state.probs, and events to state.alerts.
"""
from functools import cache
from pathlib import Path
from typing import override

import joblib
import numpy as np

from .. import beat_context, data
from .state import N_CLASSES, AlertLevel, Agent, FloatArray, Label, PatientState

CLASSES: tuple[Label, ...] = ("N", "S", "V", "F")  # column order of state.probs
TAU: float | None = 0.8        # abstain below this top probability; None = never abstain (experiment E2)
RUN_MIN = 3                    # this many V in a row is a run
BIGEMINY_CYCLES = 2            # "N V" repeated this many times is bigeminy
MODEL_FILE = data.APP_DIR / "outputs" / "models" / "detection.joblib"


@cache
def load_models(path: Path = MODEL_FILE) -> dict | None:
    """The trained {"plain": model, "twin": model}, or None if scripts/train_agent_models.py has not run."""
    return joblib.load(path) if path.exists() else None


def with_deviation(x: FloatArray, deviation: FloatArray | None) -> FloatArray:
    """The beat features, plus the log of the twin's deviation score when the twin is calibrated."""
    if deviation is None:
        return x
    return np.concatenate([x, np.log(np.maximum(deviation, 1e-6))[:, None]], axis=1).astype(np.float32)


def expected_features(models: dict) -> bool:
    """Whether the models were trained on the features this version computes (older saved models were not)."""
    n = getattr(models.get("plain"), "n_features_in_", beat_context.N_FEATURES)
    return n == beat_context.N_FEATURES


def class_probabilities(model, x: FloatArray) -> FloatArray:
    """predict_proba, arranged as the N, S, V, F columns of the contract."""
    p = np.zeros((len(x), N_CLASSES))
    p[:, model.classes_] = model.predict_proba(x)
    return p


def find_events(labels: list[Label]) -> list[tuple[AlertLevel, str]]:
    """Ventricular events in one window's labels ("?" and "-" break a sequence)."""
    events: list[tuple[AlertLevel, str]] = []
    runs, i = [], 0
    while i < len(labels):
        if labels[i] == "V":
            j = i
            while j < len(labels) and labels[j] == "V":
                j += 1
            runs.append(j - i)
            i = j
        else:
            i += 1
    for length in runs:
        if length >= RUN_MIN:
            events.append(("urgent", f"run of {length} ventricular beats"))
        elif length == 2:
            events.append(("review", "ventricular couplet"))
    pattern = "".join(x if x in ("N", "V") else "x" for x in labels)
    if "NV" * BIGEMINY_CYCLES in pattern:
        events.append(("review", "ventricular bigeminy"))
    isolated = runs.count(1)
    if isolated:
        events.append(("info", f"{isolated} isolated ventricular beat{'s' if isolated > 1 else ''}"))
    return events


class DetectionAgent(Agent):
    name = "detection"

    def __init__(self, models: dict | None = None, tau: float | None = TAU) -> None:
        """`models`: {"plain": ..., "twin": ...} with predict_proba; None loads the trained ones from disk."""
        self.models = models if models is not None else load_models()
        self.outdated = self.models is not None and not expected_features(self.models)
        if self.outdated:
            self.models = None
        self.tau = tau
        self.context = beat_context.BeatContext()  # this patient's recent beats, for the features
        self.model_used: str | None = None  # "plain" or "twin", to log the switch once
        self.warned = False

    @override
    def step(self, state: PatientState) -> None:
        n = len(state.beats)
        if n == 0:
            return
        if self.models is None:  # behave like the placeholder agent, so the system still runs end to end
            state.probs = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
            state.labels = ["N"] * n
            if not self.warned:
                self.warned = True
                why = "the saved model expects other features" if self.outdated else "no trained model"
                state.decide(self.name, "placeholder", f"{why}: every beat is labelled N; "
                                                       "run scripts/train_agent_models.py for real labels")
            return

        use = "twin" if state.deviation is not None else "plain"
        if use != self.model_used:
            reason = ("the twin is calibrated, its deviation score is now an extra feature" if use == "twin"
                      else "the twin is not calibrated yet, using timing and shape only")
            state.decide(self.name, f"use {use} model", reason)
            self.model_used = use
        assert state.window is not None
        rr = state.window.rr
        x = self.context.features(state.window.beat_times, rr[:, 0], rr[:, 1], rr[:, 2], state.beats)
        probs = class_probabilities(self.models[use], with_deviation(x, state.deviation if use == "twin" else None))
        labels: list[Label] = [CLASSES[i] for i in probs.argmax(axis=1)]
        unsure = 0
        if self.tau is not None:
            for i in np.flatnonzero(probs.max(axis=1) < self.tau):
                labels[i] = "?"
                unsure += 1
        state.probs, state.labels = probs, labels

        counts = {c: labels.count(c) for c in (*CLASSES, "?") if labels.count(c)}
        summary = ", ".join(f"{k} {v}" for k, v in counts.items())
        tau_note = f"; {unsure} below TAU {self.tau:g}, labelled ?" if self.tau is not None else ""
        state.decide(self.name, "label", f"{n} beats ({summary}) with the {use} model{tau_note}")
        for level, text in find_events(labels):
            state.alert(self.name, level, text)
            state.decide(self.name, "alert", f"{level}: {text}")
