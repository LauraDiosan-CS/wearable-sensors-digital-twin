"""Physiological Prediction agent: forecasts the mean heart rate over the next minute and raises an alert
when the forecast leaves the normal range.

Policy
- Keeps the patient's recent RR intervals across windows; the buffer is cleared after a gap in time
  (e.g. a window Signal Monitoring rejected), so a forecast never joins non-consecutive beats.
- Once it holds WINDOW (20) intervals, a ridge autoregressive model (forecast.py), trained on DS1 by
  scripts/train_agent_models.py to predict the mean RR interval of the next HORIZON_S seconds, gives
  hr_next_min = 60 / predicted mean RR. hr_now is the heart rate over the last 10 intervals.
- A review alert if hr_next_min is below HR_LOW or above HR_HIGH; an urgent alert if it is below
  HR_URGENT_LOW or above HR_URGENT_HIGH. At most one alert of each level per ALERT_COOLDOWN_S.

Writes: state.forecast, and heart-rate alerts to state.alerts.
"""
from functools import cache
from pathlib import Path
from typing import override

import joblib
import numpy as np

from .. import data, forecast as fc
from .state import Agent, Forecast, PatientState

HR_LOW = 50.0              # bpm: a forecast below this needs review
HR_HIGH = 100.0            # bpm: a forecast above this needs review
HR_URGENT_LOW = 40.0       # bpm: a forecast below this is urgent
HR_URGENT_HIGH = 130.0     # bpm: a forecast above this is urgent
HORIZON_S = 60.0           # forecast the mean heart rate over this many seconds
ALERT_COOLDOWN_S = 300.0   # at most one heart-rate alert of each level in this time
MODEL_FILE = data.APP_DIR / "outputs" / "models" / "prediction.joblib"


@cache
def load_model(path: Path = MODEL_FILE):
    """The trained ridge model, or None if scripts/train_agent_models.py has not run."""
    return joblib.load(path) if path.exists() else None


class PredictionAgent(Agent):
    name = "prediction"

    def __init__(self, model=None) -> None:
        """`model`: a fitted forecast.fit_ar model; None loads the trained one from disk."""
        self.model = model if model is not None else load_model()
        self.rr: list[float] = []         # recent consecutive RR intervals (s)
        self.last_end: float | None = None
        self.alerted_at: dict[str, float] = {}  # time of the last alert, per level
        self.warned = False

    @override
    def step(self, state: PatientState) -> None:
        assert state.window is not None
        w = state.window
        if self.last_end is not None and w.t_start != self.last_end and self.rr:
            state.decide(self.name, "reset",
                         f"gap from {self.last_end:.0f} s to {w.t_start:.0f} s, the RR history starts again")
            self.rr = []
        self.last_end = w.t_end
        self.rr.extend(float(x) for x in w.rr[:, 0])
        self.rr = self.rr[-fc.WINDOW:]

        if self.model is None:
            if not self.warned:
                self.warned = True
                state.decide(self.name, "skip", "no trained model, run scripts/train_agent_models.py")
            return
        if len(self.rr) < fc.WINDOW:
            return
        mean_rr = float(fc.predict_ar(self.model, np.array(self.rr)[None, :])[0])
        hr_now = 60.0 / float(np.mean(self.rr[-fc.HORIZON:]))
        hr_next = 60.0 / mean_rr
        out_of_range = hr_next < HR_LOW or hr_next > HR_HIGH
        state.forecast = Forecast(hr_now=round(hr_now, 1), hr_next_min=round(hr_next, 1), alert=out_of_range)
        state.decide(self.name, "forecast", f"heart rate now {hr_now:.0f} bpm, next minute {hr_next:.0f} bpm "
                                            f"(from the last {fc.WINDOW} RR intervals)")
        if not out_of_range:
            return
        urgent = hr_next < HR_URGENT_LOW or hr_next > HR_URGENT_HIGH
        level = "urgent" if urgent else "review"
        if state.t - self.alerted_at.get(level, -np.inf) < ALERT_COOLDOWN_S:
            return
        self.alerted_at[level] = state.t
        if hr_next < HR_LOW:
            limit = f"below {HR_URGENT_LOW if urgent else HR_LOW:g}"
        else:
            limit = f"above {HR_URGENT_HIGH if urgent else HR_HIGH:g}"
        text = f"heart rate forecast {hr_next:.0f} bpm for the next minute, {limit} bpm"
        state.alert(self.name, level, text)
        state.decide(self.name, "alert", f"{level}: {text}")
