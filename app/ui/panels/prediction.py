"""Physiological Prediction panel: heart rate now and the forecast for the next minute, with the alert limits."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cardiactwin.agents import prediction as policy

from ..charts import show
from ..theme import INK, TOKENS, note, readouts, tag

TITLE = "Prediction"
ORDER = 40
SERIES = {"now, last 10 beats": "#257de0", "forecast, next minute": "#f47230"}


def render(run, w: int) -> None:
    snap = run.windows[w]
    st.markdown(note(f"From the last 20 RR intervals the agent forecasts the mean heart rate of the next minute. "
                     f"A forecast outside {policy.HR_LOW:g}–{policy.HR_HIGH:g} bpm needs review; outside "
                     f"{policy.HR_URGENT_LOW:g}–{policy.HR_URGENT_HIGH:g} bpm it is urgent."), unsafe_allow_html=True)
    f = snap.forecast
    alerts = [a for a in snap.alerts if a["agent"] == "prediction"]
    st.markdown(readouts([
        ("heart rate now", f"{f['hr_now']:.0f} bpm" if f else "–"),
        ("forecast, next minute", f"{f['hr_next_min']:.0f} bpm" if f else "–"),
        ("change", f"{f['hr_next_min'] - f['hr_now']:+.0f} bpm" if f else "–"),
        ("RR intervals used", "20" if f else "< 20"),
        ("alert in this window", " ".join(tag(a["level"]) for a in alerts) or "none"),
    ]), unsafe_allow_html=True)

    rows = [{"t": s.t_start / 60, "series": name, "bpm": s.forecast[key]}
            for s in run.windows if s.forecast for name, key in zip(SERIES, ("hr_now", "hr_next_min"))]
    if not rows:
        st.markdown(note("No forecast yet: the agent needs 20 consecutive RR intervals."), unsafe_allow_html=True)
        return
    df = pd.DataFrame(rows)
    lo = min(df["bpm"].min(), policy.HR_URGENT_LOW) - 5
    hi = max(df["bpm"].max(), policy.HR_URGENT_HIGH) + 5
    lines = alt.Chart(df).mark_line(strokeWidth=1.6).encode(
        x=alt.X("t:Q", title="minutes"), y=alt.Y("bpm:Q", title="heart rate (bpm)", scale=alt.Scale(domain=[lo, hi])),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("t:Q", format=".1f", title="minute"), "series:N", alt.Tooltip("bpm:Q", format=".0f")])
    limits = pd.DataFrame([{"bpm": policy.HR_LOW, "limit": "review"}, {"bpm": policy.HR_HIGH, "limit": "review"},
                           {"bpm": policy.HR_URGENT_LOW, "limit": "urgent"},
                           {"bpm": policy.HR_URGENT_HIGH, "limit": "urgent"}])
    rules = alt.Chart(limits).mark_rule(strokeDash=[5, 4], strokeWidth=1).encode(
        y="bpm:Q", color=alt.Color("limit:N", scale=alt.Scale(domain=["review", "urgent"],
                                                              range=[TOKENS["review"], TOKENS["urgent"]]),
                                   legend=alt.Legend(title="alert limit", orient="top")))
    layers = [rules, lines]
    marks = pd.DataFrame([{"t": a["t"] / 60, "level": a["level"], "text": a["text"],
                           "bpm": float(next((s.forecast["hr_next_min"] for s in run.windows
                                              if s.forecast and s.t_end == a["t"]), np.nan))}
                          for a in run.alerts if a["agent"] == "prediction"])
    if not marks.empty:
        layers.append(alt.Chart(marks).mark_point(size=80, filled=True, shape="square", color=INK)
                      .encode(x="t:Q", y="bpm:Q", tooltip=["level:N", "text:N"]))
    layers.append(alt.Chart(pd.DataFrame({"t": [snap.t_start / 60]})).mark_rule(color=INK).encode(x="t:Q"))
    show(alt.layer(*layers).resolve_scale(color="independent").properties(
        title="heart rate over the recording (squares: alerts, black line: this window)"), height=280)

    if snap.usable and len(snap.rr):
        rr = pd.DataFrame({"beat": np.arange(1, len(snap.rr) + 1), "RR (ms)": np.round(snap.rr[:, 0] * 1000)})
        show(alt.Chart(rr).mark_bar(color="#257de0").encode(
            x=alt.X("beat:O", title="beat in this window"), y="RR (ms):Q", tooltip=["beat", "RR (ms)"])
            .properties(title="RR interval before each beat in this window"), height=160)
