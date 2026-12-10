"""Twin Calibration panel: the patient's twin beat, how far each beat is from it, and when the twin was refitted."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cardiactwin import data

from ..charts import label_scale, per_window_frame, show
from ..theme import INK, MUTED, TOKENS, note

TITLE = "Twin"
ORDER = 20


def render(run, w: int) -> None:
    snap = run.windows[w]
    st.markdown(note("The twin is a model of this patient's normal heartbeat, fitted on the first 5 minutes and "
                     "refitted when the normal beat drifts. Every later beat gets a <b>deviation score</b>: about 1 "
                     "for a typical beat, much higher for a beat the twin cannot reproduce."), unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        twin_beat = snap.twin.get("beat") if snap.twin else None
        if twin_beat is None or not snap.usable or not len(snap.beats):
            st.markdown(note("No twin in this window yet: the agent is still collecting beats for its first fit, "
                             "or the window was rejected."), unsafe_allow_html=True)
        else:
            t_ms = (np.arange(len(twin_beat)) - data.PRE) / data.FS * 1000
            beats = pd.concat([pd.DataFrame({"ms": t_ms, "mV": b, "beat": f"beat {i + 1}", "label": snap.labels[i]})
                               for i, b in enumerate(snap.beats)])
            lines = alt.Chart(beats).mark_line(strokeWidth=1, opacity=0.6).encode(
                x=alt.X("ms:Q", title="ms from the R peak"), y=alt.Y("mV:Q", title="mV"), detail="beat:N",
                color=alt.Color("label:N", scale=label_scale(beats["label"]),
                                legend=alt.Legend(title="beats in this window", orient="top")))
            twin_line = alt.Chart(pd.DataFrame({"ms": t_ms, "mV": twin_beat})).mark_line(
                strokeWidth=2.6, color=INK).encode(x="ms:Q", y="mV:Q")
            show((lines + twin_line).properties(title="this window's beats against the twin (black)"), height=260)
    with right:
        if snap.deviation is not None and len(snap.deviation):
            dev = pd.DataFrame({"beat": np.arange(1, len(snap.deviation) + 1), "deviation": snap.deviation,
                                "label": snap.labels})
            bars = alt.Chart(dev).mark_bar().encode(
                x=alt.X("beat:O", title="beat in this window"), y=alt.Y("deviation:Q", title="deviation score"),
                color=alt.Color("label:N", scale=label_scale(dev["label"]), legend=None),
                tooltip=["beat", alt.Tooltip("deviation:Q", format=".2f"), "label"])
            one = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(strokeDash=[4, 3], color=MUTED).encode(y="y:Q")
            show((bars + one).properties(title="deviation score per beat (dashed: a typical beat)"), height=260)
        for d in snap.decisions:
            if d["agent"] == "twin":
                st.markdown(note(f"<b>{d['action']}</b>: {d['reason']}"), unsafe_allow_html=True)

    med = per_window_frame(run, lambda s: float(np.median(s.deviation)) if s.deviation is not None
                           and len(s.deviation) else np.nan)
    fits = [d["t"] / 60 for d in run.log if d["agent"] == "twin" and d["action"] in ("calibrate", "recalibrate")]
    layers = [alt.Chart(med).mark_line(strokeWidth=1.6, color=INK).encode(
        x=alt.X("t:Q", title="minutes"), y=alt.Y("value:Q", title="median deviation score"),
        tooltip=[alt.Tooltip("t:Q", format=".1f", title="minute"), alt.Tooltip("value:Q", format=".2f")])]
    if fits:
        layers.append(alt.Chart(pd.DataFrame({"t": fits})).mark_rule(color=TOKENS["focus"], strokeDash=[3, 3])
                      .encode(x="t:Q"))
    layers.append(alt.Chart(pd.DataFrame({"t": [snap.t_start / 60]})).mark_rule(color=TOKENS["urgent"],
                                                                                 strokeWidth=1).encode(x="t:Q"))
    show(alt.layer(*layers).properties(title="whole recording: median deviation per window "
                                             "(blue dashed: twin fits, red: this window)"), height=200)
