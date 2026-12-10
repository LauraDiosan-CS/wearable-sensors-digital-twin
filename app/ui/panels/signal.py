"""Signal Monitoring panel: how the agent cleaned each window, how clean the result was, and which windows it
rejected."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cardiactwin import data
from cardiactwin.agents import signal_monitoring as policy

from ..charts import show
from ..theme import INK, MUTED, TOKENS, note, readouts

TITLE = "Signal"
ORDER = 10


def render(run, w: int) -> None:
    snap = run.windows[w]
    info = snap.extra.get("signal") or {}
    corr = np.asarray(info.get("corr", []))
    st.markdown(note(f"Every window is band-passed and cleaned by the denoising autoencoder. Then every beat is "
                     f"compared with up to two templates, the medians of the two largest groups of similar beats, so "
                     f"regular ectopic beats are not taken for noise. Quality is the share of beats that match; "
                     f"below {policy.Q_REJECT:g} the window is rejected and the next three agents skip it."),
                unsafe_allow_html=True)
    st.markdown(readouts([
        ("quality after cleaning", f"{snap.quality:.2f}" if snap.quality is not None else "–"),
        ("cleaning", info.get("method", "–")),
        ("beats matching a template", f"{int(np.sum(corr > policy.CORR_MIN))} / {len(corr)}" if len(corr) else "–"),
        ("rejected below", f"{policy.Q_REJECT:g}"),
    ]), unsafe_allow_html=True)

    t = (snap.start + np.arange(len(snap.signal))) / data.FS
    keep = (t >= snap.t_start) & (t < snap.t_end)
    frames = [pd.DataFrame({"t": t[keep], "mV": data.bandpass(np.asarray(snap.signal, float))[keep],
                            "signal": "band-pass"})]
    if info.get("method") in ("autoencoder", "rejected") and "clean" in info:
        frames.append(pd.DataFrame({"t": t[keep], "mV": np.asarray(info["clean"])[keep], "signal": "autoencoder"}))
    show(alt.Chart(pd.concat(frames)).mark_line(strokeWidth=1.1).encode(
        x=alt.X("t:Q", title="time in the recording (s)", scale=alt.Scale(nice=False)), y=alt.Y("mV:Q", title="mV"),
        color=alt.Color("signal:N", scale=alt.Scale(domain=["band-pass", "autoencoder"], range=[MUTED, INK]),
                        legend=alt.Legend(title="this window", orient="top")))
         .properties(title="the window before and after the autoencoder"), height=200)

    rows = [{"t": s.t_start / 60, "quality": s.quality, "cleaning": (s.extra.get("signal") or {}).get("method")}
            for s in run.windows if s.quality is not None]
    if rows:
        q = pd.DataFrame(rows)
        line = alt.Chart(q).mark_line(strokeWidth=1, color=MUTED).encode(
            x=alt.X("t:Q", title="minutes"), y=alt.Y("quality:Q", title="quality", scale=alt.Scale(domain=[0, 1])))
        rejected = alt.Chart(q[q["cleaning"] == "rejected"]).mark_point(
            shape="square", filled=True, size=40, color=INK).encode(
            x="t:Q", y="quality:Q",
            tooltip=[alt.Tooltip("t:Q", format=".1f", title="minute"), alt.Tooltip("quality:Q", format=".2f")])
        limit = alt.Chart(pd.DataFrame({"y": [policy.Q_REJECT]})).mark_rule(
            strokeDash=[4, 3], color=TOKENS["ink-2"]).encode(y="y:Q")
        now = alt.Chart(pd.DataFrame({"t": [snap.t_start / 60]})).mark_rule(color=TOKENS["urgent"]).encode(x="t:Q")
        show(alt.layer(limit, line, rejected, now)
             .properties(title="quality of every window (dashed: rejection threshold, squares: rejected, "
                               "red: this window)"), height=200)
