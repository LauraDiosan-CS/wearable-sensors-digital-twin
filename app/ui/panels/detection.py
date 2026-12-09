"""Arrhythmia Detection panel: the label of every beat, how sure the agent was, and the events it reported."""
import re
from collections import Counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ..charts import LABEL_ORDER, beats_frame, label_scale, show
from ..theme import CLASS_NAMES, INK, note, readouts, tag

TITLE = "Detection"
ORDER = 30
MODEL_NAMES = {"plain": "plain", "twin": "twin"}


def _model_in_use(run, w: int) -> str | None:
    for snap in reversed(run.windows[:w + 1]):
        for d in snap.decisions:
            if d["agent"] == "detection" and d["action"].startswith("use "):
                return d["action"].removeprefix("use ").removesuffix(" model")
    return None


def _event_kind(text: str) -> str:
    """One name per kind of alert: "7 isolated ventricular beats" and "1 isolated ventricular beat" are the same
    kind, and so are the runs of any length."""
    text = re.sub(r"^\d+ isolated ventricular beats?$", "isolated ventricular beats", text)
    return re.sub(r"^run of \d+ ventricular beats$", "run of 3 or more ventricular beats", text)


def render(run, w: int) -> None:
    snap = run.windows[w]
    st.markdown(note("The detector labels every beat normal (N), supraventricular (S), ventricular (V) or fusion "
                     "(F) from its timing and shape, plus the twin's deviation score once the twin is calibrated. "
                     "A beat whose highest probability is below 0.8 is labelled <b>?</b>. Runs of V beats become "
                     "alerts. The <b>plain</b> model uses timing and shape; once the twin is calibrated the "
                     "<b>twin</b> model also uses its deviation score."), unsafe_allow_html=True)
    counts = Counter(snap.labels)
    events = [a for a in snap.alerts if a["agent"] == "detection"]
    st.markdown(readouts([
        ("model in use", MODEL_NAMES.get(_model_in_use(run, w), "–")),
        ("beats in this window", str(len(snap.labels))),
        ("ventricular", str(counts["V"])),
        ("not sure (?)", str(counts["?"])),
        ("events in this window", " ".join(tag(a["level"]) for a in events) or "none"),
    ]), unsafe_allow_html=True)
    for a in events:
        st.markdown(f'<div class="ct-alert">{tag(a["level"])} &nbsp;{a["text"]}</div>', unsafe_allow_html=True)

    if not snap.usable or not snap.labels:
        st.markdown(note("This window was rejected by Signal Monitoring, so the detector skipped it."),
                    unsafe_allow_html=True)
    else:
        beats = beats_frame(snap)
        probs = pd.DataFrame(np.round(snap.probs, 2), columns=["P(N)", "P(S)", "P(V)", "P(F)"])
        table = pd.concat([beats[["t", "label", "truth", "confidence"]], probs], axis=1)
        table["agrees"] = np.where(table["label"] == "?", "not sure",
                                   np.where(table["label"] == table["truth"], "yes", "no"))
        st.dataframe(table, hide_index=True, width="stretch", height=300, column_config={
            "t": st.column_config.NumberColumn("time (s)", format="%.1f"),
            "label": "agent", "truth": "cardiologists",
            "confidence": st.column_config.ProgressColumn("top probability", min_value=0.0, max_value=1.0,
                                                          format="%.2f"),
            "agrees": "agrees"})

    rows = []
    for s in run.windows:
        for k, v in Counter(s.labels if s.usable else ["-"] * len(s.r_peaks)).items():
            rows.append({"t": s.t_start / 60, "label": k, "beats": v, "name": CLASS_NAMES[k]})
    timeline = pd.DataFrame(rows)
    if not timeline.empty:
        xs = alt.Scale(domain=[0, run.windows[-1].t_end / 60], nice=False, zero=False)
        bars = alt.Chart(timeline).mark_bar(width=3).encode(
            x=alt.X("t:Q", title="minutes", scale=xs), y=alt.Y("sum(beats):Q", title="beats per 10 s window"),
            color=alt.Color("label:N", scale=label_scale(timeline["label"]), sort=LABEL_ORDER,
                            legend=alt.Legend(title="label", orient="top")),
            order=alt.Order("label:N"),
            tooltip=[alt.Tooltip("t:Q", format=".1f", title="minute"), "name:N", "beats:Q"])
        now = alt.Chart(pd.DataFrame({"t": [snap.t_start / 60]})).mark_rule(color=INK, strokeWidth=1.5).encode(
            x=alt.X("t:Q", scale=xs))
        show((bars + now).properties(title="labels over the whole recording (black line: this window)"), height=220)
    kinds = Counter(_event_kind(a["text"]) for a in run.alerts if a["agent"] == "detection")
    if kinds:
        st.markdown(note("How often each detection alert was raised in the whole recording: "
                         + ", ".join(f"{k} {v}×" for k, v in kinds.most_common())), unsafe_allow_html=True)
