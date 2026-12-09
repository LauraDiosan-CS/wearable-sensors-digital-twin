"""Results panel: how the agents' beat labels compare with the cardiologists' on this recording."""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cardiactwin import classify as cl, data

from ..charts import show
from ..theme import INK, PAPER, note, readouts

TITLE = "Results"
ORDER = 80
TRUE = ["N", "S", "V", "F", "Q"]
PRED = ["N", "S", "V", "F", "?", "-"]


def _labels(run) -> tuple[list[str], list[str]]:
    pred, truth = [], []
    for s in run.windows:
        n = len(s.r_peaks)
        pred += s.labels if s.usable and len(s.labels) == n else ["-"] * n
        truth += s.truth[:n]
    return pred, truth


def _index(labels) -> np.ndarray:
    return np.array([data.CLASSES.index(x) if x in data.CLASSES else -1 for x in labels])


def render(run, w: int) -> None:
    st.markdown(note("The agents never see the cardiologists' labels. Here they are compared afterwards, beat by "
                     "beat; a <b>?</b> or a rejected beat (<b>-</b>) counts as a miss."), unsafe_allow_html=True)
    pred, truth = _labels(run)
    m = cl.metrics(_index(truth), _index(pred))
    st.markdown(readouts([("macro-F1", f"{m['macro_F1']:.2f}")] +
                         [(f"F1 {k} · {m[k]['n']} beats", f"{m[k]['F1']:.2f}" if m[k]["n"] else "–")
                          for k in cl.EVAL_CLASSES]), unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with left:
        cm = pd.crosstab(pd.Series(truth, name="truth"), pd.Series(pred, name="agent"))
        cm = cm.reindex(index=[t for t in TRUE if t in cm.index], columns=[p for p in PRED if p in cm.columns],
                        fill_value=0)
        long = cm.reset_index().melt(id_vars="truth", var_name="agent", value_name="beats")
        long["share"] = long["beats"] / long.groupby("truth")["beats"].transform("sum").clip(lower=1)
        labels = alt.Axis(labelAngle=0, labelFontSize=13, labelColor=INK, labelPadding=6, ticks=False)
        base = alt.Chart(long).encode(x=alt.X("agent:N", sort=PRED, title="agent's label", axis=labels),
                                      y=alt.Y("truth:N", sort=TRUE, title="cardiologists' label", axis=labels))
        heat = base.mark_rect(stroke=PAPER, strokeWidth=2).encode(
            color=alt.Color("share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None),
            tooltip=["truth", "agent", "beats", alt.Tooltip("share:Q", format=".0%", title="share of the row")])
        text = base.mark_text(fontSize=12).encode(
            text="beats:Q", color=alt.condition("datum.share > 0.55", alt.value(PAPER), alt.value(INK)))
        show((heat + text).properties(title="confusion matrix (colour: share of each row)"), height=260)
    with right:
        table = pd.DataFrame([{"class": k, "true beats": m[k]["n"], "Se": round(m[k]["Se"], 3),
                               "+P": round(m[k]["+P"], 3), "F1": round(m[k]["F1"], 3)} for k in cl.EVAL_CLASSES])
        st.dataframe(table, hide_index=True, width="stretch")
        st.markdown(note("Se: share of the true beats found. +P: share of the agent's labels that are right."),
                    unsafe_allow_html=True)
        overall = data.APP_DIR / "outputs" / "agents.json"
        if overall.exists():
            s = json.loads(overall.read_text())
            st.markdown(note(f"All {len(s['records'])} test patients (scripts/run_agents.py): macro-F1 "
                             f"{s['macro_F1']:.3f}, V F1 {s['V']['F1']:.3f}, S F1 {s['S']['F1']:.3f}."),
                        unsafe_allow_html=True)
