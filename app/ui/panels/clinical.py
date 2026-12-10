"""Clinical Recommendation panel: the final report, its priority and why."""
from collections import Counter

import pandas as pd
import streamlit as st

from ..theme import AGENT_TITLES, note, readouts, tag

TITLE = "Report"
ORDER = 60


def render(run, w: int) -> None:
    r = run.report
    st.markdown(note("At the end of the recording the Clinical Recommendation agent turns everything the other "
                     "agents found into a short report for the doctor. It does not diagnose: it sets a priority "
                     "and says why."), unsafe_allow_html=True)
    hr = r.get("heart_rate") or {}
    beats = r.get("beats", {})
    st.markdown(readouts([
        ("priority", tag(r["priority"])),
        ("beats labelled", f"{sum(v for k, v in beats.items() if k in 'NSVF'):,}"),
        ("ventricular burden", f"{r.get('v_burden_pct', 0):.1f}%"),
        ("not sure (?)", f"{r.get('unsure_pct', 0):.1f}%"),
        ("heart rate, median", f"{hr['median']} bpm" if hr.get("median") else "–"),
    ]), unsafe_allow_html=True)
    st.markdown("**Why this priority**")
    for reason in r.get("reasons", []):
        st.markdown(f"- {reason}")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**The report as the doctor reads it**")
        st.code(run.text, language=None, wrap_lines=True)
    with right:
        st.markdown("**Alerts raised by the agents**")
        if not run.alerts:
            st.markdown(note("No alerts in this recording."), unsafe_allow_html=True)
            return
        counts = Counter((a["agent"], a["level"]) for a in run.alerts)
        severity = {"urgent": 0, "review": 1, "info": 2}
        table = pd.DataFrame([{"agent": AGENT_TITLES.get(a, a), "level": lvl, "alerts": n}
                              for (a, lvl), n in sorted(counts.items(), key=lambda x: (severity.get(x[0][1], 3),
                                                                                       -x[1]))])
        st.dataframe(table, hide_index=True, width="stretch")
