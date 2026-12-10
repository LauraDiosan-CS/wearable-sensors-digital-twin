"""Decision log panel: every decision every agent made, with its reason."""
import pandas as pd
import streamlit as st

from ..theme import AGENT_TITLES

TITLE = "Decision log"
ORDER = 70
SHORT = {"signal": "Signal", "twin": "Twin", "detection": "Detection", "prediction": "Prediction",
         "clinical": "Clinical"}


def render(run, w: int) -> None:
    snap = run.windows[w]
    st.markdown("Every agent writes each decision to a shared log with the time and the reason. This is the "
                "audit trail: it shows afterwards why the system reported what it did.")
    left, right = st.columns([1, 4], vertical_alignment="bottom")
    with left:
        only_window = st.checkbox("only this window", value=True)
    with right:
        agents = st.multiselect("agents", list(AGENT_TITLES), default=list(AGENT_TITLES),
                                format_func=lambda a: SHORT[a])  # short names: the chips cut long ones
    rows = snap.decisions if only_window else run.log
    table = pd.DataFrame([{"time (s)": round(d["t"]), "agent": AGENT_TITLES.get(d["agent"], d["agent"]),
                           "action": d["action"], "reason": d["reason"]}
                          for d in rows if d["agent"] in agents])
    st.caption(f"{len(table)} decisions" + (f" in the window {snap.t_start:.0f}–{snap.t_end:.0f} s"
                                             if only_window else " in the whole recording"))
    if not table.empty:
        st.dataframe(table, hide_index=True, width="stretch", height=min(420, 35 * (len(table) + 1) + 3),
                     column_config={"time (s)": st.column_config.NumberColumn(width="small"),
                                    "agent": st.column_config.TextColumn(width="medium"),
                                    "action": st.column_config.TextColumn(width="small"),
                                    "reason": st.column_config.TextColumn(width="large")})
