"""CardiacTwin: watch the five agents work through a recording, window by window.

usage (from the app/ folder):  streamlit run ui/app.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from cardiactwin import data  # noqa: E402
from ui import panels, run as runs  # noqa: E402
from ui.charts import ecg_strip, show  # noqa: E402
from ui.diagram import details, pipeline_svg  # noqa: E402
from ui.theme import AGENT_TITLES, heading, inject_css, monitor, note, readouts, tag  # noqa: E402

st.set_page_config(page_title="CardiacTwin", page_icon=":material/monitor_heart:", layout="wide")
inject_css()

RECORDS = data.DS2  # the test patients: never used for training
INTRO = ("A recording is replayed in 10-second windows, as if it streamed from a wearable. For every window the "
         "five agents run in a fixed order and share one patient state. Pick a test patient and run the agents.")

with st.sidebar:
    st.markdown('<div class="ct-mast"><span class="t" style="font-size:1.6rem">CardiacTwin</span></div>',
                unsafe_allow_html=True)
    st.markdown(note("Cardiac digital twin from a single-lead ECG, run by five agents."), unsafe_allow_html=True)
    record = st.selectbox("Test patient (MIT-BIH record)", RECORDS, index=RECORDS.index(200))
    cached_run = runs.cached(record)
    go = st.button("Rerun agents" if cached_run else "Run agents", type="primary", width="stretch")
    st.markdown(note("A run takes about 15 seconds. Finished runs are kept and open instantly."),
                unsafe_allow_html=True)

key = f"run_{record}"
if go:
    bar = st.progress(0.0, text="starting the agents")
    st.session_state[key] = runs.record_run(record, progress=lambda f, msg: bar.progress(f, text=msg))
    st.rerun()  # draw the page again, so the sidebar button reads "Rerun agents" for the run just kept
elif key not in st.session_state and cached_run is not None:
    st.session_state[key] = cached_run
run = st.session_state.get(key)

if run is None:
    st.markdown('<div class="ct-mast"><span class="t">CardiacTwin</span>'
                '<span class="s">no recording loaded</span></div>', unsafe_allow_html=True)
    st.markdown(note(INTRO), unsafe_allow_html=True)
    st.markdown(f'<div class="ct-diagram">{pipeline_svg()}</div>', unsafe_allow_html=True)
    st.stop()

# ---- masthead and readouts -----------------------------------------------------------------------------
beats = sum(len(s.r_peaks) for s in run.windows)
levels = Counter(a["level"] for a in run.alerts)
st.markdown(f'<div class="ct-mast"><span class="t">CardiacTwin</span><span class="s">MIT-BIH record {run.record} · '
            f'{run.minutes:.1f} min · {len(run.windows)} windows of 10 s · test patient</span></div>',
            unsafe_allow_html=True)
st.markdown(readouts([
    ("beats", f"{beats:,}"),
    ("urgent alerts", str(levels.get("urgent", 0))),
    ("review alerts", str(levels.get("review", 0))),
    ("signal rejected", f"{run.report.get('signal_rejected_pct', 0):.1f}%"),
    ("priority of the report", tag(run.report["priority"])),
]), unsafe_allow_html=True)

# ---- choose a window ----------------------------------------------------------------------------------
n = len(run.windows)

events = runs.episodes(run)
if st.session_state.get("win_record") != record:
    st.session_state["win_record"] = record
    st.session_state["win"] = events[0][0] if events else min(31, n - 1)


def _jump() -> None:
    choice = st.session_state.get("jump")
    if choice is not None:
        st.session_state["win"] = choice[0]


left, right = st.columns([3, 2])
with left:
    st.select_slider("Window", options=list(range(n)), key="win",
                     format_func=lambda i: f"{run.windows[i].t_start / 60:05.2f} min")
with right:
    st.selectbox("Jump to an event", options=events, index=None, key="jump", on_change=_jump,
                 placeholder=f"{len(events)} events: alerts and rejected signal" if events else
                 "nothing to jump to: no alerts and no rejected signal",
                 format_func=lambda e: e[1])
w = st.session_state["win"]
snap = run.windows[w]
so_far = Counter(a["level"] for a in run.alerts if a["t"] <= snap.t_end)

# ---- the agents in this window ------------------------------------------------------------------------
st.markdown(heading(f"The agents at {snap.t_start:.0f}–{snap.t_end:.0f} s"), unsafe_allow_html=True)
st.markdown(f'<div class="ct-diagram">{pipeline_svg(snap, so_far)}</div>', unsafe_allow_html=True)
st.markdown(note("Solid arrows: data passed forward within the window. Dashed arrow: feedback, the twin learns "
                 "from beats the detector labelled normal with high confidence. Hatched: skipped this window."),
            unsafe_allow_html=True)
lines = details(snap, so_far)
reasons = {}
for d in snap.decisions:
    reasons.setdefault(d["agent"], f"{d['action']}: {d['reason']}")
st.markdown(monitor([
    (title, lines[name], "decides once the recording ends" if name == "clinical" else reasons.get(name, ""),
     not snap.usable and name in ("twin", "detection", "prediction"))
    for name, title in AGENT_TITLES.items()]), unsafe_allow_html=True)

show(ecg_strip(snap))
for a in snap.alerts:
    st.markdown(f'<div class="ct-alert">{tag(a["level"])} &nbsp;<b>{AGENT_TITLES.get(a["agent"], a["agent"])}</b>: '
                f'{a["text"]}</div>', unsafe_allow_html=True)

# ---- one tab per agent panel --------------------------------------------------------------------------
st.markdown(heading("Inside each agent"), unsafe_allow_html=True)
found = panels.discover()
for tab_, module in zip(st.tabs([m.TITLE for m in found]), found):
    with tab_:
        module.render(run, w)
