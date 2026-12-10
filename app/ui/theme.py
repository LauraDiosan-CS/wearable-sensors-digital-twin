"""Design tokens, page style and small HTML helpers shared by all panels.

Direction: an ECG chart, not a dashboard template. Warm chart paper, ink-black type, the ECG drawn on real
ECG grid paper, square edges and hairline rules instead of cards, mono digits for every reading. Every colour
and font is a token defined here once; the CSS variables and the chart theme are both generated from it.
Status colours (urgent, review, routine) are only used for priorities and alerts, always with a text label.
"""
import html

import streamlit as st

TOKENS = {
    "paper": "#f8f4ef",       # warm chart paper
    "paper-2": "#efe8e1",     # sidebar, hatching
    "ink": "#1d1a17",         # warm near-black: text, rules, the ECG trace
    "ink-2": "#6b625a",       # secondary text
    "rule": "#d9cfc6",        # hairlines
    "grid": "#eab8b2",        # ECG paper, major squares (0.2 s, 0.5 mV)
    "grid-minor": "#f4dcd8",  # ECG paper, minor squares (0.04 s, 0.1 mV)
    "focus": "#1f5fbf",       # interactive focus and the feedback arrow
    "urgent": "#b42323",
    "review": "#8f5a00",
    "routine": "#2b6e2e",
    "info": "#6b625a",
}
FONTS = {
    "sans": '"IBM Plex Sans", "Segoe UI", sans-serif',
    "cond": '"IBM Plex Sans Condensed", "Arial Narrow", sans-serif',
    "mono": '"IBM Plex Mono", ui-monospace, Consolas, monospace',
}
CLASS_COLORS = {"N": "#257de0", "S": "#f47230", "V": "#00b894", "F": "#f2a600", "?": "#8b95a1", "-": "#cfc5bb"}
CLASS_NAMES = {"N": "normal", "S": "supraventricular", "V": "ventricular", "F": "fusion", "?": "not sure",
               "-": "signal rejected"}
AGENT_TITLES = {"signal": "Signal Monitoring", "twin": "Twin Calibration", "detection": "Arrhythmia Detection",
                "prediction": "Physiological Prediction", "clinical": "Clinical Recommendation"}
STATUS = {k: (TOKENS[k], k.upper()) for k in ("urgent", "review", "routine", "info")}
PAPER, INK, MUTED, RULE = TOKENS["paper"], TOKENS["ink"], TOKENS["ink-2"], TOKENS["rule"]

_FONT_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600"
             "&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap")
_VARS = "".join(f"--{k}: {v};" for k, v in TOKENS.items()) + "".join(f"--font-{k}: {v};" for k, v in FONTS.items())

CSS = f"""
<style>
@import url('{_FONT_URL}');
:root {{ {_VARS} }}
html, body {{ overflow-x: clip; }}
.stApp {{ background: var(--paper); }}
.block-container {{ padding-top: 3.4rem; max-width: 1440px; }}
section[data-testid="stSidebar"] {{ background: var(--paper-2); border-right: 1px solid var(--rule); }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family: var(--font-cond); letter-spacing: -0.005em; }}

.ct-mast {{ display: flex; flex-wrap: wrap; gap: .4rem 1.5rem; align-items: baseline; justify-content: space-between;
           border-bottom: 3px double var(--ink); padding-bottom: .45rem; margin-bottom: .2rem; }}
.ct-mast .t {{ font-family: var(--font-cond); font-weight: 700; font-size: 2.5rem; line-height: 1; color: var(--ink); }}
.ct-mast .s {{ font-family: var(--font-mono); font-size: .8rem; color: var(--ink-2); }}

.ct-readouts {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); border-bottom: 1px solid var(--rule);
               margin-bottom: 1.2rem; }}
.ct-readout {{ padding: .55rem .8rem .6rem; border-left: 1px solid var(--rule); min-width: 0; }}
.ct-readout:first-child {{ border-left: none; padding-left: 0; }}
.ct-readout .v {{ font-family: var(--font-mono); font-size: 1.55rem; font-weight: 500; color: var(--ink);
                  font-variant-numeric: tabular-nums; line-height: 1.2; overflow-wrap: anywhere; }}
.ct-readout .k, .ct-col .a, .ct-label {{ font-family: var(--font-cond); text-transform: uppercase; letter-spacing: .08em;
                  font-size: .72rem; color: var(--ink-2); }}

.ct-tag {{ display: inline-block; font-family: var(--font-mono); font-size: .76rem; font-weight: 600;
           letter-spacing: .06em; padding: .08rem .45rem; color: var(--paper); background: var(--level); }}

.ct-monitor {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); border-top: 2px solid var(--ink);
              border-bottom: 1px solid var(--rule); margin: .2rem 0 .6rem; }}
.ct-col {{ padding: .6rem .8rem .8rem; border-left: 1px solid var(--rule); min-width: 0; }}
.ct-col:first-child {{ border-left: none; padding-left: 0; }}
.ct-col .v {{ font-family: var(--font-mono); font-size: 1rem; font-weight: 500; color: var(--ink); margin: .3rem 0 .4rem;
             font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }}
.ct-col .r {{ font-size: .82rem; color: var(--ink-2); line-height: 1.38; overflow-wrap: anywhere; }}
.ct-col.off {{ background: repeating-linear-gradient(135deg, transparent 0 7px, var(--paper-2) 7px 9px); }}
.ct-col.off .v {{ color: var(--ink-2); }}

.ct-h {{ font-family: var(--font-cond); font-weight: 600; font-size: 1.3rem; color: var(--ink);
        margin: 1.4rem 0 .35rem; padding-top: .5rem; border-top: 1px solid var(--ink); }}
.ct-note {{ font-size: .85rem; color: var(--ink-2); max-width: 75ch; }}
.ct-alert {{ font-size: .9rem; margin: .15rem 0; }}
.ct-alert b {{ font-family: var(--font-cond); font-weight: 600; letter-spacing: .02em; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 0; border-bottom: 1px solid var(--ink); }}
.stTabs [data-baseweb="tab"] {{ font-family: var(--font-mono); text-transform: uppercase; letter-spacing: .06em;
                               font-size: .78rem; padding: .45rem .95rem; margin: 0; border: 1px solid transparent;
                               border-bottom: none; }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ background: var(--ink); color: var(--paper); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stButton button {{ font-family: var(--font-mono); text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }}
.stButton button:focus-visible {{ outline: 2px solid var(--focus); outline-offset: 2px; }}
.ct-diagram {{ overflow-x: auto; }}
@media (max-width: 900px) {{
  .ct-readouts {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .ct-monitor {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .ct-readout, .ct-col {{ border-left: none; padding-left: 0; border-top: 1px solid var(--rule); }}
  .ct-readouts {{ border-bottom: none; }}
}}
@media (max-width: 560px) {{
  .ct-readouts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .ct-monitor {{ grid-template-columns: minmax(0, 1fr); }}
  .ct-readout .v {{ font-size: 1.3rem; }}
  .ct-diagram svg {{ min-width: 860px; }}  /* the drawing scrolls sideways instead of shrinking to 3 px text */
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def tag(level: str) -> str:
    color, text = STATUS.get(level, STATUS["info"])
    return f'<span class="ct-tag" style="--level:{color}">{html.escape(text)}</span>'


def readout(label: str, value: str) -> str:
    return f'<div class="ct-readout"><div class="v">{value}</div><div class="k">{html.escape(label)}</div></div>'


def readouts(items: list[tuple[str, str]]) -> str:
    return '<div class="ct-readouts">' + "".join(readout(k, v) for k, v in items) + "</div>"


def monitor(columns: list[tuple[str, str, str, bool]]) -> str:
    """One column per agent: (agent, value, reason, skipped)."""
    cells = "".join(f'<div class="ct-col{" off" if off else ""}"><div class="a">{html.escape(a)}</div>'
                    f'<div class="v">{html.escape(v)}</div><div class="r">{html.escape(r)}</div></div>'
                    for a, v, r, off in columns)
    return f'<div class="ct-monitor">{cells}</div>'


def heading(text: str) -> str:
    return f'<div class="ct-h">{html.escape(text)}</div>'


def note(text: str) -> str:
    return f'<div class="ct-note">{text}</div>'
