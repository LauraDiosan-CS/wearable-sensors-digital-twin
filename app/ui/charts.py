"""Altair charts shared by the panels: one chart theme (paper, Plex fonts, hairline grid) and the ECG strip.

Panels show charts with show(chart), which keeps this theme instead of Streamlit's default one.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cardiactwin import data

from .theme import CLASS_COLORS, CLASS_NAMES, INK, MUTED, PAPER, RULE, TOKENS

LABEL_ORDER = ["N", "S", "V", "F", "?", "-"]
# legend text for the two codes that are not beat classes
LEGEND_LABELS = "datum.label == '?' ? '? not sure' : datum.label == '-' ? '- signal rejected' : datum.label"


@alt.theme.register("cardiactwin", enable=True)
def _theme() -> alt.theme.ThemeConfig:
    return {"config": {
        "background": PAPER,
        "view": {"stroke": None},
        "font": "IBM Plex Sans",
        "axisX": {"labelAngle": 0},  # category labels (N, S, V, beat numbers) stay upright
        "axis": {"labelFont": "IBM Plex Mono", "labelFontSize": 10, "labelColor": MUTED,
                 "titleFont": "IBM Plex Sans Condensed", "titleFontSize": 11, "titleFontWeight": 500,
                 "titleColor": MUTED, "gridColor": RULE, "gridWidth": 0.6, "domainColor": INK, "tickColor": INK},
        "legend": {"labelFont": "IBM Plex Mono", "labelFontSize": 10, "labelColor": INK, "symbolStrokeWidth": 2,
                   "titleFont": "IBM Plex Sans Condensed", "titleFontSize": 11, "titleColor": MUTED},
        "title": {"font": "IBM Plex Sans Condensed", "fontSize": 13, "fontWeight": 600, "color": INK,
                  "anchor": "start", "offset": 10},
        "text": {"font": "IBM Plex Mono"},
    }}


def show(chart, height: int | None = None) -> None:
    """Render with the CardiacTwin chart theme at the full width of the column."""
    st.altair_chart(chart.properties(height=height) if height else chart, theme=None, width="stretch")


def label_scale(labels) -> alt.Scale:
    present = [x for x in LABEL_ORDER if x in set(labels)]
    return alt.Scale(domain=present, range=[CLASS_COLORS[x] for x in present])


def beats_frame(snap) -> pd.DataFrame:
    """One row per beat of a window: time, label, truth, top probability, deviation."""
    n = len(snap.r_peaks)
    labels = snap.labels if snap.usable and len(snap.labels) == n else ["-"] * n
    probs = snap.probs if len(snap.probs) == n else np.full((n, 4), np.nan)
    return pd.DataFrame({
        "beat": np.arange(n),
        "t": (snap.start + snap.r_peaks) / data.FS,
        "label": labels,
        "label_name": [CLASS_NAMES[x] for x in labels],
        "truth": snap.truth[:n],
        "confidence": np.round(np.nanmax(probs, axis=1), 3) if n else [],
        "deviation": np.round(snap.deviation, 2) if snap.deviation is not None else np.full(n, np.nan),
    })


def _paper_grid(t0: float, t1: float, lo: float, hi: float, xs: alt.Scale, ys: alt.Scale) -> alt.LayerChart:
    """ECG paper: minor squares of 0.04 s x 0.1 mV, major squares of 0.2 s x 0.5 mV."""
    def rules(step, axis, color, width):
        start, stop = (t0, t1) if axis == "x" else (lo, hi)
        values = np.arange(np.ceil(start / step) * step, stop + 1e-9, step)
        df = pd.DataFrame({"v": np.round(values, 4)})
        enc = {"x": alt.X("v:Q", scale=xs)} if axis == "x" else {"y": alt.Y("v:Q", scale=ys)}
        return alt.Chart(df).mark_rule(color=color, strokeWidth=width).encode(**enc)
    return alt.layer(rules(0.04, "x", TOKENS["grid-minor"], 0.5), rules(0.1, "y", TOKENS["grid-minor"], 0.5),
                     rules(0.2, "x", TOKENS["grid"], 0.9), rules(0.5, "y", TOKENS["grid"], 0.9))


def ecg_strip(snap, height: int = 240) -> alt.LayerChart:
    """The window's ECG (band-passed for display) on ECG paper, every beat marked in its label's colour."""
    sig = data.bandpass(np.asarray(snap.signal, dtype=float))
    t = (snap.start + np.arange(len(sig))) / data.FS
    keep = (t >= snap.t_start) & (t < snap.t_end)
    ecg = pd.DataFrame({"t": t[keep], "mV": sig[keep]})
    beats = beats_frame(snap)
    lo = float(np.floor((ecg["mV"].min() if len(ecg) else -1) / 0.5) * 0.5)
    top = float(ecg["mV"].max()) if len(ecg) else 1.0
    hi = float(np.ceil((top + 0.6) / 0.5) * 0.5)
    # every layer gets the same scales: a layer with a bare "t:Q" would add 0 to the time axis (Vega-Lite's
    # zero=True default) and squeeze every window but the first against the right edge
    xs = alt.Scale(domain=[snap.t_start, snap.t_end], nice=False, zero=False)
    ys = alt.Scale(domain=[lo, hi], nice=False, zero=False)
    x = alt.X("t:Q", title="time in the recording (s)", scale=xs, axis=alt.Axis(grid=False, tickCount=10))
    y = alt.Y("mV:Q", title="mV", scale=ys, axis=alt.Axis(grid=False))
    line = alt.Chart(ecg).mark_line(strokeWidth=1.3, color=INK).encode(x=x, y=y)
    layers = [_paper_grid(snap.t_start, snap.t_end, lo, hi, xs, ys), line]
    if not beats.empty:
        beats["y"] = hi - 0.25
        marks = alt.Chart(beats).mark_point(shape="square", filled=True, size=70, opacity=1).encode(
            x=alt.X("t:Q", scale=xs), y=alt.Y("y:Q", scale=ys),
            color=alt.Color("label:N", scale=label_scale(beats["label"]),
                            legend=alt.Legend(title="beat label", orient="top", direction="horizontal",
                                              labelExpr=LEGEND_LABELS)),
            tooltip=[alt.Tooltip("t:Q", format=".2f", title="time (s)"),
                     alt.Tooltip("label_name:N", title="agent label"), alt.Tooltip("truth:N", title="cardiologists"),
                     alt.Tooltip("confidence:Q", title="top probability"),
                     alt.Tooltip("deviation:Q", title="deviation score")])
        letters = alt.Chart(beats).mark_text(dx=11, fontSize=11, fontWeight=600, color=INK, align="left").encode(
            x=alt.X("t:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="label:N")
        layers += [marks, letters]
    return alt.layer(*layers).properties(height=height)


def per_window_frame(run, value) -> pd.DataFrame:
    """One row per window with t (window start, minutes) and the value value(snap) (NaN when missing)."""
    rows = [{"t": s.t_start / 60, "window": s.index, "value": value(s)} for s in run.windows]
    return pd.DataFrame(rows)
