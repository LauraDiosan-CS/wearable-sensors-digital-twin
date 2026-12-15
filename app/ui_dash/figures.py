"""Plotly figures: an ECG strip on standard paper, the heart rate of every window, and the demo's agent views."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cardiactwin import data
from cardiactwin.agents import detection, prediction
from .review import mmss, window_hr
from .tokens import BEAT_COLORS, BEAT_NAMES, FONT_MONO, FONT_SANS, PRIORITY_COLORS, hex_color

SPEED = 25.0      # mm/s: standard paper speed
GAIN = 10.0       # mm/mV: standard gain
CAL_S = 0.2       # width of the 1 mV calibration pulse
LEAD_IN = 0.5     # s of paper before the window, where the calibration pulse is drawn
MAX_SPAN_MV = 5.5  # mV of paper the strip shows (its box is 3.8 times as wide as high)


def _blank(height: int | None) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=height, autosize=height is None, margin=dict(l=0, r=0, t=0, b=0),
                      paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False, font=dict(family=FONT_SANS, size=12))
    return fig


def ecg_strip(strip: dict, show_truth: bool, under: dict | None = None, labels: bool = True) -> go.Figure:
    """10 s of ECG at 25 mm/s and 10 mm/mV: 1 mm lines every 0.04 s and 0.1 mV, 5 mm lines every 0.2 s and
    0.5 mV, a 1 mV calibration pulse at the start, and each beat's label above it (reference labels below).
    `under`: another strip of the same window drawn faintly beneath (the raw signal under the cleaned one)."""
    t0, t1 = strip["t0"], strip["t1"]
    fig = _blank(height=None)
    fig.update_layout(margin=dict(l=0, r=0, t=22, b=22 if show_truth else 6),
                      plot_bgcolor=hex_color("ecg-paper"), dragmode=False, hovermode=False)
    c0 = t0 - LEAD_IN + 0.05
    fig.add_trace(go.Scatter(x=[c0, c0 + 0.05, c0 + 0.05, c0 + 0.05 + CAL_S, c0 + 0.05 + CAL_S, c0 + 0.1 + CAL_S],
                             y=[0, 0, 1, 1, 0, 0], mode="lines",
                             line=dict(color=hex_color("ecg-trace"), width=1.2, shape="linear")))
    if under is not None:
        fig.add_trace(go.Scatter(x=under["t"], y=under["y"], mode="lines",
                                 line=dict(color=hex_color("ecg-under"), width=1.1)))
    fig.add_trace(go.Scatter(x=strip["t"], y=strip["y"], mode="lines",
                             line=dict(color=hex_color("ecg-trace"), width=1.2)))
    lo = min(-1.0, np.floor(np.percentile(strip["y"], 0.5) * 2) / 2 - 0.25) if len(strip["y"]) else -1.0
    hi = max(1.5, np.ceil(np.percentile(strip["y"], 99.5) * 2) / 2 + 0.25) if len(strip["y"]) else 1.5
    # at most MAX_SPAN_MV of paper height (what the strip's box holds): taller beats run off the edge, as on
    # paper, instead of the strip being drawn narrower
    lo = max(lo, hi - MAX_SPAN_MV)
    grid = dict(showgrid=True, gridcolor=hex_color("ecg-major"), gridwidth=1, zeroline=False,
                showticklabels=False, ticks="", fixedrange=True, showline=False)
    fig.update_xaxes(range=[t0 - LEAD_IN, t1], dtick=1 / SPEED * 5, tick0=0,
                     minor=dict(dtick=1 / SPEED, showgrid=True, gridcolor=hex_color("ecg-minor"), gridwidth=0.6),
                     constrain="domain", **grid)
    fig.update_yaxes(range=[lo, hi], dtick=5 / GAIN, tick0=0,
                     minor=dict(dtick=1 / GAIN, showgrid=True, gridcolor=hex_color("ecg-minor"), gridwidth=0.6),
                     # 1 mV spans GAIN/SPEED times the pixels of 1 s, so 10 mm/mV next to 25 mm/s at any width
                     scaleanchor="x", scaleratio=GAIN / SPEED, constrain="range", **grid)
    for x, label, ref in zip(strip["beat_t"], strip["labels"], strip["truth"]):
        if not labels:
            label = "|"   # the beat's position only: nothing has labelled it yet
        color = hex_color(BEAT_COLORS.get(label, "ink-3"))
        fig.add_annotation(x=x, y=1, yref="paper", yanchor="bottom", text=label, showarrow=False,
                           font=dict(family=FONT_MONO, size=13, color=color), hovertext=BEAT_NAMES.get(label, ""))
        if show_truth and ref:
            fig.add_annotation(x=x, y=0, yref="paper", yanchor="top", text=ref, showarrow=False,
                               font=dict(family=FONT_MONO, size=11, color=hex_color("ink-3")))
    return fig


def hr_trend(run, rows: list[dict], window: int, played: int | None = None, height: int = 220) -> go.Figure:
    """Mean heart rate of every 10 s window, with the events marked and the open window as a vertical rule.
    `played`: draw only the windows up to this one (the demo's replay), as if the rest had not arrived yet."""
    t = np.array([s.t_start / 60 for s in run.windows])
    hr = np.array([window_hr(s) or np.nan for s in run.windows])
    if played is not None:
        hr[played + 1:] = np.nan
        rows = [r for r in rows if r["window"] <= played]
    fig = _blank(height=height)
    fig.update_layout(margin=dict(l=44, r=8, t=18, b=30), plot_bgcolor=hex_color("panel"),
                      hoverlabel=dict(font=dict(family=FONT_MONO, size=12), bgcolor=hex_color("panel")))
    for s in run.windows[:None if played is None else played + 1]:
        if (s.extra.get("signal") or {}).get("method") == "rejected":
            fig.add_vrect(x0=s.t_start / 60, x1=s.t_end / 60, fillcolor=hex_color("rejected"), line_width=0,
                          layer="below")
    for limit, name in ((prediction.HR_LOW, "ink-3"), (prediction.HR_HIGH, "ink-3")):
        fig.add_hline(y=limit, line=dict(color=hex_color(name), width=1, dash="dot"), layer="below")
    fig.add_trace(go.Scatter(x=t, y=hr, mode="lines", line=dict(color=hex_color("ink"), width=1.4, shape="hv"),
                             customdata=np.arange(len(t)),
                             hovertemplate="%{x:.2f} min · %{y:.0f} bpm<extra></extra>"))
    for level in ("signal", "review", "urgent"):
        hits = [r for r in rows if r["priority"] == level]
        if not hits:
            continue
        xs = [r["t"] / 60 for r in hits]
        floor = np.nanmin(hr) if np.isfinite(hr).any() else 60.0
        ys = [hr[r["window"]] if not np.isnan(hr[r["window"]]) else floor for r in hits]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", customdata=[r["window"] for r in hits],
            marker=dict(symbol="square", size=9, color=hex_color(PRIORITY_COLORS[level]),
                        line=dict(color=hex_color("ink"), width=1)),
            text=[f"{r['time']} · {r['priority']} · {r['event']}" for r in hits],
            hovertemplate="%{text}<extra></extra>"))
    s = run.windows[window]
    fig.add_vrect(x0=s.t_start / 60, x1=s.t_end / 60, fillcolor=hex_color("focus"), opacity=0.18, line_width=0)
    finite = hr[np.isfinite(hr)]
    # a fixed 40-160 bpm scale, as on Holter trend plots, so recordings can be compared; wider only if needed
    lo = min(40.0, float(finite.min()) - 5) if len(finite) else 40.0
    hi = max(160.0, float(finite.max()) + 5) if len(finite) else 160.0
    axis = dict(showline=True, linecolor=hex_color("ink"), linewidth=1, ticks="outside", tickcolor=hex_color("ink"),
                ticklen=4, gridcolor=hex_color("rule"), zeroline=False, fixedrange=True,
                tickfont=dict(family=FONT_MONO, size=11, color=hex_color("ink-2")))
    fig.update_xaxes(range=[0, run.windows[-1].t_end / 60], title=None, ticksuffix=" min", **axis)
    fig.update_yaxes(range=[lo, hi], title=None, ticksuffix="", **axis)
    fig.add_annotation(x=0, y=1, xref="paper", yref="paper", xanchor="right", yanchor="bottom", showarrow=False,
                       text="bpm", font=dict(family=FONT_MONO, size=11, color=hex_color("ink-3")), xshift=-6)
    return fig


def window_caption(s) -> str:
    return f"{mmss(s.t_start)}–{mmss(s.t_end)}"


def _axes(fig: go.Figure, **kw) -> None:
    axis = dict(showline=True, linecolor=hex_color("ink"), linewidth=1, ticks="outside", tickcolor=hex_color("ink"),
                ticklen=4, gridcolor=hex_color("rule"), zeroline=False, fixedrange=True,
                tickfont=dict(family=FONT_MONO, size=11, color=hex_color("ink-2")),
                title_font=dict(family=FONT_SANS, size=12, color=hex_color("ink-2")))
    fig.update_xaxes(**axis, **kw)
    fig.update_yaxes(**axis, **kw)


def _message(text: str, height: int) -> go.Figure:
    fig = _blank(height=height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text=text, showarrow=False,
                       font=dict(family=FONT_SANS, size=14, color=hex_color("ink-2")))
    return fig


def twin_view(s, height: int = 300) -> go.Figure:
    """Left: this window's beats over the twin's beat. Right: each beat's deviation score (about 1 is typical)."""
    beat = s.twin.get("beat") if s.twin else None
    if not s.usable:
        return _message("Window rejected: the twin skipped it.", height)
    if beat is None or s.deviation is None or not len(s.beats):
        return _message("No twin yet: still collecting the first 5 minutes of beats to fit it.", height)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.1,
                        subplot_titles=("beats of this window over the twin (black)", "deviation score per beat"))
    ms = (np.arange(len(beat)) - data.PRE) / data.FS * 1000
    for b, label in zip(s.beats, s.labels):
        fig.add_trace(go.Scatter(x=ms, y=b, mode="lines", opacity=0.55, hoverinfo="skip",
                                 line=dict(color=hex_color(BEAT_COLORS.get(label, "ink-3")), width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=ms, y=beat, mode="lines", hoverinfo="skip",
                             line=dict(color=hex_color("ink"), width=2.6)), 1, 1)
    n = np.arange(1, len(s.deviation) + 1)
    fig.add_trace(go.Bar(x=n, y=s.deviation, marker=dict(color=[hex_color(BEAT_COLORS.get(x, "ink-3"))
                                                                for x in s.labels], line=dict(width=0)),
                         text=s.labels, hovertemplate="beat %{x} · %{text} · deviation %{y:.2f}<extra></extra>"),
                  1, 2)
    fig.add_hline(y=1, line=dict(color=hex_color("ink-2"), width=1, dash="dash"), row=1, col=2)
    fig.update_layout(height=height, margin=dict(l=44, r=8, t=30, b=40), bargap=0.25, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_SANS, size=12),
                      hoverlabel=dict(font=dict(family=FONT_MONO, size=12), bgcolor=hex_color("panel")))
    for a in fig.layout.annotations:
        a.font = dict(family=FONT_SANS, size=12, color=hex_color("ink-2"))
    _axes(fig)
    fig.update_xaxes(title_text="ms from the R peak", row=1, col=1)
    fig.update_yaxes(title_text="mV", row=1, col=1)
    fig.update_xaxes(title_text="beat in this window", dtick=1 if len(n) <= 10 else 5, tick0=0, row=1, col=2)
    return fig


def confidence_view(s, height: int = 230) -> go.Figure:
    """The detector's top class probability for every beat, coloured by its label, against TAU."""
    if not s.usable:
        return _message("Window rejected: Detection skipped it.", height)
    if not len(s.labels):
        return _message("No beats in this window.", height)
    top = s.probs.max(axis=1)
    n = np.arange(1, len(top) + 1)
    fig = _blank(height=height)
    fig.update_layout(margin=dict(l=44, r=8, t=30, b=40), bargap=0.25,
                      hoverlabel=dict(font=dict(family=FONT_MONO, size=12), bgcolor=hex_color("panel")))
    fig.add_trace(go.Bar(x=n, y=top, marker=dict(color=[hex_color(BEAT_COLORS.get(x, "ink-3")) for x in s.labels],
                                                 line=dict(width=0)),
                         text=s.labels, textposition="outside", cliponaxis=False,
                         textfont=dict(family=FONT_MONO, size=12, color=hex_color("ink")),
                         hovertemplate="beat %{x} · %{text} · probability %{y:.2f}<extra></extra>"))
    if detection.TAU is not None:
        fig.add_hline(y=detection.TAU, line=dict(color=hex_color("ink"), width=1, dash="dash"))
        fig.add_annotation(x=0, xref="paper", y=1, yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                           yshift=6, text=f"dashed line: TAU = {detection.TAU:g}; a beat below it is labelled ?",
                           font=dict(family=FONT_MONO, size=11, color=hex_color("ink-2")))
    _axes(fig)
    fig.update_yaxes(range=[0, 1.12], title_text="top probability", tickvals=[0, 0.25, 0.5, 0.75, 1])
    fig.update_xaxes(title_text="beat in this window", dtick=1 if len(n) <= 24 else 5)
    return fig


def forecast_view(run, window: int, height: int = 260) -> go.Figure:
    """Heart rate of the last minutes, the agent's heart rate now and its forecast for the next minute, against the
    review and urgent limits."""
    s = run.windows[window]
    t_end = s.t_end / 60
    lo_t = max(0.0, t_end - 5)
    ws = [w for w in run.windows[:window + 1] if w.t_start / 60 >= lo_t - 1e-9]
    t = [w.t_start / 60 for w in ws] + [t_end]
    hr = [window_hr(w) or np.nan for w in ws]
    hr = hr + [hr[-1]]
    fig = _blank(height=height)
    fig.update_layout(margin=dict(l=44, r=8, t=12, b=30),
                      hoverlabel=dict(font=dict(family=FONT_MONO, size=12), bgcolor=hex_color("panel")))
    for y, color, dash in ((prediction.HR_LOW, "alarm-medium-line", "dot"),
                           (prediction.HR_HIGH, "alarm-medium-line", "dot"),
                           (prediction.HR_URGENT_LOW, "alarm-high", "dash"),
                           (prediction.HR_URGENT_HIGH, "alarm-high", "dash")):
        fig.add_hline(y=y, line=dict(color=hex_color(color), width=1.4, dash=dash), layer="below")
    fig.add_trace(go.Scatter(x=t, y=hr, mode="lines", line=dict(color=hex_color("ink"), width=1.4, shape="hv"),
                             hovertemplate="%{x:.2f} min · %{y:.0f} bpm<extra></extra>"))
    f = s.forecast if s.usable else None
    if f:
        fig.add_trace(go.Scatter(x=[t_end, t_end + 1], y=[f["hr_now"], f["hr_next_min"]], mode="lines+markers",
                                 line=dict(color=hex_color("focus"), width=2, dash="dash"),
                                 marker=dict(symbol="square", size=[8, 11], color=hex_color("focus")),
                                 hovertemplate="%{y:.0f} bpm<extra></extra>"))
        fig.add_annotation(x=t_end + 1, y=f["hr_next_min"], text=f"{f['hr_next_min']:.0f} bpm", showarrow=False,
                           xanchor="right", yanchor="bottom", yshift=8,
                           font=dict(family=FONT_MONO, size=12, color=hex_color("focus")))
    fig.add_vline(x=t_end, line=dict(color=hex_color("ink-3"), width=1))
    _axes(fig)
    finite = [v for v in hr if np.isfinite(v)] + ([f["hr_now"], f["hr_next_min"]] if f else [])
    lo = min([30.0] + [v - 5 for v in finite])
    hi = max([140.0] + [v + 5 for v in finite])
    fig.update_xaxes(range=[lo_t, t_end + 1.15], ticksuffix=" min")
    fig.update_yaxes(range=[lo, hi], title_text="bpm")
    return fig

