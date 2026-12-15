"""Demo mode: the agents explained one at a time on a real window, and the recording replayed as if it streamed.

Every agent step marks one box of the diagram and says, in two parts, what that agent does in general and what it did in
the window on screen. The numbers in the general part come from the agents' own modules, so the text follows the
code if a threshold changes.
"""
from collections import Counter

import numpy as np
from dash import html

from cardiactwin import data
from cardiactwin.agents import clinical, detection, prediction, signal_monitoring as sm, twin_agent as ta
from cardiactwin.agents.orchestrator import WINDOW_S
from . import figures, interpretation, review
from .diagram import TITLES

STEPS = ["overview", "wearable", "signal", "twin", "detection", "prediction", "clinical", "clinician"]
STEP_TITLES = {"overview": "How it works", **TITLES}
SPEEDS = {"5": 2000, "10": 1000, "20": 500}   # replay speed, times real time: milliseconds per 10 s window
ORDER = " → ".join(TITLES[k] for k in ("signal", "twin", "detection", "prediction", "clinical"))

GENERAL = {
    "overview": [
        "The recording is replayed in 10-second windows. In each window the five agents run in a fixed order on "
        "a shared patient state; each agent writes only its own fields.",
        "Step through the agents, or press Play to replay the recording.",
    ],
    "wearable": [
        f"Lead MLII at {data.FS} Hz, in 10-second windows. Beat positions are the R peaks from the database "
        "annotations.",
        "Recordings are DS2 test patients, not used in training.",
    ],
    "signal": [
        "Band-pass filter, then a denoising autoencoder. Quality is the share of beats matching one of the "
        f"window's two beat templates (correlation above {sm.CORR_MIN:g}); regular ectopic beats form the second "
        "template.",
        f"Below quality {sm.Q_REJECT:g} the window is rejected and Twin, Detection and Prediction skip it.",
    ],
    "twin": [
        f"McSharry ECG model fitted to the patient's first {ta.CALIB_S / 60:.0f} minutes. Each later beat gets a "
        "deviation score scaled by the patient's usual variation, about 1 for a typical beat.",
        f"Updated from beats labelled normal with probability {ta.P_NORMAL:g} or more; refitted when a CUSUM "
        "detects drift.",
    ],
    "detection": [
        "Gradient-boosted trees trained on DS1 label each beat N, S, V or F from timing, shape, the patient's "
        "recent beats and, once fitted, the twin deviation score.",
        f"Top probability below TAU = {detection.TAU:g}: labelled ?. A run of {detection.RUN_MIN} or more V beats "
        "is urgent, a couplet or bigeminy is review, isolated V beats are info.",
    ],
    "prediction": [
        "Ridge autoregression trained on DS1 forecasts the next minute's mean heart rate from the last 20 RR "
        "intervals. The buffer resets after a rejected window.",
        f"Outside {prediction.HR_LOW:g}-{prediction.HR_HIGH:g} bpm: review. Outside "
        f"{prediction.HR_URGENT_LOW:g}-{prediction.HR_URGENT_HIGH:g} bpm: urgent.",
    ],
    "clinical": [
        "Collects the alerts and writes the report at the end of the recording. Priority: urgent after any urgent "
        f"alert; review after a review alert, V beats at {clinical.V_BURDEN_REVIEW_PCT:g}% or more, unsure beats at "
        f"{clinical.UNSURE_REVIEW_PCT:g}% or more, or rejected windows at {clinical.REJECTED_REVIEW_PCT:g}% or more; "
        "otherwise routine.",
        "An optional language model rewrites the facts as a short summary, withheld if it omits the priority or "
        "adds a number.",
    ],
    "clinician": [
        "Reads the summary and the facts, checks the flagged events on the strip, and decides.",
    ],
}


def alerts_until(run, s) -> list[dict]:
    return [a for a in run.alerts if a["t"] <= s.t_end]


def _facts(rows: list[tuple[str, str]]) -> html.Dl:
    return html.Dl([html.Div([html.Dt(k), html.Dd(v)]) for k, v in rows], className="facts")


def _reasons(s, agent: str) -> list:
    items = [html.Li([html.B(d["action"]), f": {d['reason']}"]) for d in s.decisions if d["agent"] == agent]
    return [html.Ul(items, className="step-log")] if items else []


def _skipped(s) -> list:
    return [html.P("Skipped: Signal Monitoring rejected this window.", className="step-skip")]


def now_text(key: str, run, w: int) -> list:
    """What the agent of this step did in window `w`."""
    s = run.windows[w]
    n = len(run.windows)
    if key == "overview":
        return [_facts([("Recording", f"record {run.record} · MIT-BIH test patient"),
                        ("Length", f"{run.minutes:.1f} min · {n} windows of 10 s"),
                        ("Order in every window", ORDER),
                        ("On screen", f"window {w + 1} of {n} · {figures.window_caption(s)}")])]
    if key == "wearable":
        st = review.strip(s, cleaned=False)
        return [_facts([("Window", f"{w + 1} of {n} · {figures.window_caption(s)}"),
                        ("Samples", f"{10 * data.FS:,} at {data.FS} Hz"),
                        ("Beats", str(len(st["beat_t"])))])]
    if key == "signal":
        method = (s.extra.get("signal") or {}).get("method") or "band-pass"
        quality = "not scored" if s.quality is None else f"{s.quality:.2f} (rejected below {sm.Q_REJECT:g})"
        return [_facts([("Quality", quality), ("Cleaning", method),
                        ("Decision", "accepted" if s.usable else "rejected")])] \
            + _reasons(s, "signal")
    if key in ("twin", "detection", "prediction") and not s.usable:
        return _skipped(s)
    if key == "twin":
        refits = sum(1 for d in run.log if d["agent"] == "twin" and d["action"] in ("calibrate", "recalibrate")
                     and d["t"] <= s.t_end)
        rows = [("Status", s.twin_status), ("Fits so far", str(refits))]
        if s.deviation is not None and len(s.deviation):
            i = int(s.deviation.argmax())
            rows += [("Median deviation", f"{float(np.median(s.deviation)):.2f}"),
                     ("Furthest beat", f"beat {i + 1} ({s.labels[i]}), deviation {s.deviation[i]:.2f}")]
        return [_facts(rows)] + _reasons(s, "twin")
    if key == "detection":
        counts = Counter(s.labels)
        rows = [("Labels", " · ".join(f"{k} {counts[k]}" for k in "NSVF?" if counts[k]) or "no beats"),
                ("Not sure (?)", f"{counts['?']} below TAU {detection.TAU:g}")]
        return [_facts(rows)] + _reasons(s, "detection")
    if key == "prediction":
        f = s.forecast
        if not f:
            return [_facts([("Forecast", "waiting for 20 consecutive RR intervals")])]
        nxt = f["hr_next_min"]
        if nxt < prediction.HR_URGENT_LOW or nxt > prediction.HR_URGENT_HIGH:
            check = "outside the urgent limits"
        elif nxt < prediction.HR_LOW or nxt > prediction.HR_HIGH:
            check = "outside the normal range: review"
        else:
            check = f"inside {prediction.HR_LOW:g}-{prediction.HR_HIGH:g} bpm"
        return [_facts([("Heart rate now", f"{f['hr_now']:.0f} bpm"), ("Next minute", f"{nxt:.0f} bpm"),
                        ("Range check", check)])] + _reasons(s, "prediction")
    if key == "clinical":
        so_far = Counter(a["level"] for a in alerts_until(run, s))
        last = w == n - 1
        rows = [("Alerts so far", " · ".join(f"{so_far[k]} {k}" for k in ("urgent", "review", "info")
                                             if so_far.get(k)) or "none"),
                ("Alerts in this window", str(len(s.alerts))),
                ("Priority", run.report["priority"].upper() if last else "at the end of the recording")]
        out = [_facts(rows)]
        if last:
            out += [html.H3(f"Why {run.report['priority']}"),
                    html.Ul([html.Li(r) for r in run.report["reasons"]], className="step-log")]
        return out
    return [_facts([("Window on screen", f"{w + 1} of {n} · {figures.window_caption(s)}"),
                    ("Report priority", run.report["priority"].upper())])]


def _alert_rows(alerts: list[dict]) -> html.Table:
    # an alert is stamped at the end of its window; shown at the window's start, as in the Review events table
    body = [html.Tr([html.Td(review.mmss(a["t"] - WINDOW_S), className="mono"),
                     html.Td(a["level"], className=f"prio prio-{a['level']}"),
                     html.Td(TITLES.get(a["agent"], a["agent"])), html.Td(a["text"])]) for a in alerts]
    return html.Table([html.Thead(html.Tr([html.Th("Time"), html.Th("Level"), html.Th("Agent"), html.Th("Alert")])),
                       html.Tbody(body)], className="alert-table")


def visual(key: str, run, w: int) -> dict:
    """What the step shows on the right: an ECG strip, a chart, and/or a panel of text (None: not shown)."""
    s = run.windows[w]
    clean = review.strip(s, cleaned=True)
    out = {"strip": None, "chart": None, "panel": None, "caption": ""}
    if key == "overview":
        out.update(strip=figures.ecg_strip(clean, show_truth=False),
                   caption="Cleaned signal with Detection's labels.")
    elif key == "wearable":
        out.update(strip=figures.ecg_strip(review.strip(s, cleaned=False), show_truth=False, labels=False),
                   caption="Raw signal; marks above are the beat positions.")
    elif key == "signal":
        raw = review.strip(s, cleaned=False)
        if clean["cleaned"]:
            out.update(strip=figures.ecg_strip(clean, show_truth=False, under=raw, labels=False),
                       caption="Grey: raw. Black: cleaned.")
        else:
            out.update(strip=figures.ecg_strip(raw, show_truth=False, labels=False),
                       caption="Raw signal.")
    elif key == "twin":
        out.update(chart=figures.twin_view(s),
                   caption="Deviation from the twin per beat.")
    elif key == "detection":
        out.update(strip=figures.ecg_strip(clean, show_truth=True), chart=figures.confidence_view(s),
                   caption="Above: predicted label. Below: reference label, not seen by the agent. Bars: "
                           "confidence.")
    elif key == "prediction":
        out.update(chart=figures.forecast_view(run, w),
                   caption="Last 5 minutes and the next-minute forecast. Yellow dotted: review limits. Red "
                           "dashed: urgent limits.")
    elif key == "clinical":
        alerts = alerts_until(run, s)[::-1][:12]
        out.update(panel=_alert_rows(alerts) if alerts else html.P("No alerts so far.", className="step-skip"),
                   caption="Latest alerts, newest first.")
    else:
        out.update(panel=html.Div([interpretation.summary_block(run.record),
                                   html.Div(interpretation.facts_block(run), className="report-text")]))
    return out
