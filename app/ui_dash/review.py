"""What the review screen shows about one recording, taken from a finished run of the agents (ui/run.py).

Everything here is read from the run or from the MIT-BIH header: the screen shows no number that the agents
did not produce.
"""
from collections import Counter

import numpy as np
import wfdb

from cardiactwin import data
from cardiactwin.agents import llm
from cardiactwin.agents.clinical import SUMMARY_LABEL, ClinicalAgent
from ui.run import Run, WindowSnap, cached, record_run

_RUNS: dict[int, Run] = {}


def get_run(record: int) -> Run:
    """The run of all agents on this record: kept in memory, read from outputs/ui_cache or run now (~15 s)."""
    if record not in _RUNS:
        _RUNS[record] = cached(record) or record_run(record)
    return _RUNS[record]


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def patient(record: int) -> dict:
    """Age, sex and medication from the MIT-BIH header; None where the header does not say."""
    comments = wfdb.rdheader(str(data.DATA_DIR / "mitdb" / str(record))).comments
    words = comments[0].split() if comments else []
    age = int(words[0]) if words and words[0].isdigit() else None
    sex = {"M": "male", "F": "female"}.get(words[1] if len(words) > 1 else "")
    medication = comments[1].strip() if len(comments) > 1 and comments[1].strip() not in ("", "None") else None
    return {"age": age, "sex": sex, "medication": medication}


def window_hr(s: WindowSnap) -> float | None:
    """Mean heart rate of a usable window (bpm), as the Clinical agent computes it."""
    return float(60.0 / np.mean(s.rr[:, 0])) if s.usable and len(s.rr) else None


def summary(run: Run) -> list[tuple[str, list[tuple[str, str]]]]:
    """The summary page: groups of (label, value) rows."""
    report, windows = run.report, run.windows
    beats = Counter(report["beats"])
    hr = [(window_hr(s), s.t_start) for s in windows]
    hr = [(v, t) for v, t in hr if v is not None]
    lowest, highest = (min(hr), max(hr)) if hr else (None, None)
    texts = [a["text"] for a in run.alerts if a["agent"] == "detection"]
    runs = [int(t.split()[2]) for t in texts if t.startswith("run of")]
    isolated = sum(int(t.split()[0]) for t in texts if "isolated ventricular" in t)
    forecast = Counter(a["level"] for a in run.alerts if a["agent"] == "prediction")
    methods = Counter((s.extra.get("signal") or {}).get("method") for s in windows)
    labelled = sum(beats[c] for c in "NSVF")
    total = labelled + beats["?"] + beats["-"]

    def bpm(x):
        return f"{x[0]:.0f} bpm at {mmss(x[1])}" if x else "-"

    def share(count, pct):     # the report's rounded percentage; "<0.1%" rather than "0.0%" for a few beats
        return f"{count:,}  (<0.1%)" if count and not pct else f"{count:,}  ({pct}%)"
    return [
        ("Heart rate, 10 s windows", [
            ("Median", f"{report['heart_rate']['median']} bpm" if report["heart_rate"]["median"] else "-"),
            ("Lowest", bpm(lowest)),
            ("Highest", bpm(highest)),
        ]),
        ("Beats", [
            ("Total", f"{total:,}"),
            ("Normal (N)", f"{beats['N']:,}"),
            ("Supraventricular (S)", f"{beats['S']:,}"),
            ("Ventricular (V)", share(beats["V"], report["v_burden_pct"])),
            ("Fusion (F)", f"{beats['F']:,}"),
            ("Not sure (?)", share(beats["?"], report["unsure_pct"])),
            ("In rejected windows", f"{beats['-']:,}"),
        ]),
        ("Ventricular events", [
            ("Runs of 3 or more", f"{len(runs)}, longest {max(runs)} beats" if runs else "0"),
            ("Windows with a couplet", str(sum(t == "ventricular couplet" for t in texts))),
            ("Windows with bigeminy", str(sum(t == "ventricular bigeminy" for t in texts))),
            ("Isolated V beats", f"{isolated:,}"),
        ]),
        ("Heart-rate forecast", [
            ("Urgent alerts", str(forecast["urgent"])),
            ("Review alerts", str(forecast["review"])),
        ]),
        ("Signal and twin", [
            ("Windows rejected", f"{methods['rejected']} of {len(windows)}  ({report['signal_rejected_pct']}%)"),
            ("Windows denoised", f"{methods['autoencoder']} of {len(windows)}"),
            ("Twin", f"{report['twin_status']}, refitted {report['twin_refits']}x"),
        ]),
    ]


def events(run: Run) -> list[dict]:
    """Urgent and review alerts, and rejected windows, in time order. The same alert in consecutive windows
    is one row, so a rhythm that lasts minutes is not listed once per window."""
    hits: dict[tuple[str, str, str], list[int]] = {}
    for s in run.windows:
        for a in s.alerts:
            if a["level"] in ("urgent", "review"):
                hits.setdefault((a["level"], a["agent"], a["text"]), []).append(s.index)
        if (s.extra.get("signal") or {}).get("method") == "rejected":
            hits.setdefault(("signal", "signal", "window rejected, no usable signal"), []).append(s.index)
    rows = []
    for (level, agent, text), found in hits.items():
        found = sorted(set(found))
        spans = [[found[0], found[0]]]
        for i in found[1:]:
            if i == spans[-1][1] + 1:
                spans[-1][1] = i
            else:
                spans.append([i, i])
        for first, last in spans:
            s = run.windows[first]
            rows.append({"id": f"{level}-{agent}-{first}-{len(rows)}", "window": first, "time": mmss(s.t_start),
                         "t": s.t_start, "priority": level, "agent": agent, "event": text,
                         "length": f"{(last - first + 1) * 10} s" if last > first else ""})
    order = {"urgent": 0, "review": 1, "signal": 2}
    return sorted(rows, key=lambda r: (r["t"], order[r["priority"]]))


def first_window(rows: list[dict]) -> int:
    """The window to open first: the first urgent event, else the first review event, else the start."""
    for level in ("urgent", "review", "signal"):
        hit = next((r for r in rows if r["priority"] == level), None)
        if hit:
            return hit["window"]
    return 0


def strip(s: WindowSnap, cleaned: bool) -> dict:
    """One 10 s window as an ECG strip: time (s), signal (mV, median removed), beats with their labels."""
    signal = s.signal
    clean = (s.extra.get("signal") or {}).get("clean")
    used_clean = cleaned and clean is not None and len(clean) == len(signal)
    if used_clean:
        signal = clean
    t = (s.start + np.arange(len(signal))) / data.FS
    keep = (t >= s.t_start) & (t < s.t_end)
    t, y = t[keep], signal[keep] - np.median(signal[keep])
    n = len(s.r_peaks)
    beat_t = (s.start + np.asarray(s.r_peaks)) / data.FS
    labels = s.labels if s.usable and len(s.labels) == n else ["-"] * n
    truth = s.truth if len(s.truth) == n else [""] * n
    inside = (beat_t >= s.t_start) & (beat_t < s.t_end)
    return {"t": t, "y": y, "t0": s.t_start, "t1": s.t_end, "cleaned": used_clean,
            "beat_t": beat_t[inside], "labels": [x for x, k in zip(labels, inside) if k],
            "truth": [x for x, k in zip(truth, inside) if k]}


# ---- the language model's summary of the report (optional; see cardiactwin/agents/llm.py) ----

SUMMARIES: dict[int, dict] = {}   # record -> {"text", "problem", "model"}: written on request, kept while the app runs


def facts(run: Run) -> list[str]:
    """The report's lines of facts, as the Clinical agent writes them without a language model (no reasons)."""
    text = ClinicalAgent(llm=None).explain(run.report)
    return [line for line in text.splitlines() if line and not line.startswith("Reason:")]


def llm_summary(record: int) -> dict | None:
    """The language model's summary of this record's report: written on request here, written during the agents'
    run (if a model was configured then), or None. "text" is None when the answer failed the checks."""
    if record in SUMMARIES:
        return SUMMARIES[record]
    text = get_run(record).text
    if text.startswith(SUMMARY_LABEL):
        return {"text": text.split("\n\nFacts:")[0][len(SUMMARY_LABEL):].strip(), "problem": None,
                "model": "written during the agents' run"}
    return None


def write_llm_summary(record: int) -> dict:
    """Ask the configured language model for a summary of this record's report, check it, and keep the result."""
    model = llm.configured()
    text, problem = ClinicalAgent(llm=llm.from_environment()).summarise(get_run(record).report)
    SUMMARIES[record] = {"text": text, "problem": problem, "model": model}
    return SUMMARIES[record]
