"""Run the multi-agent system on one record and keep what every agent did in every window, for the UI.

The agents run exactly as in scripts/run_agents.py (same orchestrator, same order); this module only takes
a snapshot of the shared patient state after each 10 s window. Finished runs are cached in
outputs/ui_cache/ so the interface opens them instantly the next time.
"""
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from cardiactwin import data
from cardiactwin.agents import PatientState, default_agents, step_window
from cardiactwin.agents.clinical import ClinicalAgent
from cardiactwin.agents.orchestrator import WINDOW_S, replay

CACHE_DIR = data.APP_DIR / "outputs" / "ui_cache"
CACHE_VERSION = 1  # raise when WindowSnap changes, so old cached runs are not loaded


@dataclass
class WindowSnap:
    """The shared patient state after one window, plus what each agent decided in it."""
    index: int
    t_start: float
    t_end: float
    start: int                       # sample index of signal[0] in the record
    signal: np.ndarray               # raw MLII in mV, with the margins the orchestrator adds
    r_peaks: np.ndarray              # beat positions in `signal`
    rr: np.ndarray                   # (n_beats, 3): previous, next and local mean RR (s)
    usable: bool
    quality: float | None
    beats: np.ndarray                # (n_beats, 252) cleaned beats
    deviation: np.ndarray | None
    twin_status: str
    labels: list[str]
    probs: np.ndarray                # (n_beats, 4): N, S, V, F
    forecast: dict | None
    truth: list[str]                 # the cardiologists' labels, for evaluation only
    decisions: list[dict]            # log entries written during this window
    alerts: list[dict]               # alerts raised during this window
    twin: dict = field(default_factory=dict)   # the twin's beat, sigma and CUSUM after this window
    extra: dict = field(default_factory=dict)  # agent.snapshot() of every agent that offers one, by name


@dataclass
class Run:
    record: int
    windows: list[WindowSnap]
    report: dict
    text: str
    log: list[dict]
    alerts: list[dict]
    agents: list[str]
    version: int = CACHE_VERSION

    @property
    def minutes(self) -> float:
        return self.windows[-1].t_end / 60 if self.windows else 0.0


def cached(record: int) -> Run | None:
    path = CACHE_DIR / f"{record}.pkl"
    if not path.exists():
        return None
    try:
        run = pickle.loads(path.read_bytes())
    except Exception:  # an older format or a half-written file: run again
        return None
    return run if getattr(run, "version", 0) == CACHE_VERSION else None


def _copy(x, dtype=np.float32):
    return None if x is None else np.array(x, dtype=dtype, copy=True)


def record_run(record: int, progress: Callable[[float, str], None] | None = None) -> Run:
    """Run all agents on one record, window by window, and keep a snapshot of each window."""
    agents = default_agents()
    state = PatientState(record)
    n_windows = int(np.ceil(len(data.load_signal(record)) / data.FS / WINDOW_S))
    windows: list[WindowSnap] = []
    for k, (window, truth) in enumerate(replay(record)):
        n_log, n_alerts = len(state.log), len(state.alerts)
        step_window(state, window, agents)
        twin = next((a for a in agents if a.name == "twin"), None)
        windows.append(WindowSnap(
            index=k, t_start=window.t_start, t_end=window.t_end, start=window.start,
            signal=_copy(window.signal), r_peaks=np.array(window.r_peaks), rr=_copy(window.rr),
            usable=state.usable, quality=state.quality, beats=_copy(state.beats),
            deviation=_copy(state.deviation), twin_status=state.twin_status, labels=list(state.labels),
            probs=_copy(state.probs), forecast=dict(state.forecast) if state.forecast else None,
            truth=[str(x) for x in truth], decisions=[dict(d) for d in state.log[n_log:]],
            alerts=[dict(a) for a in state.alerts[n_alerts:]],
            twin={"beat": _copy(getattr(twin, "twin_beat", None)), "sigma": getattr(twin, "sigma", None),
                  "cusum": getattr(twin, "cusum", None)} if twin is not None else {},
            extra={a.name: a.snapshot() for a in agents if callable(getattr(a, "snapshot", None))},
        ))
        if progress is not None:
            progress(min((k + 1) / n_windows, 1.0), f"window {k + 1} of {n_windows}")
    clinical = next(a for a in agents if isinstance(a, ClinicalAgent))
    report = clinical.report(state)
    run = Run(record=record, windows=windows, report=dict(report), text=clinical.explain(report),
              log=[dict(d) for d in state.log], alerts=[dict(a) for a in state.alerts],
              agents=[a.name for a in agents])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{record}.pkl").write_bytes(pickle.dumps(run))
    return run


def episodes(run: Run) -> list[tuple[int, str]]:
    """Alerts to look at (urgent, review) and rejected windows, as (first window, label). The same alert in
    consecutive windows is one entry, so a rhythm that lasts minutes (bigeminy is flagged in every window it is
    seen) or a stretch of noise does not flood the list."""
    hits: dict[tuple[str, str], list[int]] = {}
    for s in run.windows:
        for a in s.alerts:
            if a["level"] in ("urgent", "review"):
                hits.setdefault((a["level"], a["text"]), []).append(s.index)
        if (s.extra.get("signal") or {}).get("method") == "rejected":
            hits.setdefault(("signal", "window rejected"), []).append(s.index)
    out = []
    for (kind, text), found in hits.items():
        found = sorted(set(found))
        spans = [[found[0], found[0]]]
        for i in found[1:]:
            if i == spans[-1][1] + 1:
                spans[-1][1] = i
            else:
                spans.append([i, i])
        for a, b in spans:
            t0, t1 = run.windows[a].t_start / 60, run.windows[b].t_end / 60
            out.append((a, f"{t0:05.2f} min · {kind} · {text}" if a == b else
                        f"{t0:05.2f}–{t1:05.2f} min · {kind} · {text} ({b - a + 1} windows)"))
    return sorted(out)
