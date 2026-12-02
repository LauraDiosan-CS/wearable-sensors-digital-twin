"""Experiment E2: abstention. The Detection agent labels a beat "?" when its top class probability is below
TAU. How many false ventricular alarms does that avoid, and what does it cost?

The whole system runs once on every DS2 record with abstention off, and the Detection agent's
probabilities are recorded. Each TAU is then applied to those probabilities afterwards. This gives exactly
what a rerun with that TAU would give: the only way labels feed back into the system is the Twin agent
learning from beats labelled N with probability >= 0.9, and for TAU <= 0.9 abstention never touches those.

usage: python scripts/exp_abstention.py   (run from the app/ folder, after train_agent_models.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cardiactwin import classify as cl, data  # noqa: E402
from cardiactwin.agents import default_agents, run_record  # noqa: E402
from cardiactwin.agents.detection import CLASSES, DetectionAgent  # noqa: E402
from cardiactwin.style import plt, save_fig, save_json  # noqa: E402

TAUS = [None, 0.6, 0.8]                                    # the table
CURVE = [round(t, 2) for t in np.arange(0.25, 0.951, 0.05)]  # the figure; 0.25 = never abstain (4 classes)
V = data.CLASSES.index("V")


class RecordingDetection(DetectionAgent):
    """The normal Detection agent with abstention off, keeping every window's probabilities."""

    def __init__(self) -> None:
        super().__init__(tau=None)
        self.windows: list[np.ndarray] = []

    def step(self, state) -> None:
        super().step(state)
        if len(state.beats):
            self.windows.append(state.probs.copy())


def run_all(records):
    """Probabilities (NaN for rejected beats), true labels and hours of signal over all records."""
    probs, truth, hours = [], [], 0.0
    for i, record in enumerate(records):
        agents = [RecordingDetection() if isinstance(a, DetectionAgent) else a for a in default_agents()]
        state, agents, true_labels = run_record(record, agents)
        recorder = next(a for a in agents if isinstance(a, RecordingDetection))
        rows = iter(np.concatenate(recorder.windows) if recorder.windows else [])
        probs.append(np.array([next(rows) if row["label"] != "-" else np.full(4, np.nan)
                               for row in state.beat_log]))
        truth.append(np.array([data.CLASSES.index(x) for x in true_labels]))
        hours += state.t / 3600
        print(f"[{i + 1}/{len(records)}] record {record}: {len(state.beat_log)} beats", flush=True)
    return np.concatenate(probs), np.concatenate(truth), hours


def evaluate(probs, truth, hours, tau):
    """Beat-level results for one TAU ("?" and rejected beats count as never correct)."""
    usable = ~np.isnan(probs[:, 0])
    top = np.nan_to_num(probs).argmax(axis=1)
    sure = usable & (np.nan_to_num(probs).max(axis=1) >= (tau or 0.0))
    pred = np.where(sure, top, -1)
    m = cl.metrics(truth, pred)
    abstained = usable & ~sure
    return {
        "tau": tau,
        "V_precision": m["V"]["+P"], "V_recall": m["V"]["Se"], "V_F1": m["V"]["F1"],
        "S_F1": m["S"]["F1"], "macro_F1": m["macro_F1"],
        "false_V_alarms_per_hour": float(np.sum((pred == V) & (truth != V)) / hours),
        "true_V_found": int(np.sum((pred == V) & (truth == V))),
        "abstained_pct": float(100 * abstained.sum() / usable.sum()),
        # how often the model would have been wrong on the beats it abstained on
        "abstained_wrong_pct": float(100 * np.mean(top[abstained] != truth[abstained])) if abstained.any() else None,
    }


def main():
    probs, truth, hours = run_all(data.DS2)
    table = [evaluate(probs, truth, hours, t) for t in TAUS]
    curve = [evaluate(probs, truth, hours, t) for t in CURVE]
    save_json({"records": data.DS2, "beats": int(len(truth)), "hours": hours, "classes": list(CLASSES),
               "table": table, "curve": curve}, "abstention")
    for row in table:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    plot(curve)


def plot(curve):
    """Precision and recall of V, false V alarms per hour and share of "?" beats, against TAU."""
    taus = [r["tau"] for r in curve]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.4), gridspec_kw={"wspace": 0.5})
    for key, label, color in (("V_precision", "precision", "#257de0"), ("V_recall", "recall", "#f47230")):
        ys = [r[key] for r in curve]
        axs[0].plot(taus, ys, color=color, lw=2, marker="o", ms=3, label=label)
        axs[0].text(taus[-1] + 0.02, ys[-1], label, color="#191919", fontsize=7, va="center")
    axs[0].set_title("ventricular beats")
    axs[0].set_ylim(0.85, 1.0)
    axs[0].set_xlim(0.22, 1.12)
    axs[0].legend(frameon=False, loc="lower left", fontsize=7)
    axs[1].plot(taus, [r["false_V_alarms_per_hour"] for r in curve], color="#595959", lw=2, marker="o", ms=3)
    axs[1].set_title("false V alarms per hour")
    axs[1].set_ylim(0, None)
    axs[2].plot(taus, [r["abstained_pct"] for r in curve], color="#595959", lw=2, marker="o", ms=3)
    axs[2].set_title("beats labelled \"?\" (%)")
    for ax in axs:
        ax.set_xlabel("TAU")
        ax.set_xticks([0.25, 0.5, 0.75])
        for t in (0.6, 0.8):  # the operating points in the table
            ax.axvline(t, color="#bdbdbd", lw=0.8, ls=":", zorder=0)
        ax.grid(color="#eeeeee", linewidth=0.6)
        ax.set_axisbelow(True)
    save_fig(fig, "s6_abstention")


if __name__ == "__main__":
    if "--plot" in sys.argv:  # redraw the figure from saved results, without running the system again
        import json
        from cardiactwin.style import OUT_DIR
        plot(json.loads((OUT_DIR / "abstention.json").read_text())["curve"])
    else:
        main()
