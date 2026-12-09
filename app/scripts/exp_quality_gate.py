"""Experiment E1: the Signal Monitoring quality gate.

--tune   training patients only: the quality of every window, clean and with recorded noise added at 6 and
         0 dB, measured on the band-passed beats and on the beats after the autoencoder. Every threshold is
         chosen from the clean windows alone: for the first design (quality gate), at most 5% of clean windows
         get the autoencoder (Q_HIGH) and at most 1% are rejected (Q_LOW); for the final design (autoencoder +
         check), at most 1% of clean windows are rejected after cleaning (Q_REJECT).
default  test patients: recorded noise (second half of each noise recording, never seen in training) is added
         to a random 30% of the windows, at 0 or 6 dB. The whole system runs on the same noisy recordings with
         four Signal Monitoring policies: band-pass only, autoencoder always, the quality gate, and the
         autoencoder + check. Beat-level results on all beats, on the noisy and on the clean windows; a beat
         that is not labelled ("?" or in a rejected window) counts as a miss.

usage: python scripts/exp_quality_gate.py [--tune | --plot | --policy check,gate]   (run from the app/ folder)
       --policy runs only the named policies and keeps the stored results of the others.
"""
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cardiactwin import classify as cl, data, denoise as dn  # noqa: E402
from cardiactwin.agents import PatientState, default_agents, step_window  # noqa: E402
from cardiactwin.agents import signal_monitoring as sm  # noqa: E402
from cardiactwin.agents.orchestrator import replay  # noqa: E402
from cardiactwin.style import OUT_DIR, plt, save_fig, save_json  # noqa: E402

NOISY_SHARE = 0.3
SNRS = (0, 6)
POLICIES = {"band-pass only": "bandpass", "autoencoder always": "autoencoder", "quality gate": "gate",
            "autoencoder + check": "check"}
TICKS = {"band-pass only": "band-\npass", "autoencoder always": "auto-\nencoder", "quality gate": "first\ngate",
         "autoencoder + check": "auto-\nencoder\n+ check"}
COLORS = {"band-pass only": "#257de0", "autoencoder always": "#f47230", "quality gate": "#00b894",
          "autoencoder + check": "#f2a600"}
V, S = data.CLASSES.index("V"), data.CLASSES.index("S")


def noise_records(half: str) -> dict[str, np.ndarray]:
    out = {}
    for kind in dn.NOISES:
        x = data.load_noise(kind)
        mid = len(x) // 2
        out[kind] = x[:mid] if half == "train" else x[mid:]
    return out


def add_noise(window, kind: str, snr_db: float, rng, noises):
    """The window with recorded noise added at snr_db, measured against the band-passed clean signal."""
    n = len(window.signal)
    start = rng.integers(0, len(noises[kind]) - n)
    noise = noises[kind][start:start + n] - noises[kind][start:start + n].mean()
    power = np.mean(data.bandpass(window.signal) ** 2)
    scale = np.sqrt(power / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
    return dataclasses.replace(window, signal=window.signal + scale * noise)


def window_quality(window, denoiser=None) -> float | None:
    clean = data.bandpass(window.signal)
    if denoiser is not None:
        clean = dn.denoise_signal(denoiser, clean)
    beats = sm.cut_beats(clean, window.r_peaks)
    return sm.beat_quality(beats)[0] if len(beats) >= 2 else None


def tune() -> None:
    rng, noises, model = np.random.default_rng(0), noise_records("train"), sm.load_denoiser()
    q = {"clean": [], "6 dB": [], "0 dB": []}   # band-passed beats
    qa = {"clean": [], "6 dB": [], "0 dB": []}  # after the autoencoder
    for i, record in enumerate(data.DS1):
        for window, _ in replay(record):
            clean = window_quality(window)
            if clean is None:
                continue
            q["clean"].append(clean)
            qa["clean"].append(window_quality(window, model))
            for snr in (6, 0):
                noisy = add_noise(window, rng.choice(dn.NOISES), snr, rng, noises)
                q[f"{snr} dB"].append(window_quality(noisy))
                qa[f"{snr} dB"].append(window_quality(noisy, model))
        print(f"[{i + 1}/{len(data.DS1)}] record {record}", flush=True)
    q, qa = ({k: np.array(v) for k, v in d.items()} for d in (q, qa))
    q_high, q_low = (round(float(np.percentile(q["clean"], p)), 2) for p in (5, 1))
    q_reject = round(float(np.percentile(qa["clean"], 1)), 2)
    pct = lambda d: {k: {p: float(np.percentile(v, p)) for p in (1, 5, 25, 50)} for k, v in d.items()}  # noqa: E731
    result = {"Q_HIGH": q_high, "Q_LOW": q_low, "Q_REJECT": q_reject, "windows": int(len(q["clean"])),
              "percentiles": pct(q), "percentiles_after_autoencoder": pct(qa),
              "share_below": {k: {"Q_HIGH": float(np.mean(v < q_high)), "Q_LOW": float(np.mean(v < q_low))}
                              for k, v in q.items()},
              "share_rejected_after_autoencoder": {k: float(np.mean(v < q_reject)) for k, v in qa.items()}}
    save_json(result, "quality_gate_tune")
    print(json.dumps(result, indent=1))


def run_policy(policy: str, noises) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Predicted and true label of every beat, whether its window was noisy, and the hours of signal."""
    pred, truth, noisy, hours = [], [], [], 0.0
    for record in data.DS2:
        rng = np.random.default_rng(1000 + record)  # the same noise for every policy
        agents = [sm.SignalMonitoringAgent(policy=policy) if a.name == "signal" else a for a in default_agents()]
        state = PatientState(record)
        for window, labels in replay(record):
            is_noisy = rng.random() < NOISY_SHARE
            kind, snr = rng.choice(dn.NOISES), rng.choice(SNRS)
            if is_noisy:
                window = add_noise(window, kind, snr, rng, noises)
            step_window(state, window, agents)
            truth += [data.CLASSES.index(x) for x in labels]
            noisy += [is_noisy] * len(labels)
        pred += [data.CLASSES.index(r["label"]) if r["label"] in data.CLASSES else -1 for r in state.beat_log]
        hours += state.t / 3600
        print(f"  {policy}: record {record}", flush=True)
    return np.array(pred), np.array(truth), np.array(noisy), hours


def scores(pred, truth, hours) -> dict:
    m = cl.metrics(truth, pred)
    return {"V_F1": m["V"]["F1"], "V_Se": m["V"]["Se"], "V_P": m["V"]["+P"], "S_F1": m["S"]["F1"],
            "macro_F1": m["macro_F1"], "false_V_per_hour": float(np.sum((pred == V) & (truth != V)) / hours),
            "unlabelled_pct": float(100 * np.mean(pred == -1)), "beats": int(len(truth))}


def main(only: list[str] | None = None) -> None:
    noises = noise_records("test")
    path = OUT_DIR / "quality_gate.json"
    results = json.loads(path.read_text()) if only and path.exists() else {}
    results.update({"noisy_share": NOISY_SHARE, "snr_db": list(SNRS), "Q_HIGH": sm.Q_HIGH, "Q_LOW": sm.Q_LOW,
                    "Q_REJECT": sm.Q_REJECT})
    for name, policy in POLICIES.items():
        if only and policy not in only:
            continue
        pred, truth, noisy, hours = run_policy(policy, noises)
        noisy_hours = hours * noisy.mean()
        results[name] = {"all": scores(pred, truth, hours),
                         "noisy windows": scores(pred[noisy], truth[noisy], noisy_hours),
                         "clean windows": scores(pred[~noisy], truth[~noisy], hours - noisy_hours)}
        print(name, {k: {m: round(v, 3) for m, v in s.items()} for k, s in results[name].items()}, flush=True)
    save_json(results, "quality_gate")
    plot(results)


def plot(results: dict) -> None:
    panels = [("V_F1", "ventricular F1", "{:.3f}"),
              ("false_V_per_hour", "false V beats per hour", "{:.1f}"),
              ("unlabelled_pct", "beats not labelled (%)", "{:.1f}")]
    names = [n for n in POLICIES if n in results]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.5), gridspec_kw={"wspace": 0.4})
    for ax, (key, title, fmt) in zip(axs, panels):
        vals = [results[n]["noisy windows"][key] for n in names]
        ax.bar(range(len(names)), vals, width=0.62, color=[COLORS[n] for n in names], edgecolor="white")
        top = max(max(vals), 1e-9) * 1.25
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02 * top, fmt.format(v), ha="center", va="bottom", fontsize=6.8)
        ax.set_ylim(0, top)
        ax.set_xticks(range(len(names)), [TICKS[n] for n in names], fontsize=6.8)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    save_fig(fig, "s6_quality_gate")


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune()
    elif "--plot" in sys.argv:
        plot(json.loads((OUT_DIR / "quality_gate.json").read_text()))
    elif "--policy" in sys.argv:
        main(sys.argv[sys.argv.index("--policy") + 1].split(","))
    else:
        main()
