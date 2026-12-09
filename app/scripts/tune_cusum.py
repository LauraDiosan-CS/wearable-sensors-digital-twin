"""Tune the Twin agent's drift CUSUM (CUSUM_K, CUSUM_H) on the training patients (DS1).

The Twin agent runs exactly as in the system: when its CUSUM fires, it refits. For each setting we measure
- refits per hour: how restless the twin is (fewer is calmer);
- normal beats scoring above 3: normal beats that still look abnormal, i.e. false alarms the twin would cause.
A good setting keeps both low. "none" (never refit) shows what happens without any updates.

The twin learns from the beats that Arrhythmia Detection labels as normal. With "agent" (default) that is the
real Detection agent (run scripts/train_agent_models.py first; note that its models were trained on these same
DS1 patients); with "oracle" it is the cardiologists' labels, a perfect detector. "Normal beats" in the measures
are always the cardiologists' N beats.

usage: python scripts/tune_cusum.py [agent|oracle]   (run from the app/ folder)
"""
import sys
from pathlib import Path
from typing import Literal, override

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cardiactwin import data  # noqa: E402
from cardiactwin.agents import Agent, PatientState, step_window  # noqa: E402
from cardiactwin.agents.detection import DetectionAgent  # noqa: E402
from cardiactwin.agents.orchestrator import Truth, replay  # noqa: E402
from cardiactwin.agents.signal_monitoring import SignalMonitoringAgent  # noqa: E402
from cardiactwin.agents.state import Label  # noqa: E402
from cardiactwin.agents.twin_agent import Policy, TwinAgent  # noqa: E402
from cardiactwin.style import save_json  # noqa: E402

type Detector = Literal["agent", "oracle"]

HIGH_SCORE = 3.0
SETTINGS: list[tuple[Policy, float, float]] = [  # (policy, K, H)
    ("none", 0, 0),
    ("drift", 0.5, 20),
    ("drift", 0.5, 40),
    ("drift", 1.0, 20),
    ("drift", 1.0, 40),
]


class OracleDetection(Agent):
    """Experiments only: copies the cardiologists' labels of the current window, all with probability 1."""
    name = "detection"

    def __init__(self) -> None:
        self.truth: Truth = np.array([])

    @override
    def step(self, state: PatientState) -> None:
        labels: list[Label] = [x if x in ("N", "S", "V", "F") else "?" for x in self.truth]  # type: ignore[misc]
        probs = np.zeros((len(labels), 4))
        for i, x in enumerate(labels):
            if x != "?":
                probs[i, ("N", "S", "V", "F").index(x)] = 1.0
        state.labels, state.probs = labels, probs


def make_detector(kind: Detector) -> Agent:
    """The real Detection agent, or the perfect detector that copies the cardiologists' labels."""
    if kind == "oracle":
        return OracleDetection()
    agent = DetectionAgent()
    if agent.models is None:
        sys.exit("no trained Detection models: run scripts/train_agent_models.py first")
    return agent


def detector_from_args() -> Detector:
    kind = sys.argv[1] if len(sys.argv) > 1 else "agent"
    if kind not in ("agent", "oracle"):
        sys.exit("usage: [agent|oracle]")
    return kind  # type: ignore[return-value]


def run(record: int, policy: Policy, k: float, h: float, detector: Detector) -> tuple[int, float, list[float]]:
    """Run Signal + Twin + Detection; return refits, hours after calibration, scores of the true N beats."""
    det = make_detector(detector)
    state = PatientState(record)
    agents = [SignalMonitoringAgent(), TwinAgent(policy, cusum_k=k, cusum_h=h), det]
    truth: list[str] = []
    for window, labels in replay(record):
        if isinstance(det, OracleDetection):
            det.truth = labels
        step_window(state, window, agents)
        truth.extend(labels)
    refits = sum(1 for row in state.log if row["agent"] == "twin" and row["action"] == "recalibrate")
    scored = [(b, y) for b, y in zip(state.beat_log, truth) if b["deviation"] is not None]
    hours = (scored[-1][0]["t"] - scored[0][0]["t"]) / 3600 if scored else 0.0
    return refits, hours, [b["deviation"] for b, y in scored if y == "N"]  # type: ignore[misc]


def main() -> None:
    detector = detector_from_args()
    print(f"detector: {detector}")
    results = []
    for policy, k, h in SETTINGS:
        name = policy if policy == "none" else f"drift K={k:g} H={h:g}"
        refits, hours = 0, 0.0
        scores: list[float] = []
        for record in data.DS1:
            r, hr, s = run(record, policy, k, h, detector)
            refits, hours, scores = refits + r, hours + hr, scores + s
        high = 100 * float(np.mean(np.array(scores) > HIGH_SCORE))
        results.append({"setting": name, "policy": policy, "K": k, "H": h, "refits_per_hour": refits / hours,
                        "normal_above_3_pct": high, "normal_median": float(np.median(scores))})
        print(f"{name:<18} refits/hour {refits / hours:5.2f}   normal beats > {HIGH_SCORE:g}: {high:5.2f}%   "
              f"median normal score {np.median(scores):.2f}", flush=True)
    save_json({"records": data.DS1, "detector": detector, "settings": results}, f"cusum_tuning_{detector}")


if __name__ == "__main__":
    main()
